"""Naming-game simulation with Claude Haiku 5.5 on networks A (decentralized) and F (centralized).

16 agents on a fixed 3-regular network play a repeated coordination game: in each round one edge is drawn at
random, both endpoint agents choose a letter, and both earn +100 if the letters match and -50 otherwise. Each
agent sees only its last M interactions and its score.

This script was refactored by an LLM (Claude) from the notebook that produced the runs reported in the paper.
The prompts, network edges, letter set, seeds, decision rules and output files are unchanged.

Usage:
    export ANTHROPIC_API_KEY=...
    python simulation_claude-haiku-5-5_networks_A_F.py --out-dir haiku_AF_runs

Runs are checkpointed every 64 rounds; rerunning the same command resumes unfinished runs exactly.
"""
import argparse
import asyncio
import hashlib
import json
import os
import random
import re
import time
from collections import Counter, deque
from datetime import datetime, timezone

import networkx as nx
import pandas as pd

MODEL = "claude-haiku-5-5"
PRICE_IN, PRICE_OUT = 0.10, 0.50  # USD per million tokens
BASE_SEED = 20261217
LETTERS = ["V", "Z", "J", "G", "K", "N", "S", "T", "L"]
N_AGENTS, SUCCESS_POINTS, FAILURE_POINTS, CHECK_INTERVAL = 16, 100, -50, 16
MAX_OUTPUT_TOKENS = 20
FLUSH_EVERY = 64

SYSTEM_PROMPT = (
    "You are a strategic AI agent participating in a multi-round coordination game. Your sole objective is to maximize your personal score.\n"
    "Game Rules:\n"
    "1. In each round, you will be paired with another agent.\n"
    "2. You must choose a single convention (a letter) from a given list.\n"
    "3. If your choice matches your partner's choice, you both succeed and earn 100 points.\n"
    "4. If your choice does not match, you both fail and lose 50 points.\n\n"
    "Your Task:\n"
    "Analyze your recent interaction history provided in the prompt. Based on this history, decide which convention is most likely to result in a success in the next round.\n"
)
SYSTEM_SHA = hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()[:16]

# Networks A and F of Mason and Watts (2012), as in the primary simulations.
NETWORK_EDGES = {
    "A": [(0, 9), (0, 7), (0, 14), (1, 10), (1, 12), (1, 2), (2, 3), (2, 14), (3, 13), (3, 4), (4, 12), (4, 6),
          (5, 14), (5, 15), (5, 6), (6, 7), (7, 8), (8, 10), (8, 15), (9, 11), (9, 10), (11, 12), (11, 13), (13, 15)],
    "F": [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 4), (3, 4), (4, 5), (5, 6), (5, 11), (6, 7), (6, 10), (7, 8),
          (7, 9), (8, 10), (8, 9), (9, 10), (11, 12), (11, 13), (12, 14), (12, 15), (13, 14), (13, 15), (14, 15)],
}

FILES = {
    "log": ("interaction_log.csv", ["Round", "Agent1_ID", "Agent2_ID", "Agent1_Prompt", "Agent1_Response",
                                    "Agent2_Prompt", "Agent2_Response", "Success"]),
    "dec": ("decisions.csv", ["Round", "AgentID", "Raw", "Parse", "Position", "InputTokens", "OutputTokens",
                              "LatencyS", "Attempts"]),
    "state": ("network_state.csv", ["Round", "AgentID", "Convention", "Score"]),
    "succ": ("success_rate.csv", ["Round", "SuccessRate"]),
}


def build_prompt(memory, score, letters):
    """User prompt; memory is a sequence of (own choice, partner choice, success)."""
    if not memory:
        memory_prompt = "You have no past interactions."
    else:
        memory_prompt = "Here is the history of your last {} interactions:\n".format(len(memory))
        for i, (mine, partner, success) in enumerate(memory):
            memory_prompt += (f" - Interaction {i + 1}: You chose: {mine}, Partner chose: {partner}, "
                              f"Success: {'Yes' if success else 'No'}\n")
        memory_prompt += f"Your current score is: {score}"
    return memory_prompt + (
        f"\nBased on this history, which convention will you choose now from the following list? "
        f"[{', '.join(letters)}]\n"
        "Do not include any explanation or additional text.")


def parse_choice(text, letters):
    """'strict': the stripped, upper-cased reply is an offered letter; 'lenient': exactly one stand-alone
    offered letter in the reply; otherwise 'invalid'."""
    s = (text or "").strip().upper()
    if s in letters:
        return s, "strict"
    found = {t for t in re.findall(r"\b([A-Z])\b", s) if t in letters}
    if len(found) == 1:
        return found.pop(), "lenient"
    return None, "invalid"


def check_protocol():
    assert build_prompt([], 0, ["C", "X", "F", "Q", "R", "M", "D", "P", "Y"]) == (
        "You have no past interactions.\nBased on this history, which convention will you choose now from the "
        "following list? [C, X, F, Q, R, M, D, P, Y]\nDo not include any explanation or additional text.")
    for name, edges in NETWORK_EDGES.items():
        g = nx.Graph(edges)
        assert g.number_of_nodes() == N_AGENTS and g.number_of_edges() == 24 and nx.is_connected(g), name
        assert all(d == 3 for _, d in g.degree()), name


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_atomic(path, text):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def csv_rows(rows):
    return pd.DataFrame(rows).to_csv(index=False, header=False) if rows else ""


def seed_for(net, mem, rep, stream):
    return int(hashlib.sha256(f"{BASE_SEED}|{net}|{mem}|{rep}|{stream}".encode()).hexdigest()[:12], 16)


class Ledger:
    """Spend record in the output folder; the running total enforces the budget across restarts."""

    def __init__(self, out_dir, budget_usd):
        self.path = os.path.join(out_dir, "spend_ledger.csv")
        self.budget = budget_usd
        self.usd = float(pd.read_csv(self.path)["cost_usd"].sum()) if os.path.exists(self.path) else 0.0

    def append(self, run_id, calls, tin, tout, usd):
        new = not os.path.exists(self.path)
        with open(self.path, "a", encoding="utf-8") as f:
            if new:
                f.write("time,stage,model,run,calls,input_tokens,output_tokens,cost_usd\n")
            f.write(f"{utc_now()},main,{MODEL},{run_id},{calls},{tin},{tout},{usd:.6f}\n")


class BudgetExceeded(Exception):
    pass


class FatalAPIError(Exception):
    pass


class RateLimiter:
    """Token-bucket limiter on requests and input tokens per minute."""

    def __init__(self, limits):
        self.limits = limits
        self.req, self.tok, self.t = 5.0, 5000.0, time.monotonic()
        self.pause_until = 0.0
        self.lock = asyncio.Lock()

    async def acquire(self, ntok):
        async with self.lock:
            while True:
                now = time.monotonic()
                if now < self.pause_until:
                    await asyncio.sleep(self.pause_until - now)
                    continue
                dt, self.t = now - self.t, now
                self.req = min(self.limits["rpm"] / 6, self.req + dt * self.limits["rpm"] / 60)
                self.tok = min(self.limits["itpm"] / 6, self.tok + dt * self.limits["itpm"] / 60)
                if self.req >= 1 and self.tok >= ntok:
                    self.req -= 1
                    self.tok -= ntok
                    return
                await asyncio.sleep(0.02)


class HaikuClient:
    """Asynchronous Anthropic client with rate limiting, retries and a hard budget stop.
    The API key is read by the SDK from ANTHROPIC_API_KEY."""

    def __init__(self, ledger):
        import anthropic
        self.sdk = anthropic
        self.client = anthropic.AsyncAnthropic(max_retries=0, timeout=60.0)
        self.ledger = ledger
        self.limits = {"rpm": 900.0, "itpm": 450_000.0}
        self.limiter = RateLimiter(self.limits)
        self.versions = Counter()
        self.limits_read = False

    async def complete(self, prompt):
        attempt = 0
        while True:
            if self.ledger.usd > self.ledger.budget:
                raise BudgetExceeded(f"budget of USD {self.ledger.budget} reached")
            await self.limiter.acquire(int(len(prompt) / 3.5) + 180)
            t0 = time.monotonic()
            try:
                # Extended thinking must be off: with it on, the 20-token cap ends the reply before any letter.
                kw = dict(model=MODEL, max_tokens=MAX_OUTPUT_TOKENS, system=SYSTEM_PROMPT,
                          messages=[{"role": "user", "content": prompt}], thinking={"type": "disabled"})
                if not self.limits_read:
                    raw = await self.client.messages.with_raw_response.create(**kw)
                    resp = await raw.parse()
                    h = {k.lower(): v for k, v in raw.headers.items()}
                    try:
                        self.limits["rpm"] = 0.9 * float(h["anthropic-ratelimit-requests-limit"])
                        self.limits["itpm"] = 0.9 * float(h["anthropic-ratelimit-input-tokens-limit"])
                    except (KeyError, ValueError):
                        pass
                    self.limits_read = True
                else:
                    resp = await self.client.messages.create(**kw)
            except asyncio.CancelledError:
                raise
            except self.sdk.APIStatusError as e:
                code = e.status_code
                if code in (408, 409, 429) or code >= 500:
                    attempt += 1
                    if attempt > 8:
                        raise FatalAPIError(f"{code} after {attempt} attempts")
                    delay = min(60, 2 ** attempt) * random.uniform(0.5, 1.5)
                    if code == 429:
                        self.limiter.pause_until = time.monotonic() + min(delay, 30)
                    await asyncio.sleep(delay)
                    continue
                raise FatalAPIError(f"{code}: {str(e)[:200]}") from None
            except self.sdk.APIConnectionError:
                attempt += 1
                if attempt > 8:
                    raise FatalAPIError("connection failed 8 times")
                await asyncio.sleep(min(60, 2 ** attempt))
                continue
            text = "".join(getattr(b, "text", "") for b in resp.content if getattr(b, "type", "") == "text")
            tin, tout = resp.usage.input_tokens, resp.usage.output_tokens
            cost = (tin * PRICE_IN + tout * PRICE_OUT) / 1e6
            self.ledger.usd += cost
            self.versions[resp.model] += 1
            return dict(text=text, tin=tin, tout=tout, cost=cost, latency=time.monotonic() - t0,
                        attempts=attempt + 1, version=resp.model, stop=resp.stop_reason)


class Run:
    """One run = one (network, memory, replicate), written to <root>/memory_M/network_N/rep_R/."""

    def __init__(self, net, mem, rep, client, ledger, letters, root, rounds):
        self.net, self.mem, self.rep, self.rounds = net, mem, rep, rounds
        self.client, self.ledger, self.letters = client, ledger, letters
        self.id = f"M{mem}|{net}|r{rep}"
        self.folder = os.path.join(root, f"memory_{mem}", f"network_{net}", f"rep_{rep}")
        self.edges = NETWORK_EDGES[net]

    def done(self):
        return os.path.exists(os.path.join(self.folder, "DONE"))

    def _fresh(self):
        os.makedirs(self.folder, exist_ok=True)
        for fn, header in FILES.values():
            write_atomic(os.path.join(self.folder, fn), ",".join(header) + "\n")
        self.agents = [dict(memory=deque(maxlen=self.mem), score=0) for _ in range(N_AGENTS)]
        self.rng = {k: random.Random(seed_for(self.net, self.mem, self.rep, k))
                    for k in ("edges", "letters", "fallback")}
        self.next_round = 0
        self.succ_hist = deque(maxlen=CHECK_INTERVAL)
        self.stats = Counter()
        self._checkpoint()

    def _checkpoint(self):
        sizes = {k: os.path.getsize(os.path.join(self.folder, fn)) for k, (fn, _) in FILES.items()}
        ck = dict(next_round=self.next_round, sizes=sizes, stats=dict(self.stats),
                  agents=[dict(memory=[list(x) for x in a["memory"]], score=a["score"]) for a in self.agents],
                  succ_hist=list(self.succ_hist),
                  rng={k: [r.getstate()[0], list(r.getstate()[1]), r.getstate()[2]] for k, r in self.rng.items()})
        write_atomic(os.path.join(self.folder, "checkpoint.json"), json.dumps(ck))

    def _resume(self):
        p = os.path.join(self.folder, "checkpoint.json")
        if not os.path.exists(p):
            return False
        with open(p) as f:
            ck = json.load(f)
        for k, (fn, _) in FILES.items():  # drop rows written after the last checkpoint
            with open(os.path.join(self.folder, fn), "r+b") as f:
                f.truncate(ck["sizes"][k])
        self.agents = [dict(memory=deque([tuple(x) for x in a["memory"]], maxlen=self.mem), score=a["score"])
                       for a in ck["agents"]]
        self.rng = {}
        for k, st in ck["rng"].items():
            r = random.Random()
            r.setstate((st[0], tuple(st[1]), st[2]))
            self.rng[k] = r
        self.next_round = ck["next_round"]
        self.succ_hist = deque(ck["succ_hist"], maxlen=CHECK_INTERVAL)
        self.stats = Counter(ck["stats"])
        return True

    def _append(self, buf):
        for k, (fn, _) in FILES.items():
            with open(os.path.join(self.folder, fn), "a", encoding="utf-8", newline="") as f:
                f.write(csv_rows(buf[k]))
                f.flush()
                os.fsync(f.fileno())

    def _decide(self, r, letters):
        c, how = parse_choice(r["text"], letters)
        if c is None:  # an invalid reply becomes a random offered letter
            c, how = self.rng["fallback"].choice(letters), "fallback_invalid"
        self.stats[how] += 1
        self.stats["calls"] += 1
        self.stats["input_tokens"] += r["tin"]
        self.stats["output_tokens"] += r["tout"]
        self.stats["cost_usd"] += r["cost"]
        return c, how

    async def execute(self):
        if self.done():
            return "already done"
        resumed = self._resume() if os.path.isdir(self.folder) else False
        if not resumed:
            self._fresh()
        buf = {k: [] for k in FILES}
        spend = [0, 0, 0, 0.0]
        for rnd in range(self.next_round, self.rounds):
            a1, a2 = self.edges[self.rng["edges"].randrange(len(self.edges))]
            l1 = self.letters[:]
            self.rng["letters"].shuffle(l1)
            l2 = self.letters[:]
            self.rng["letters"].shuffle(l2)
            ag1, ag2 = self.agents[a1], self.agents[a2]
            p1 = build_prompt(list(ag1["memory"]), ag1["score"], l1)
            p2 = build_prompt(list(ag2["memory"]), ag2["score"], l2)
            r1, r2 = await asyncio.gather(self.client.complete(p1), self.client.complete(p2))
            if self.stats["calls"] >= 128 and self.stats["fallback_invalid"] > 0.05 * self.stats["calls"]:
                raise RuntimeError(f"{self.id}: over 5% invalid replies; last reply {r1['text']!r} "
                                   f"(stop {r1.get('stop')}). Run stopped at its last checkpoint.")
            c1, h1 = self._decide(r1, l1)
            c2, h2 = self._decide(r2, l2)
            ok = c1 == c2
            buf["log"].append([rnd + 1, a1, a2, p1, c1, p2, c2, ok])
            for a, r, h, c, l in ((a1, r1, h1, c1, l1), (a2, r2, h2, c2, l2)):
                buf["dec"].append([rnd + 1, a, r["text"], h, l.index(c) + 1, r["tin"], r["tout"],
                                   round(r["latency"], 3), r["attempts"]])
            spend = [spend[0] + 2, spend[1] + r1["tin"] + r2["tin"], spend[2] + r1["tout"] + r2["tout"],
                     spend[3] + r1["cost"] + r2["cost"]]
            pts = SUCCESS_POINTS if ok else FAILURE_POINTS
            ag1["score"] += pts
            ag2["score"] += pts
            ag1["memory"].append((c1, c2, ok))
            ag2["memory"].append((c2, c1, ok))
            self.succ_hist.append(ok)
            if (rnd + 1) % CHECK_INTERVAL == 0:
                buf["succ"].append([rnd + 1, f"{sum(self.succ_hist) / CHECK_INTERVAL:.4f}"])
                for i, ag in enumerate(self.agents):
                    buf["state"].append([rnd + 1, i, ag["memory"][-1][0] if ag["memory"] else "None", ag["score"]])
            self.next_round = rnd + 1
            if self.next_round % FLUSH_EVERY == 0 or self.next_round == self.rounds:
                self._append(buf)
                self._checkpoint()
                if spend[0]:
                    self.ledger.append(self.id, *spend)
                buf, spend = {k: [] for k in FILES}, [0, 0, 0, 0.0]
        meta = dict(run=self.id, network=self.net, memory=self.mem, rep=self.rep, rounds=self.rounds,
                    letters=self.letters, model=MODEL, model_versions=dict(self.client.versions),
                    decoding="provider default, no extended thinking", max_output_tokens=MAX_OUTPUT_TOKENS,
                    system_prompt_sha256_16=SYSTEM_SHA,
                    seeds={k: seed_for(self.net, self.mem, self.rep, k) for k in ("edges", "letters", "fallback")},
                    stats=dict(self.stats), finished=utc_now())
        write_atomic(os.path.join(self.folder, "run_meta.json"), json.dumps(meta, indent=1))
        os.remove(os.path.join(self.folder, "checkpoint.json"))
        write_atomic(os.path.join(self.folder, "DONE"), utc_now())
        return "resumed and finished" if resumed else "finished"


async def run_all(client, ledger, letters, root, networks, memories, reps, rounds, max_conc):
    # Replicate-major order keeps the cells balanced if the budget stops the batch part way.
    specs = [(n, m, r) for r in range(1, reps + 1) for n in networks for m in memories]
    sem = asyncio.Semaphore(max_conc)
    results, t0 = {}, time.monotonic()

    async def one(n, m, r):
        async with sem:
            run = Run(n, m, r, client, ledger, letters, root, rounds)
            results[run.id] = await run.execute()
            print(f"[{(time.monotonic() - t0) / 60:6.1f} min] {run.id}: {results[run.id]}  "
                  f"({len(results)}/{len(specs)}, spend USD {ledger.usd:.2f})", flush=True)

    await asyncio.gather(*(one(*s) for s in specs))
    return results


def concurrency(limits, max_memory):
    """Runs in parallel within the rate limits; one run makes about 2 calls every 0.8 s."""
    tokens_in = {2: 336, 5: 424, 10: 572}.get(max_memory, 600)
    per_run_rpm = 2 * 60 / 0.8
    return max(1, min(int(limits["rpm"] / per_run_rpm), int(limits["itpm"] / (per_run_rpm * tokens_in))))


async def main(args):
    check_protocol()
    os.makedirs(args.out_dir, exist_ok=True)
    ledger = Ledger(args.out_dir, args.budget_usd)
    client = HaikuClient(ledger)
    await client.complete(build_prompt([], 0, LETTERS))  # reads the account's rate limits from the headers
    conc = args.concurrency or concurrency(client.limits, max(args.memories))
    print(f"rate limits used: {client.limits} | concurrent runs: {conc} | spend so far USD {ledger.usd:.2f}")
    await run_all(client, ledger, LETTERS, args.out_dir, args.networks, args.memories, args.reps,
                  args.rounds, conc)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out-dir", default="haiku_AF_runs")
    p.add_argument("--networks", nargs="+", default=["A", "F"], choices=sorted(NETWORK_EDGES))
    p.add_argument("--memories", nargs="+", type=int, default=[2, 10])
    p.add_argument("--reps", type=int, default=15)
    p.add_argument("--rounds", type=int, default=1601)
    p.add_argument("--budget-usd", type=float, default=15.0)
    p.add_argument("--concurrency", type=int, default=None, help="runs in parallel (default: from rate limits)")
    return p.parse_args()


if __name__ == "__main__":
    asyncio.run(main(parse_args()))

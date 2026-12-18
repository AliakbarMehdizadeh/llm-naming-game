# How Memory and Network Topology Shape Collective LLM Agent Convention Formation

Code for:

> Mehdizadeh, A., & Hilbert, M. (2026). *How Memory and Network Topology Shape Collective LLM Agent Convention Formation.* Manuscript under review.

Preprint: 

## Overview

This repository contains the agent-based simulation for a study of convention formation in populations of LLM agents. We place 16 LLM-driven agents on each of eight fixed network topologies, vary their bounded memory depth (M ∈ {2, 5, 10}), and ask how these two design choices jointly shape coordination outcomes in a repeated naming game.

*Note: the remaining code and the simulation outputs will be uploaded after manuscript acceptance. During peer review, materials are available from the corresponding author on request.*

## Simulation: Claude Haiku 5.5 on networks A and F

`simulations/simulation_claude-haiku-5-5_networks_A_F.py` runs the naming game with Claude Haiku 5.5 on network A (decentralized) and network F (centralized), with memory M = 2 and 10 and 15 replicates per cell (60 runs of 1,601 rounds). The letter set is V, Z, J, G, K, N, S, T, L, shuffled for every query. The script was refactored by an LLM (Claude) from the notebook that produced the reported runs; prompts, network edges, seeds and decision rules are unchanged.

```bash
pip install -r simulations/requirements.txt
export ANTHROPIC_API_KEY=...
python simulations/simulation_claude-haiku-5-5_networks_A_F.py --out-dir haiku_AF_runs
```

Options: `--networks`, `--memories`, `--reps`, `--rounds`, `--budget-usd` (hard spending stop, default 15) and `--concurrency`. Each run is written to `haiku_AF_runs/memory_M/network_N/rep_R/` (interaction log, decisions, network state every 16 rounds, success rate, run metadata) and is checkpointed every 64 rounds, so rerunning the same command resumes unfinished runs.

## License

Code is released under the [MIT License](LICENSE). The simulation outputs (when released) will be released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Contact

- Aliakbar Mehdizadeh — `amehdizadeh@ucdavis.edu`
- Martin Hilbert — `hilbert@ucdavis.edu`

Department of Communication, University of California, Davis

# ML Antigravity Skills

Reusable Antigravity (`agy`) skills with executable helper scripts for hardware-aware ML benchmarking and iterative ML researcher hill-climbing.

## Included Skills

| Skill | Bundled Scripts | Summary | Direct GitHub Skill URL |
| :--- | :--- | :--- | :--- |
| **`ml-model-bench`** | `scripts/detect_env.py`, `scripts/pareto_utils.py` | Hardware-aware (CPU & GPU) tabular ML benchmark across all major model families with accuracy, compute time, latency, memory, cloud cost, Pareto frontier, and a 3-chart publication visualization suite. | `https://github.com/ArkAung/skills/tree/main/skills/ml-model-bench` |
| **`hill-climb-ml-model`** | `scripts/cv_and_ledger.py`, `scripts/tabular_resnet_plr.py`, `scripts/ensemble_climb.py`, `scripts/genetic_breed.py`, `scripts/elo_arena.py`, `scripts/oof_diagnostics.py` | Iterative ML researcher mode: locked CV, dual-criterion `KEEP`/`REVERT` ledger, inner-OOF leak-free feature research, diverse models (GBDTs + CatBoost + Linear/Kernel + PyTorch Tabular ResNet-PLR + Residual Hybrids), **Nested-CV Genetic Algorithm Multi-Paradigm Breeding**, **Vectorized ELO-Style Model Duel Arena**, **CV-to-Test Calibration & Extrapolation Auditor**, and 6 live diagnostic charts. | `https://github.com/ArkAung/skills/tree/main/skills/hill-climb-ml-model` |

## Installation

### Option 1: Install as a plugin (all skills & scripts at once)
```bash
agy plugin install https://github.com/ArkAung/skills.git
```

### Option 2: Install individual skills in Colab or CLI
```bash
git clone --depth 1 https://github.com/ArkAung/skills.git /tmp/skills-repo
mkdir -p ~/.gemini/config/skills
cp -r /tmp/skills-repo/skills/ml-model-bench ~/.gemini/config/skills/
cp -r /tmp/skills-repo/skills/hill-climb-ml-model ~/.gemini/config/skills/
```
Then run `/skills reload` inside `agy`.

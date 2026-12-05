# ML Antigravity Skills

Reusable Antigravity (`agy`) skills for hardware-aware ML benchmarking and iterative ML research.

## Included Skills

| Skill | Description | Direct GitHub Skill URL |
| :--- | :--- | :--- |
| **`ml-model-bench`** | Hardware-aware (CPU & GPU) tabular ML benchmark across all major model families with accuracy, compute time, latency, memory, cloud cost, Pareto frontier, and a 3-chart publication visualization suite. | `https://github.com/ArkAung/skills/tree/main/skills/ml-model-bench` |
| **`hill-climb-ml-model`** | Iterative ML researcher mode: locked CV, error-driven hypotheses, strict `KEEP`/`REVERT` ledger, novel features (OOF KNN target/density, rotations, two-stage censored hybrids), diverse models (GBDTs + PyTorch Tabular ResNet-PLR), greedy hill-climbing ensembles, and post-processing. | `https://github.com/ArkAung/skills/tree/main/skills/hill-climb-ml-model` |

## Installation

### Option 1: Install as a plugin (all skills at once)
```bash
agy plugin install https://github.com/ArkAung/skills.git
```

### Option 2: Install an individual skill in Colab or CLI
```bash
git clone --depth 1 https://github.com/ArkAung/skills.git /tmp/skills-repo
mkdir -p ~/.gemini/config/skills
cp -r /tmp/skills-repo/skills/ml-model-bench ~/.gemini/config/skills/
cp -r /tmp/skills-repo/skills/hill-climb-ml-model ~/.gemini/config/skills/
```
Then run `/skills reload` inside `agy`.

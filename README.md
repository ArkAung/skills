# ML Antigravity Skills

Reusable Antigravity (`agy`) skills with executable helper scripts for hardware-aware ML benchmarking, iterative ML researcher hill-climbing, and closed-loop self-evolving tabular modeling.

Live research blog (published from `/docs`): [`arkaung.github.io/skills`](https://arkaung.github.io/skills/)

## Included Skills

| Skill | Bundled Scripts | Summary | Direct GitHub Skill URL |
| :--- | :--- | :--- | :--- |
| **`ml-model-bench`** | `scripts/detect_env.py`, `scripts/pareto_utils.py` | Hardware-aware (CPU & GPU) tabular ML benchmark across all major model families with accuracy, compute time, latency, memory, cloud cost, Pareto frontier, and a 3-chart publication visualization suite. | `https://github.com/ArkAung/skills/tree/main/skills/ml-model-bench` |
| **`hill-climb-ml-model`** | `scripts/cv_and_ledger.py`, `scripts/tabular_resnet_plr.py`, `scripts/ensemble_climb.py`, `scripts/genetic_breed.py`, `scripts/elo_arena.py`, `scripts/oof_diagnostics.py` | Iterative ML researcher mode: locked CV, dual-criterion `KEEP`/`REVERT` ledger, inner-OOF leak-free feature research, diverse models (GBDTs + CatBoost + Linear/Kernel + PyTorch Tabular ResNet-PLR + Residual Hybrids), Nested-CV Genetic Algorithm Multi-Paradigm Breeding, Vectorized ELO-Style Model Duel Arena, CV-to-Test Calibration & Extrapolation Auditor, and 6 live diagnostic charts. | `https://github.com/ArkAung/skills/tree/main/skills/hill-climb-ml-model` |
| **`self-evolving-ml-scientist`** | `scripts/meta_memory.py`, `scripts/residual_archaeology.py`, `scripts/paradigm_spawner.py`, `scripts/meta_coevolution.py` | Closed-loop self-improving ML scientist engine: mines its own residual error hotspots & adversarial shift (`Residual Archaeology`), spawns orthogonal paradigms across 4 axes (Target Ratio Decomposition, Multi-View Feature Geometry, Cauchy-IRLS / Centered Huber / Tukey Trimean losses, and Bidirectional Cross-Paradigm Hybrids), co-evolves convex/GA meta-learners in an ELO Arena, and persists paradigm ROI & CV-to-LB rules in Meta-Experience Memory. | `https://github.com/ArkAung/skills/tree/main/skills/self-evolving-ml-scientist` |
| **`anti-ai-slop-prose`** | `scripts/audit_prose.py` | Style guide and stdlib-only scanner for writing and auditing technical explainers, interactive web UIs, READMEs, and documentation. Flags em and en dashes, exclamation marks, negative parallelisms, promotional modifiers, anthropomorphism, cliché words, filler intensifiers, and trailing `-ing` clauses across Markdown, HTML, and TSX/TS files. | `https://github.com/ArkAung/skills/tree/main/skills/anti-ai-slop-prose` |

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
cp -r /tmp/skills-repo/skills/self-evolving-ml-scientist ~/.gemini/config/skills/
cp -r /tmp/skills-repo/skills/anti-ai-slop-prose ~/.gemini/config/skills/
```
Then run `/skills reload` inside `agy`.

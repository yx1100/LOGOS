# LOGOS: Legal-World Speech-Act Factor Graphs and Calibrated Decision Fusion

Official code and lightweight summary results for **LOGOS** (**L**egal-w**O**rld **G**raphs **O**ver **S**peech), a framework for streaming hidden-role belief estimation and calibrated LLM decision fusion in social deduction games (Werewolf / FanLang-9, Avalon, and Mafia).

## Repository Structure

```text
.
├── design.json          # Shared experiment constants, role quotas, splits, and endpoints
├── requirements.txt     # Python dependencies
├── data/
│   ├── splits.json      # Train / dev / confirmation / OOD generalization split manifests
│   ├── DATA_LICENSES.md # Upstream dataset sources and redistribution checklist
│   └── README.md        # Data preprocessing guide
├── method/
│   ├── data_pipeline/   # Raw logs -> canonical games.jsonl, seat mentions, cross-game prep
│   ├── features/        # Frozen LM features, structural/pairwise/private features, speech-act parsing
│   ├── belief/          # SLB factor graph readout, legal-world normalization, seat views, xgame
│   ├── encoder/         # 4-fold cross-fitted LoRA text encoder (e2e_baseline, xfit scripts)
│   ├── decision/        # Calibrated fusion, conformal prediction sets, seat soft private head, xgame
│   ├── wu_protocol/     # Evaluation and fusion under the Wu et al. (2024) protocol
│   ├── closed_loop/     # W9 paired multi-agent closed-loop Werewolf engine & online belief service
│   ├── evaluation/      # Streaming RIG, paired comparisons, robustness, endgame/cost, case studies
│   ├── decision_probes/ # Budget/API utilities and decision channel probes
│   └── diagnostics/     # Initial sanity probes (E0)
├── baselines/
│   ├── _shared/         # Unified benchmark protocol, Track A harness, decision evaluation
│   ├── auditing/        # Auditing baseline adapters (Werewolf & cross-game)
│   ├── csp4sdg/         # CSP4SDG-Werewolf adapters
│   ├── grail/           # GRAIL adapters (Werewolf & Avalon)
│   ├── thinker/         # Thinker v2 BC/self-play proxy adapters
│   ├── dvm/             # DVM Predictor + DPO/GRPO + Decider adapters
│   ├── makto/           # MaKTO adapters & evaluation scripts
│   ├── marbo/           # MARBO state-reconstruction adapters
│   └── open_llm/        # Local open-weight LLM baseline (Qwen3.5-9B-Base)
├── tools/
│   ├── build_main_results.py  # Summary table & workbook builder
│   └── build_workbook.py      # Workbook formatting helper
└── results/             # Lightweight JSON/CSV/LaTeX summary results (no large weights or raw dumps)
```

> **Note on omitted large artifacts:** Raw game transcripts (`games.jsonl`, `avalonlogs/`), large feature caches (`*.npz`), model checkpoints (`*.pt`, `*.safetensors`), per-game closed-loop logs, and third-party upstream repositories (`baselines/*/official/`) are excluded from this repository to respect dataset redistribution terms and keep the repository lightweight.

## Setup

```bash
pip install -r requirements.txt
```

Configure environment variables when running scripts that invoke an LLM API or local HuggingFace/ModelScope checkpoints:

```bash
export DEEPSEEK_API_KEY="your-key"                  # For official DeepSeek API calls (parse_acts, dgi, wu_eval)
export OPENAI_BASE_URL="https://api.deepseek.com/v1" # For OpenAI-compatible endpoints (closed_loop, xgame_dec)
export OPENAI_API_KEY="your-key"
export LLM_MODEL="deepseek-chat"
export QWEN_PATH="Qwen/Qwen3-4B-Instruct-2507"       # Optional local path override for Qwen baselines
```

## Data Preparation

See [data/DATA_LICENSES.md](data/DATA_LICENSES.md) and [data/README.md](data/README.md) for dataset origins. Place raw logs under `data/raw/cabal` (or set `CABAL_DIR`) and `data/raw/xgame` (or set `XGAME_RAW_DIR`), then build the canonical datasets using the fixed splits in `data/splits.json`:

```bash
python -m method.data_pipeline.build_dataset
python -m method.data_pipeline.xgame_data
```

## Reproducing Experiments

Run all modules from the repository root using `python -m`:

1. **Feature Extraction & Speech-Act Parsing (FanLang-9)**
   ```bash
   python -m method.features.extract_features Qwen/Qwen3.5-0.8B-Base dev 600 --tag men08v3
   python -m method.features.parse_acts dev --cap 20
   python -m method.features.act_features dev
   ```
2. **4-Fold Cross-Fitted Encoder & Streaming Belief Model (SLB)**
   ```bash
   bash method/encoder/xfit_slb.sh
   python -m method.belief.fit_probe data/men08v3_dev_600.npz data/men08v3_extra_584.npz \
       --acts data/actsstruct_e2e4_dev_600.npz data/actsstruct_e2e4_extra_584.npz \
       --inter pair --pca 64 --eval-feats data/men08v3_conf_1100.npz --eval-acts data/actsstruct_e2e4_conf_1100.npz
   python -m method.belief.seat_view
   ```
3. **Offline Decision Fusion, Conformal Sets, & Wu Protocol**
   ```bash
   python -m method.decision.decision_tables
   python -m method.decision.decision_conformal
   python -m method.wu_protocol.wu_eval
   python -m method.wu_protocol.wu_fusion
   ```
4. **Closed-Loop Multi-Agent Evaluation (W9)**
   ```bash
   python -m method.closed_loop.run_games --games 300
   python -m method.closed_loop.analyze
   ```
5. **Cross-Game Generalization (AvalonLogs, Avalon-NLU, Mafia)**
   ```bash
   python -m method.belief.xgame
   python -m method.decision.xgame_dec
   ```
6. **External Baselines**
   See [baselines/README.md](baselines/README.md) and [baselines/_shared/BENCHMARK_PROTOCOL.md](baselines/_shared/BENCHMARK_PROTOCOL.md) for Track A / Track B adapters, `baselines/open_llm/`, and upstream repository setup under `baselines/*/official/`.
7. **Summary Tables**
   Pre-computed lightweight summary JSON/CSV/LaTeX files are included under `results/`. Running `python tools/build_main_results.py` additionally requires regenerating the per-step `*.npz` belief predictions in `results/03_ablation_sensitivity/step2p64/` via step 2.

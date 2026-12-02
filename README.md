# Open Game Data Audit

Code, frozen audit protocols, provenance manifests, and figure-rendering scripts accompanying *Prediction Timing and Target Semantics in Open Educational Game Logs*.

This repository distributes **author-written code, frozen protocol specifications, aggregate figure inputs, and upstream download manifests only**. It does **not** redistribute third-party raw telemetry archives, upstream game source repositories, or per-session derived records.

## Repository Layout

- `source/transfer_audit_core.py`: Fixed game-agnostic audit core implementing the eight task-validity properties (`supported`, `violated`, `unknown`, `not_applicable`).
- `source/test_transfer_audit_core.py`: Standard-library unit test suite for the audit core.
- `source/*_transfer_adapter.py`, `source/jowilder_*.py`, `source/aqualab_*.py`, `source/audit_*.py`: Source-linked adapters and audit scripts for Jo Wilder (including the Kaggle window audit), Aqualab, Lakeland, Shadowspect, and Alien Rescue.
- `source/compare_audit_increment.py`, `source/run_discovery_comparison.py`, `source/adjudicate_discovery_comparison.py`: Generic validation workflow comparisons (Pandera, Deepchecks, single-feature screening, static analysis, and documentation rules).
- `source/train_transfer_jowilder.py`, `source/run_transfer_jowilder.py`, `source/score_window_cross.py`: Prediction-window contrast experiments and cross-scoring scripts.
- `source/render_revised_figures.py`: Deterministic PyCairo/PangoCairo vector renderer reproducing all five academic-style manuscript PDF figures directly from `data/figure-data.json` and `data/revision-evidence-check.json`.
- `source/render_paper_figures.py`: Earlier Matplotlib figure renderer retained for comparison.
- `source/protocol-*.json`: Frozen task, transfer, and workflow-comparison protocols.
- `reproduce.py`: Entry point for full archive verification, rescoring, and raw-archive replay when paired with the downloaded upstream releases.
- `data/`: Aggregate JSON inputs (`figure-data.json`, `revision-evidence-check.json`) used to render the five manuscript figures.
- `provenance/`: Official upstream download URLs and pinned repository revisions (`downloads.json`, `shadowspect-archives.json`, `alienrescue-files.json`).
- `requirements-analysis.txt`, `requirements-training.txt`: Pinned Python package versions for analysis and model training.

## Quick Verification

### 1. Run Audit Core Unit Tests (Standard Library Only)

```sh
python3 source/test_transfer_audit_core.py
```

### 2. Regenerate the Five Academic Vector Manuscript Figures

Requires `python3-cairo`, `python3-gi` (`Pango`, `PangoCairo`), and `Liberation Serif` / `Liberation Mono` fonts:

```sh
python3 source/render_revised_figures.py --pdf-dir build/figures
```

### 3. Upstream Datasets and Full Pipeline Replay

All five games' raw telemetry archives and historical source revisions are publicly hosted by their respective publishers. See `ATTRIBUTION.txt` and `provenance/` for exact release URLs and commit revisions:

- **Jo Wilder, Aqualab, Lakeland, Shadowspect:** Open Game Data (Field Day Lab, University of Wisconsin–Madison) and public GitHub repositories listed in `provenance/downloads.json` and `provenance/shadowspect-archives.json`.
- **Jo Wilder Kaggle Release:** The Learning Agency Lab Jo Wilder Dataset (version 1, CC BY 4.0).
- **Alien Rescue:** Liu et al., Mendeley Data (`doi:10.17632/mkcc46knth.1`, version 1, CC BY 4.0; listed in `provenance/alienrescue-files.json`).

Install the pinned analysis or training dependencies into a virtual environment before running full dataset audits or model training:

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements-analysis.txt
```

## License and Attribution

Author-written code in this repository is licensed under the MIT License (see `LICENSE`). Third-party dataset and game-source attributions are recorded in `ATTRIBUTION.txt`, and original upstream terms apply to all external releases.

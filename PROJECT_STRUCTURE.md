# TapCheck — project structure

TapCheck classifies a Reddit-style post (headline + image) into one of the six Fakeddit dataset
categories using RoBERTa (text) + ResNet50 (image) with Cosine Fusion, and flags predictions below 90 %
confidence for human review. This folder holds the demo application, its inference code, the saved
results and the verification suite.

## Run the demo

```powershell
cd TapCheck
.\venv\Scripts\python.exe -m streamlit run app.py
```

The app opens at http://localhost:8501. It must be started from inside `TapCheck/`, because the model,
tokenizer, theme and figure are loaded with paths relative to this folder.

## Layout

```
TapCheck/
├── app.py                              Streamlit application (Home, Analyse, Results, Performance, History)
├── model.py                            TapCheckPredictor: RoBERTa + ResNet50 + Cosine Fusion inference
├── preprocessing.py                    Text cleaning and image preparation (same as the official test)
├── decision_engine.py                  90 % confidence review rule
├── ui_theme.py                         Visual theme (colours, typography, cards) for app.py
├── three_model_confusion_matrices.png  Confusion-matrix figure shown on the Performance page
├── requirements.txt                    Placeholder (empty); the working environment is venv/
├── PROJECT_STRUCTURE.md                This file
├── .streamlit/config.toml              Streamlit theme settings
├── models/                             best_model.pt (fusion checkpoint, outside Git) + roberta_tokenizer/
├── dataset/                            Fakeddit train / validate / test TSVs (outside Git)
├── test_samples/                       Images used by tests: from_dataset/ (5), 100_samples/ (98), sample.jpg, corrupted.jpg
├── results/                            Saved evaluation outputs (see below)
├── verification/                       Verification suite T1–T10 and results/ (JSON + run logs)
├── legacy_scripts/                     Historical development scripts, unchanged (see its README.md)
├── backups/                            app_backup.py — the original user interface, kept for reference
├── documentation/, research_papers/, testing/   Empty placeholder folders (kept)
├── __pycache__/                        Python bytecode cache (generated, outside Git)
└── venv/                               Python 3.11 environment used to run everything (outside Git)
```

## results/

| File | What it is |
|---|---|
| `cosine_fusion_confusion_matrix.csv`, `roberta_confusion_matrix.csv`, `resnet50_confusion_matrix.csv` | **Official** confusion matrices on the 56,047-sample Fakeddit test set; every accuracy / F1 figure in the app can be recomputed from them |
| `class_wise_fusion_recovery.csv`, `fusion_corrects_both_baselines.csv` | **Official** analysis of the 1,295 samples only the fusion model classified correctly |
| `decision_engine_test_report.json` | Unit-test report of the decision engine (6/6, 4/4, 2/2) |
| `100_sample_mismatch_results.csv` | Local 98-sample image-swap experiment (not an official metric) |
| `real_dataset_sample_results.csv` | Local 5-sample check from before the Phase 2 preprocessing fix |
| `tapcheck_analysis_history.csv` | Example history export from the original UI (smoke test) |

## verification/

| Test | Checks |
|---|---|
| T1 | Text cleaning reproduces Fakeddit's `clean_title` |
| T2b | App tokenizer identical to the tokenizer used in the official test |
| T3–T7 | Inference matches the official notebook; determinism; transparency; invalid inputs; decision engine |
| T6b | Transparent images are composited onto white end-to-end |
| T7e | App renders all five sections with the approved wording |
| T8 | Integrity: every original file matches `MANIFEST.sha256`, following `RELOCATIONS.sha256` for moved files |
| T9 | Invalid uploads, category names, non-independent validation labelling, official numbers |
| T10 | UI redesign keeps every official table, metric and caveat; prediction equals a direct model call |

Run one test from `TapCheck/`, for example `.\venv\Scripts\python.exe verification\t8_integrity.py`.
T2b needs the extracted reference tokenizer folder as its argument.

## Integrity rules

- `models/`, `dataset/`, `test_samples/`, `venv/` and the root application files are never moved.
- Checkpoints, datasets, notebooks, official results and the historical scripts are never edited.
- `MANIFEST.sha256` (repository root) records the SHA-256 of every original file and is never edited.
  Files moved on 2026-12-02 are listed in `RELOCATIONS.sha256` with their original hash; T8 verifies them.
- The app needs the `roberta-base` configuration from the Hugging Face cache (or the internet) on first load.

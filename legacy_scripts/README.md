# Legacy scripts (historical, unchanged)

These eleven scripts were written during development, before the Phase 1 audit (2026-12-01).
On 2026-12-02 they were moved here from the `TapCheck/` root with `git mv` so the root holds only the
application. **Their contents are byte-identical to the originals**; the original paths and SHA-256
hashes are recorded in `RELOCATIONS.sha256` (repository root) and checked by `verification/t8_integrity.py`.

They are kept as a record of how the project was developed. They are **not** part of the application or
of the verification suite, and their outputs are **not** official results. By project decision they are
never edited; corrected versions, if ever needed, will be new files.

| Script | Purpose | Status |
|---|---|---|
| `test_model.py` | Loads `TapCheckPredictor` and prints a success message | Runs (checked 2026-12-02) |
| `inspect_checkpoint.py` | Prints the keys and shapes in `models/best_model.pt` | Runs (checked 2026-12-02) |
| `test_prediction.py` | One prediction on `test_samples/sample.jpg` plus the decision engine | Runs (checked 2026-12-02) |
| `test_prediction_consistency.py` | Repeats one prediction to check it is deterministic | Runs (checked 2026-12-02) |
| `test_multimodal_sensitivity.py` | Same image with different captions | Runs (checked 2026-12-02) |
| `test_modality_ablation.py` | Blanks the text or image input and compares predictions | Runs (checked 2026-12-02) |
| `test_image_swapping.py` | Swaps images between the 5 `from_dataset` samples | Fails: reads `multimodal_only_samples/…`, which is at `dataset/multimodal_only_samples/` |
| `test_real_dataset_samples.py` | Predicts the 5 `from_dataset` samples; wrote `real_dataset_sample_results.csv` | Fails for the same reason |
| `evaluate_100_samples.py` | 100-sample image-swap experiment; wrote `100_sample_mismatch_results.csv` | Fails for the same reason |
| `prepare_100_samples.py` | Downloaded the 98 images in `test_samples/100_samples/` | Fails for the same reason (and needs internet) |
| `prepare_dataset_samples.py` | Downloaded the 5 images in `test_samples/from_dataset/` | Fails for the same reason (and needs internet) |

Further caveats (`docs/LIMITATIONS.md` §3.4): the scripts that read the TSV feed the raw `title`
column, not Fakeddit's `clean_title`, and all results they produced predate the Phase 2 preprocessing
fix, so they must not be compared with the official test metrics. The saved outputs now live in
`../results/`.

## How to run one (if needed)

The scripts assume they run from `TapCheck/` and import `model.py` from there. Run them from
`TapCheck/` with that folder on the import path:

```powershell
cd TapCheck
$env:PYTHONPATH = "."
.\venv\Scripts\python.exe legacy_scripts\test_model.py
```

A script that writes a CSV writes it into the current folder (`TapCheck/`), not into `results/`, so
re-running one never overwrites the saved results.

# TapCheck — Multimodal Fakeddit Category Classifier

Streamlit app that classifies a news headline + image into one of 6 Fakeddit dataset categories (RoBERTa + ResNet50 cosine-fusion, 90% confidence review rule).

## What’s NOT in this repo (too large for GitHub)
- `models/best_model.pt` (**569 MB**, required for predictions) — **download from the GitHub Release asset** `best_model.pt` and place it at `models/best_model.pt` (see below).
- `dataset/multimodal_only_samples/multimodal_train.tsv` (149 MB, training only).

The tokenizer (`models/roberta_tokenizer/`) is included.

## Get the model weights (required)
Download the `best_model.pt` release asset and put it in `models/`:
```bash
mkdir -p models
# Option A: GitHub CLI (recommended)
gh release download --repo aryankarande644-blip/TapCheck-Multimodal-Fakeddit-category-classifier --pattern "best_model.pt" --dir models

# Option B: direct URL (replace <TAG> with the release tag, e.g. v1.0)
curl -L -o models/best_model.pt \
  https://github.com/aryankarande644-blip/TapCheck-Multimodal-Fakeddit-category-classifier/releases/download/<TAG>/best_model.pt
```

## Run locally (Python)
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# ensure models/best_model.pt exists
streamlit run app.py
```
Open http://localhost:8501

## Run with Docker
Prerequisite: put `best_model.pt` in `./models/best_model.pt` (mounted, not baked into the image).

```bash
docker build -t tapcheck .
docker run --rm -p 8501:8501 -v $(pwd)/models:/app/models:ro tapcheck
```
Or with compose:
```bash
docker compose up --build
```
Open http://localhost:8501

## Notes
- The model predicts a Fakeddit dataset category, **not** a fact-check verdict.
- Confidence < 90% is flagged for human review.

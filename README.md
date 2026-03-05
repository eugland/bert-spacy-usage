# AIUse (Standalone)

 https://eugland.github.io/bert-spacy-usage/
 
This is a self-contained mini-project under `aiuse/`.
It does **not** import from `dlpcode`.

## What it loads

1. Classification model (PyTorch + Transformers)
   - `models/classification_model/<version>/model/model.pth`
2. NLP model (spaCy)
   - `models/compliance_model/<version>/bilingual_nlp_model`
3. Compliance recognizer databases (SQLite)
   - `models/compliance_recognizer/<version>/dlp.db`
   - `models/compliance_recognizer/<version>/library.db`

## Setup

```bash
cd aiuse
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

Show loaded model paths and sizes:

```bash
python3 simple_ai_models.py --show-models --mode dbinfo
```

Classify text only:

```bash
python3 simple_ai_models.py --mode classify --text "This is a confidential healthcare document"
```

Extract entities with spaCy model only:

```bash
python3 simple_ai_models.py --mode entities --text "John Doe visited City Hospital on 2025-01-10"
```

Run all together:

```bash
python3 simple_ai_models.py --mode full --text "Patient Alice has treatment records"
```

## Where to use

- Use this folder for quick local model tests and demos.
- Use it when you want model loading/inference without running the full FortiData backend.

## Notes

- `--mode dbinfo` shows recognizer database table stats (loaded and queryable).
- Classification and NLP inference are real model inference from copied assets.

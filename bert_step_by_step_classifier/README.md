# BERT Step-by-Step Classifier

This mini project loads a small BERT-family topic classifier model and shows each inference stage:
1. Input text
2. Tokenization (tokens + token IDs)
3. Raw logits
4. Softmax probabilities
5. Final predicted class
6. Saved visualization image

## Model used
- `typeform/distilbert-base-uncased-mnli` (zero-shot topic classification)

## Setup (PowerShell)
```powershell
cd C:\Users\eugen\dev\ubuntu-fortinet\aiuse\bert_step_by_step_classifier
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run
```powershell
python bert_step_by_step.py
```

Then type any sentence, for example:
- `Apple released a new chip for laptops.`
- `The team won the championship after overtime.`

At startup, enter topic labels as comma-separated text (or press Enter to use defaults).

Type `exit` to stop.

## Output
- Step-by-step text output appears in terminal.
- A chart is saved to `visualizations/prediction_YYYYMMDD_HHMMSS.png` for every input.

## Web App
```powershell
cd C:\Users\eugen\dev\ubuntu-fortinet\aiuse\bert_step_by_step_classifier
pip install -r requirements.txt
streamlit run app.py
```

Then open the local URL shown by Streamlit (usually `http://localhost:8501`).
The web app updates visualization each time you click **Classify** with new input.
Use the sidebar dropdown to switch between:
- Zero-shot topic model (`typeform/distilbert-base-uncased-mnli`)
- Base embedding model (`intfloat/multilingual-e5-small`) with topic similarity scoring
- Local fixed-label model from `../models/classification_model` (via `simple_ai_models.py`)

## Train Your Own Classifier (Web App)
In the app sidebar, open:
1. `Train New Classifier`
2. Upload a CSV with at least two columns (text + label)
3. Choose text/label columns and training settings
4. Click **Start Training**

Trained checkpoints are saved under:
- `bert_step_by_step_classifier/trained_models/e5_classifier_YYYYMMDD_HHMMSS`

## Use Trained Classifier (Web App)
In the app sidebar, open:
1. `Classify With Trained Model`
2. Select one of the saved trained model folders
3. Enter text and click **Classify With Trained Model**

## Model Explainer Webpage
Open this file in your browser to see an interactive step-by-step explanation of spaCy NER and BERT-family classification:
- `bert_step_by_step_classifier/model_explainer.html`

For Git-hosted static serving (for example GitHub Pages with `/docs`), use:
- `docs/model_explainer.html`
- `docs/index.html` (docs landing page)

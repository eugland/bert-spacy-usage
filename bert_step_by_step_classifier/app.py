from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F
try:
    from transformers import AutoModel, AutoTokenizer
except ImportError:
    from transformers.models.auto.modeling_auto import AutoModel
    from transformers.models.auto.tokenization_auto import AutoTokenizer

from bert_step_by_step import (
    DEFAULT_TOPICS,
    classify_with_steps,
    load_model_and_tokenizer,
    parse_topics,
)
from e5_classifier import (
    BASE_MODEL_NAME,
    list_trained_models,
    load_trained_e5_classifier,
    train_e5_classifier,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from simple_ai_models import AIUseEngine  # noqa: E402

TRAINED_MODEL_ROOT = Path(__file__).resolve().parent / "trained_models"
E5_MODEL_NAME = BASE_MODEL_NAME


@st.cache_resource
def get_zero_shot_model():
    return load_model_and_tokenizer()


@st.cache_resource
def get_local_engine():
    engine = AIUseEngine(model_root=ROOT_DIR / "models", device="cpu", progress=False)
    engine.load_classification_model()
    return engine


@st.cache_resource
def get_e5_model():
    tokenizer = AutoTokenizer.from_pretrained(E5_MODEL_NAME)
    model = AutoModel.from_pretrained(E5_MODEL_NAME)
    model.eval()
    return tokenizer, model


@st.cache_resource
def get_trained_model(model_dir_str: str):
    model_dir = Path(model_dir_str)
    return load_trained_e5_classifier(model_dir)


def build_probability_chart(labels, values, title):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.bar(labels, values, color="#4C78A8")
    ax.set_ylim(0, 1)
    ax.set_title(title)
    ax.set_ylabel("Probability")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    return fig


def parse_label_aliases(raw_text: str):
    mapping = {}
    for line in raw_text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key = ""
        value = ""
        if "=" in line:
            key, value = line.split("=", 1)
        elif ":" in line:
            key, value = line.split(":", 1)
        else:
            parts = line.split(None, 1)
            if len(parts) == 2:
                key, value = parts[0], parts[1]
        key = key.strip()
        value = value.strip()
        if key and value:
            mapping[key] = value
    return mapping


def resolve_label_name(raw_label: str, class_index: int, label_aliases):
    return label_aliases.get(raw_label, label_aliases.get(str(class_index), raw_label))


def build_attention_chart(result):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    visible_tokens = result.tokens[:20]
    visible_attention = result.cls_attention[:20]
    ax.bar(range(len(visible_tokens)), visible_attention, color="#54A24B")
    ax.set_xticks(range(len(visible_tokens)))
    ax.set_xticklabels(visible_tokens, rotation=45, ha="right")
    if result.attention_source == "model_attention":
        ax.set_title("Last-Layer Mean Attention From [CLS] To Tokens")
    else:
        ax.set_title("Token Weights (Uniform Fallback)")
    ax.set_ylabel("Attention Weight")
    fig.tight_layout()
    return fig


def classify_local_with_steps(engine: AIUseEngine, text: str, max_length: int = 512):
    encoded = engine.tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
        padding=False,
    )
    input_ids = encoded["input_ids"].to(engine.device)
    attention_mask = encoded.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(engine.device)

    with torch.no_grad():
        outputs = engine.classifier(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits[0]
        probs = torch.softmax(logits, dim=-1).cpu().tolist()

    token_ids = encoded["input_ids"][0].cpu().tolist()
    tokens = engine.tokenizer.convert_ids_to_tokens(token_ids)

    labels = [engine.inverse_label_mapping.get(i, str(i)) for i in range(len(probs))]
    pred_idx = int(torch.argmax(torch.tensor(probs)).item())

    top_indices = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)[:10]
    top_rows = [
        {
            "rank": rank + 1,
            "label": labels[i],
            "class_index": i,
            "probability": probs[i],
            "logit": float(logits[i].item()),
        }
        for rank, i in enumerate(top_indices)
    ]

    return {
        "text": text,
        "tokens": tokens,
        "token_ids": token_ids,
        "logits": logits.cpu().tolist(),
        "probabilities": probs,
        "labels": labels,
        "predicted_label": labels[pred_idx],
        "predicted_confidence": probs[pred_idx],
        "top_rows": top_rows,
    }


def _mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    summed = torch.sum(last_hidden_state * mask, dim=1)
    denom = torch.clamp(mask.sum(dim=1), min=1e-9)
    return summed / denom


def _encode_e5_texts(texts, tokenizer, model, max_length=512):
    encoded = tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
    )
    with torch.no_grad():
        outputs = model(**encoded)
    pooled = _mean_pool(outputs.last_hidden_state, encoded["attention_mask"])
    normalized = F.normalize(pooled, p=2, dim=1)
    return encoded, normalized


def classify_e5_with_steps(text: str, topics, tokenizer, model):
    query_text = f"query: {text}"
    label_texts = [f"passage: This text is about {topic}." for topic in topics]

    query_encoded, query_embedding = _encode_e5_texts([query_text], tokenizer, model)
    _, label_embeddings = _encode_e5_texts(label_texts, tokenizer, model)

    similarities = torch.matmul(label_embeddings, query_embedding.T).squeeze(1)
    probabilities = torch.softmax(similarities, dim=0).tolist()
    predicted_idx = int(torch.argmax(torch.tensor(probabilities)).item())

    token_ids = query_encoded["input_ids"][0].tolist()
    tokens = tokenizer.convert_ids_to_tokens(token_ids)

    rows = [
        {
            "topic": topic,
            "cosine_similarity": float(sim.item()),
            "probability": float(prob),
        }
        for topic, sim, prob in zip(topics, similarities, probabilities)
    ]
    rows.sort(key=lambda x: x["probability"], reverse=True)

    return {
        "text": text,
        "query_text": query_text,
        "tokens": tokens,
        "token_ids": token_ids,
        "topic_rows": rows,
        "predicted_label": topics[predicted_idx],
        "predicted_confidence": probabilities[predicted_idx],
    }


def classify_trained_model(text: str, tokenizer, model, metadata):
    max_length = int(metadata.get("max_length", 256))
    encoded = tokenizer(
        [f"query: {text}"],
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=max_length,
    )
    with torch.no_grad():
        logits = model(
            input_ids=encoded["input_ids"],
            attention_mask=encoded["attention_mask"],
        )[0]
        probs = torch.softmax(logits, dim=-1)

    id2label = {int(k): v for k, v in metadata["id2label"].items()}
    token_ids = encoded["input_ids"][0].tolist()
    tokens = tokenizer.convert_ids_to_tokens(token_ids)
    probs_list = probs.cpu().tolist()
    pred_idx = int(torch.argmax(probs).item())

    rows = []
    for idx, prob in enumerate(probs_list):
        rows.append(
            {
                "label": id2label.get(idx, str(idx)),
                "class_index": idx,
                "probability": float(prob),
                "logit": float(logits[idx].item()),
            }
        )
    rows.sort(key=lambda r: r["probability"], reverse=True)

    return {
        "tokens": tokens,
        "token_ids": token_ids,
        "rows": rows,
        "predicted_label": id2label.get(pred_idx, str(pred_idx)),
        "predicted_confidence": float(probs_list[pred_idx]),
    }


def render_zero_shot_ui(text: str):
    with st.sidebar:
        st.subheader("Topics")
        topic_input = st.text_area(
            "Comma-separated topics",
            ", ".join(DEFAULT_TOPICS),
            height=110,
        )
        topics = parse_topics(topic_input)
        st.write("Using topics:", ", ".join(topics))

    tokenizer, model = get_zero_shot_model()
    with st.spinner("Running zero-shot inference..."):
        result = classify_with_steps(text, topics, tokenizer, model)

    st.subheader("Step 1: Input")
    st.write(result.text)
    st.subheader("Step 2: Tokenization")
    token_rows = [{"index": i, "token": t, "token_id": tid} for i, (t, tid) in enumerate(zip(result.tokens, result.token_ids))]
    st.dataframe(token_rows, use_container_width=True, height=220)
    st.subheader("Step 3: Topic Entailment Logits")
    st.dataframe([{"topic": t, "logit": l} for t, l in zip(result.topics, result.logits)], use_container_width=True, hide_index=True)
    st.subheader("Step 3B: NLI Breakdown (Per Topic)")
    st.dataframe(
        [{"topic": row["topic"], "contradiction": row["contradiction_prob"], "neutral": row["neutral_prob"], "entailment": row["entailment_prob"]} for row in result.nli_breakdown],
        use_container_width=True,
        hide_index=True,
    )
    st.subheader("Step 4: Normalized Topic Probabilities")
    sorted_topic_probs = sorted(zip(result.topics, result.probabilities), key=lambda x: x[1], reverse=True)
    st.dataframe([{"topic": t, "probability": p} for t, p in sorted_topic_probs], use_container_width=True, hide_index=True)
    col1, col2 = st.columns(2)
    with col1:
        st.pyplot(build_probability_chart([x[0] for x in sorted_topic_probs], [x[1] for x in sorted_topic_probs], "Topic Probabilities"))
    with col2:
        st.pyplot(build_attention_chart(result))
    st.subheader("Step 5: Final Prediction")
    st.success(f"{result.predicted_label} ({result.predicted_confidence:.2%})")


def render_e5_ui(text: str):
    with st.sidebar:
        st.subheader("Topics")
        topic_input = st.text_area("Comma-separated topics", ", ".join(DEFAULT_TOPICS), height=110)
        topics = parse_topics(topic_input)
        st.write("Using topics:", ", ".join(topics))

    tokenizer, model = get_e5_model()
    with st.spinner("Running E5 embedding similarity inference..."):
        result = classify_e5_with_steps(text, topics, tokenizer, model)

    st.subheader("Step 1: Input")
    st.write(result["text"])
    st.subheader("Step 2: E5 Query Construction")
    st.code(result["query_text"])
    st.subheader("Step 3: Tokenization (Query)")
    token_rows = [{"index": i, "token": t, "token_id": tid} for i, (t, tid) in enumerate(zip(result["tokens"], result["token_ids"]))]
    st.dataframe(token_rows, use_container_width=True, height=220)
    st.subheader("Step 4: Topic Similarity and Probabilities")
    st.dataframe(result["topic_rows"], use_container_width=True, hide_index=True)
    st.pyplot(build_probability_chart([row["topic"] for row in result["topic_rows"]], [row["probability"] for row in result["topic_rows"]], "E5 Topic Probabilities"))
    st.subheader("Step 5: Final Prediction")
    st.success(f"{result['predicted_label']} ({result['predicted_confidence']:.2%})")


def render_local_model_ui(text: str):
    engine = get_local_engine()
    with st.spinner("Running local model inference..."):
        result = classify_local_with_steps(engine, text)
    st.subheader("Step 1: Input")
    st.write(result["text"])
    st.subheader("Step 2: Tokenization")
    token_rows = [{"index": i, "token": t, "token_id": tid} for i, (t, tid) in enumerate(zip(result["tokens"], result["token_ids"]))]
    st.dataframe(token_rows, use_container_width=True, height=220)
    st.subheader("Step 3: Logits and Probabilities (Top 10 Classes)")
    st.dataframe(result["top_rows"], use_container_width=True, hide_index=True)
    top_labels = [row["label"] for row in result["top_rows"]]
    top_probs = [row["probability"] for row in result["top_rows"]]
    st.pyplot(build_probability_chart(top_labels, top_probs, "Top Class Probabilities"))
    st.subheader("Step 4: Final Prediction")
    st.success(f"{result['predicted_label']} ({result['predicted_confidence']:.2%})")


def render_training_page():
    st.subheader("Train New E5 Classifier")
    st.caption("Upload CSV with text and label columns to fine-tune a classification head on top of multilingual-e5-small.")

    uploaded = st.file_uploader("Training CSV", type=["csv"])
    if uploaded is None:
        return
    df = pd.read_csv(uploaded)
    st.write("Preview", df.head())

    cols = df.columns.tolist()
    text_col = st.selectbox("Text column", cols, index=0 if cols else None)
    label_col = st.selectbox("Label column", cols, index=1 if len(cols) > 1 else 0)

    col1, col2, col3 = st.columns(3)
    epochs = col1.number_input("Epochs", min_value=1, max_value=20, value=2, step=1)
    batch_size = col2.number_input("Batch size", min_value=4, max_value=128, value=16, step=4)
    learning_rate = col3.number_input("Learning rate", min_value=1e-6, max_value=1e-2, value=2e-5, format="%.6f")
    freeze_encoder = st.checkbox("Freeze encoder (train only classification head)", value=False)
    device_choice = st.selectbox(
        "Training device",
        ["auto", "cuda", "cpu"],
        index=0,
        help="auto = use GPU if available; cuda = require GPU; cpu = force CPU.",
    )
    log_every_steps = st.number_input("Log every N batches", min_value=1, max_value=200, value=10, step=1)

    if not st.button("Start Training", type="primary"):
        return

    TRAINED_MODEL_ROOT.mkdir(parents=True, exist_ok=True)
    progress_lines = []
    progress_box = st.empty()

    def progress_callback(msg: str) -> None:
        progress_lines.append(msg)
        progress_box.code("\n".join(progress_lines[-120:]))

    try:
        with st.spinner("Training model... this can take a while on CPU."):
            result = train_e5_classifier(
                df=df,
                text_col=text_col,
                label_col=label_col,
                output_root=TRAINED_MODEL_ROOT,
                model_name=E5_MODEL_NAME,
                epochs=int(epochs),
                batch_size=int(batch_size),
                learning_rate=float(learning_rate),
                freeze_encoder=freeze_encoder,
                device_preference=device_choice,
                progress_callback=progress_callback,
                log_every_steps=int(log_every_steps),
            )
        st.success(f"Training complete. Saved model to: {result.model_dir}")
        st.write(f"Device used: {result.device}")
        st.write(f"Classes: {len(result.labels)}")
        st.write(f"Train size: {result.train_size}, Validation size: {result.val_size}")
        st.dataframe(result.history, use_container_width=True, hide_index=True)
    except Exception as exc:
        st.error(f"Training failed: {exc}")


def render_trained_inference_page():
    st.subheader("Classify With Trained E5 Model")
    TRAINED_MODEL_ROOT.mkdir(parents=True, exist_ok=True)
    model_dirs = list_trained_models(TRAINED_MODEL_ROOT)
    if not model_dirs:
        st.info("No trained models found. Go to 'Train New Classifier' first.")
        return

    options = [str(p) for p in model_dirs]
    selected = st.selectbox("Select trained model", options, index=len(options) - 1)
    alias_text = st.text_area(
        "Optional label translation map",
        value="",
        height=120,
        placeholder="1=World\n2=Sports\n3=Business\n4=Sci/Tech",
        help="Accepted formats per line: key=value, key: value, or key value",
    )
    text = st.text_area("Input text", height=120, placeholder="Type text to classify...")
    if not st.button("Classify With Trained Model", type="primary"):
        return
    if not text.strip():
        st.warning("Enter some text first.")
        return

    try:
        tokenizer, model, metadata = get_trained_model(selected)
        label_aliases = parse_label_aliases(alias_text)
        with st.spinner("Running trained model inference..."):
            result = classify_trained_model(text.strip(), tokenizer, model, metadata)

        translated_rows = []
        for row in result["rows"]:
            translated_rows.append(
                {
                    **row,
                    "display_label": resolve_label_name(row["label"], row["class_index"], label_aliases),
                }
            )
        translated_predicted = resolve_label_name(
            result["predicted_label"],
            next((r["class_index"] for r in result["rows"] if r["label"] == result["predicted_label"]), -1),
            label_aliases,
        )

        st.subheader("Step 1: Input")
        st.write(text.strip())
        st.subheader("Step 2: Tokenization")
        token_rows = [{"index": i, "token": t, "token_id": tid} for i, (t, tid) in enumerate(zip(result["tokens"], result["token_ids"]))]
        st.dataframe(token_rows, use_container_width=True, height=220)
        st.subheader("Step 3: Class Probabilities (Top 10)")
        st.dataframe(translated_rows[:10], use_container_width=True, hide_index=True)
        st.pyplot(
            build_probability_chart(
                [row["display_label"] for row in translated_rows[:10]],
                [row["probability"] for row in translated_rows[:10]],
                "Top 10 Class Probabilities",
            )
        )
        st.subheader("Step 4: Final Prediction")
        st.success(f"{translated_predicted} ({result['predicted_confidence']:.2%})")
    except Exception as exc:
        st.error(f"Inference failed: {exc}")


def render_explorer_page():
    st.subheader("Model Explorer")
    with st.sidebar:
        model_choice = st.selectbox(
            "Choose model",
            [
                "Zero-shot topic (DistilBERT MNLI)",
                "Base embedding model (intfloat/multilingual-e5-small)",
                "Local fixed-label classifier (simple_ai_models)",
            ],
        )
    text = st.text_area("Input text", height=120, placeholder="Type text to classify...")
    if not st.button("Classify", type="primary"):
        return
    if not text.strip():
        st.warning("Enter some text first.")
        return

    if model_choice == "Zero-shot topic (DistilBERT MNLI)":
        render_zero_shot_ui(text.strip())
    elif model_choice == "Base embedding model (intfloat/multilingual-e5-small)":
        render_e5_ui(text.strip())
    else:
        render_local_model_ui(text.strip())


def main():
    st.set_page_config(page_title="Text Classification App", layout="wide")
    st.title("Text Classification - Step by Step")

    page = st.sidebar.radio(
        "Page",
        [
            "Explore Models",
            "Train New Classifier",
            "Classify With Trained Model",
        ],
    )

    if page == "Explore Models":
        render_explorer_page()
    elif page == "Train New Classifier":
        render_training_page()
    else:
        render_trained_inference_page()


if __name__ == "__main__":
    main()

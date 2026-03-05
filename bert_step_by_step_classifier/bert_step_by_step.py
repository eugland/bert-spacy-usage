from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_NAME = "typeform/distilbert-base-uncased-mnli"
OUTPUT_DIR = Path(__file__).parent / "visualizations"
DEFAULT_TOPICS = [
    "technology",
    "business",
    "sports",
    "politics",
    "health",
    "science",
    "entertainment",
]


@dataclass
class ClassificationResult:
    text: str
    topics: List[str]
    tokens: List[str]
    token_ids: List[int]
    logits: List[float]
    probabilities: List[float]
    nli_breakdown: List[dict]
    predicted_label: str
    predicted_confidence: float
    cls_attention: List[float]
    attention_source: str


def load_model_and_tokenizer(model_name: str = MODEL_NAME):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    try:
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            attn_implementation="eager",
        )
    except TypeError:
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.eval()
    return tokenizer, model


def _find_entailment_index(model) -> int:
    id2label = model.config.id2label
    for idx, label in id2label.items():
        if "entail" in label.lower():
            return int(idx)
    return 2


def _find_contradiction_index(model) -> int:
    id2label = model.config.id2label
    for idx, label in id2label.items():
        if "contradict" in label.lower():
            return int(idx)
    return 0


def _find_neutral_index(model) -> int:
    id2label = model.config.id2label
    for idx, label in id2label.items():
        if "neutral" in label.lower():
            return int(idx)
    return 1


def classify_with_steps(text: str, topics: List[str], tokenizer, model) -> ClassificationResult:
    entail_idx = _find_entailment_index(model)
    neutral_idx = _find_neutral_index(model)
    contradiction_idx = _find_contradiction_index(model)

    entailment_logits: List[float] = []
    topic_scores: List[float] = []
    entailment_probs: List[float] = []
    nli_breakdown: List[dict] = []
    chosen_tokens: List[str] = []
    chosen_token_ids: List[int] = []
    chosen_attention: List[float] = []
    chosen_attention_source = "uniform_fallback"

    with torch.no_grad():
        for topic in topics:
            hypothesis = f"This text is about {topic}."
            encoded = tokenizer(text, hypothesis, return_tensors="pt", truncation=True)
            outputs = model(**encoded, output_attentions=True)

            logits = outputs.logits[0]
            probs = torch.softmax(logits, dim=-1)

            contradiction_logit = float(logits[contradiction_idx].item())
            neutral_logit = float(logits[neutral_idx].item())
            entailment_logit = float(logits[entail_idx].item())
            contradiction_prob = float(probs[contradiction_idx].item())
            neutral_prob = float(probs[neutral_idx].item())
            entailment_prob = float(probs[entail_idx].item())

            # Ranking score for topics; higher means "more entailed than contradicted".
            topic_scores.append(entailment_logit - contradiction_logit)
            entailment_logits.append(entailment_logit)
            entailment_probs.append(entailment_prob)
            nli_breakdown.append(
                {
                    "topic": topic,
                    "contradiction_logit": contradiction_logit,
                    "neutral_logit": neutral_logit,
                    "entailment_logit": entailment_logit,
                    "contradiction_prob": contradiction_prob,
                    "neutral_prob": neutral_prob,
                    "entailment_prob": entailment_prob,
                }
            )

    topic_probabilities = torch.softmax(torch.tensor(topic_scores), dim=0).tolist()
    predicted_idx = int(torch.argmax(torch.tensor(topic_probabilities)).item())

    # Re-run with predicted topic for attention visualization.
    with torch.no_grad():
        best_hypothesis = f"This text is about {topics[predicted_idx]}."
        best_encoded = tokenizer(text, best_hypothesis, return_tensors="pt", truncation=True)
        best_outputs = model(**best_encoded, output_attentions=True)
        chosen_token_ids = best_encoded["input_ids"][0].tolist()
        chosen_tokens = tokenizer.convert_ids_to_tokens(chosen_token_ids)

    if best_outputs.attentions and len(best_outputs.attentions) > 0:
        last_layer_attn = best_outputs.attentions[-1][0]
        chosen_attention = last_layer_attn[:, 0, :].mean(dim=0).tolist()
        chosen_attention_source = "model_attention"
    else:
        count = len(chosen_tokens)
        chosen_attention = [1.0 / count] * count

    return ClassificationResult(
        text=text,
        topics=topics,
        tokens=chosen_tokens,
        token_ids=chosen_token_ids,
        logits=entailment_logits,
        probabilities=topic_probabilities,
        nli_breakdown=nli_breakdown,
        predicted_label=topics[predicted_idx],
        predicted_confidence=topic_probabilities[predicted_idx],
        cls_attention=chosen_attention,
        attention_source=chosen_attention_source,
    )


def prob_bar(value: float, width: int = 30) -> str:
    filled = int(round(value * width))
    return "#" * filled + "-" * (width - filled)


def print_step_by_step(result: ClassificationResult) -> None:
    print("\n" + "=" * 80)
    print("STEP 1: INPUT TEXT")
    print(result.text)

    print("\n" + "-" * 80)
    print("STEP 2: TOKENIZATION (premise + predicted-topic hypothesis pair)")
    for idx, (token, token_id) in enumerate(zip(result.tokens, result.token_ids)):
        print(f"{idx:>2}. {token:<15} id={token_id}")

    print("\n" + "-" * 80)
    print("STEP 3: TOPIC ENTAILMENT LOGITS")
    for topic, logit in zip(result.topics, result.logits):
        print(f"{topic:<16} logit={logit: .4f}")

    print("\n" + "-" * 80)
    print("STEP 3B: NLI PROBABILITIES BY TOPIC")
    for row in result.nli_breakdown:
        print(
            f"{row['topic']:<16} "
            f"contradiction={row['contradiction_prob']:.2%}  "
            f"neutral={row['neutral_prob']:.2%}  "
            f"entailment={row['entailment_prob']:.2%}"
        )

    print("\n" + "-" * 80)
    print("STEP 4: NORMALIZED TOPIC PROBABILITIES")
    for topic, prob in sorted(zip(result.topics, result.probabilities), key=lambda x: x[1], reverse=True):
        print(f"{topic:<16} {prob:>7.2%} |{prob_bar(prob)}|")

    print("\n" + "-" * 80)
    print("STEP 5: FINAL PREDICTION")
    print(f"Prediction: {result.predicted_label} ({result.predicted_confidence:.2%})")
    print(f"Token-importance source: {result.attention_source}")


def save_visualization(result: ClassificationResult) -> Path:
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "matplotlib is not installed. Run: pip install -r requirements.txt"
        ) from exc

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = OUTPUT_DIR / f"prediction_{timestamp}.png"

    fig, axes = plt.subplots(2, 1, figsize=(11, 8), gridspec_kw={"height_ratios": [1.2, 1.8]})

    sorted_pairs = sorted(zip(result.topics, result.probabilities), key=lambda x: x[1], reverse=True)
    sorted_topics = [x[0] for x in sorted_pairs]
    sorted_probs = [x[1] for x in sorted_pairs]

    axes[0].bar(sorted_topics, sorted_probs, color="#4C78A8")
    axes[0].set_ylim(0, 1)
    axes[0].set_title("Topic Probabilities")
    axes[0].set_ylabel("Probability")
    axes[0].tick_params(axis="x", rotation=30)

    visible_tokens = result.tokens[:20]
    visible_attention = result.cls_attention[:20]
    axes[1].bar(range(len(visible_tokens)), visible_attention, color="#54A24B")
    axes[1].set_xticks(range(len(visible_tokens)))
    axes[1].set_xticklabels(visible_tokens, rotation=45, ha="right")
    if result.attention_source == "model_attention":
        axes[1].set_title("Last-Layer Mean Attention From [CLS] To Tokens")
    else:
        axes[1].set_title("Token Weights (Uniform Fallback)")
    axes[1].set_ylabel("Attention Weight")

    fig.suptitle(f"Prediction: {result.predicted_label} ({result.predicted_confidence:.2%})")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    return output_path


def parse_topics(user_input: str) -> List[str]:
    cleaned = [part.strip() for part in user_input.split(",") if part.strip()]
    return cleaned if cleaned else DEFAULT_TOPICS


def main() -> None:
    print("Loading tokenizer and model...")
    print(f"Model: {MODEL_NAME}")
    tokenizer, model = load_model_and_tokenizer()

    print("Model ready. Type text and press Enter.")
    print("Type 'exit' to stop.\n")
    print("Enter topics as comma-separated labels (or press Enter for defaults):")
    print(", ".join(DEFAULT_TOPICS))
    topics = parse_topics(input("Topics> ").strip())
    print(f"Using topics: {', '.join(topics)}\n")

    while True:
        user_text = input("Enter text> ").strip()
        if user_text.lower() in {"exit", "quit"}:
            print("Exiting.")
            return
        if not user_text:
            print("Please enter non-empty text.")
            continue

        result = classify_with_steps(user_text, topics, tokenizer, model)
        print_step_by_step(result)
        image_path = save_visualization(result)
        print(f"\nSaved visualization: {image_path}\n")


if __name__ == "__main__":
    main()

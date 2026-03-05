from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, random_split
try:
    from transformers import AutoModel, AutoTokenizer
except ImportError:
    from transformers.models.auto.modeling_auto import AutoModel
    from transformers.models.auto.tokenization_auto import AutoTokenizer

BASE_MODEL_NAME = "intfloat/multilingual-e5-small"


class TextClassificationDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


class E5Classifier(nn.Module):
    def __init__(self, model_name: str, num_labels: int, dropout: float = 0.1):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden_size = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_labels)

    @staticmethod
    def mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1).float()
        summed = (last_hidden_state * mask).sum(dim=1)
        denom = mask.sum(dim=1).clamp(min=1e-9)
        return summed / denom

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = self.mean_pool(outputs.last_hidden_state, attention_mask)
        return self.classifier(self.dropout(pooled))


@dataclass
class TrainResult:
    model_dir: Path
    labels: List[str]
    train_size: int
    val_size: int
    history: List[Dict[str, float]]
    device: str


def _encode_texts(tokenizer, texts: List[str], max_length: int):
    return tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
    )


def _prepare_texts_and_labels(df, text_col: str, label_col: str) -> Tuple[List[str], List[int], Dict[str, int], Dict[int, str]]:
    clean_df = df[[text_col, label_col]].dropna()
    clean_df[text_col] = clean_df[text_col].astype(str)
    clean_df[label_col] = clean_df[label_col].astype(str)

    labels = sorted(clean_df[label_col].unique().tolist())
    label2id = {label: i for i, label in enumerate(labels)}
    id2label = {i: label for label, i in label2id.items()}

    texts = [f"query: {t}" for t in clean_df[text_col].tolist()]
    y = [label2id[label] for label in clean_df[label_col].tolist()]
    return texts, y, label2id, id2label


def train_e5_classifier(
    df,
    text_col: str,
    label_col: str,
    output_root: Path,
    model_name: str = BASE_MODEL_NAME,
    epochs: int = 2,
    batch_size: int = 16,
    learning_rate: float = 2e-5,
    max_length: int = 256,
    validation_split: float = 0.1,
    freeze_encoder: bool = False,
    seed: int = 42,
    device_preference: str = "auto",
    progress_callback: Optional[Callable[[str], None]] = None,
    log_every_steps: int = 10,
) -> TrainResult:
    if len(df) < 10:
        raise ValueError("Dataset is too small. Provide at least 10 rows.")

    texts, y, label2id, id2label = _prepare_texts_and_labels(df, text_col, label_col)
    if len(label2id) < 2:
        raise ValueError("Need at least two label classes for classification.")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    encodings = _encode_texts(tokenizer, texts, max_length=max_length)
    labels_tensor = torch.tensor(y, dtype=torch.long)

    dataset = TextClassificationDataset(encodings, labels_tensor)
    val_size = max(1, int(len(dataset) * validation_split))
    train_size = len(dataset) - val_size
    if train_size < 1:
        raise ValueError("Validation split too large for dataset size.")

    generator = torch.Generator().manual_seed(seed)
    train_ds, val_ds = random_split(dataset, [train_size, val_size], generator=generator)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)

    if device_preference not in {"auto", "cuda", "cpu"}:
        raise ValueError("device_preference must be one of: auto, cuda, cpu")
    if device_preference == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available in this environment.")
        device = torch.device("cuda")
    elif device_preference == "cpu":
        device = torch.device("cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _log(message: str) -> None:
        print(message, flush=True)
        if progress_callback is not None:
            progress_callback(message)
    model = E5Classifier(model_name=model_name, num_labels=len(label2id))
    if freeze_encoder:
        for p in model.encoder.parameters():
            p.requires_grad = False
    model.to(device)

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=learning_rate)
    criterion = nn.CrossEntropyLoss()

    history: List[Dict[str, float]] = []
    _log(
        f"Training start: device={device}, samples={len(dataset)}, "
        f"train={train_size}, val={val_size}, epochs={epochs}, batch_size={batch_size}"
    )
    model.train()
    for epoch in range(1, epochs + 1):
        _log(f"Epoch {epoch}/{epochs} started")
        train_loss = 0.0
        train_correct = 0
        train_count = 0
        total_train_steps = len(train_loader)
        for step_idx, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()
            logits = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            train_loss += float(loss.item()) * labels.size(0)
            preds = torch.argmax(logits, dim=-1)
            train_correct += int((preds == labels).sum().item())
            train_count += labels.size(0)
            if step_idx % log_every_steps == 0 or step_idx == total_train_steps:
                _log(
                    f"Epoch {epoch}/{epochs} step {step_idx}/{total_train_steps} "
                    f"loss={loss.item():.4f}"
                )

        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_count = 0
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)

                logits = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = criterion(logits, labels)
                val_loss += float(loss.item()) * labels.size(0)
                preds = torch.argmax(logits, dim=-1)
                val_correct += int((preds == labels).sum().item())
                val_count += labels.size(0)
        model.train()

        history.append(
            {
                "epoch": float(epoch),
                "train_loss": train_loss / max(1, train_count),
                "train_acc": train_correct / max(1, train_count),
                "val_loss": val_loss / max(1, val_count),
                "val_acc": val_correct / max(1, val_count),
            }
        )
        _log(
            f"Epoch {epoch}/{epochs} complete: "
            f"train_loss={history[-1]['train_loss']:.4f}, train_acc={history[-1]['train_acc']:.4f}, "
            f"val_loss={history[-1]['val_loss']:.4f}, val_acc={history[-1]['val_acc']:.4f}"
        )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_dir = output_root / f"e5_classifier_{timestamp}"
    model_dir.mkdir(parents=True, exist_ok=True)

    torch.save(model.state_dict(), model_dir / "model.pt")
    tokenizer.save_pretrained(model_dir / "tokenizer")
    with open(model_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "base_model": model_name,
                "label2id": label2id,
                "id2label": {str(k): v for k, v in id2label.items()},
                "text_prefix": "query: ",
                "max_length": max_length,
                "freeze_encoder": freeze_encoder,
                "device": str(device),
                "history": history,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    _log(f"Training finished. Model saved to {model_dir}")

    return TrainResult(
        model_dir=model_dir,
        labels=list(label2id.keys()),
        train_size=train_size,
        val_size=val_size,
        history=history,
        device=str(device),
    )


def list_trained_models(output_root: Path) -> List[Path]:
    if not output_root.exists():
        return []
    return sorted([p for p in output_root.iterdir() if p.is_dir() and (p / "metadata.json").exists()])


def load_trained_e5_classifier(model_dir: Path):
    with open(model_dir / "metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)

    base_model = metadata["base_model"]
    id2label = {int(k): v for k, v in metadata["id2label"].items()}
    tokenizer = AutoTokenizer.from_pretrained(model_dir / "tokenizer")
    model = E5Classifier(model_name=base_model, num_labels=len(id2label))
    state_dict = torch.load(model_dir / "model.pt", map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()
    return tokenizer, model, metadata

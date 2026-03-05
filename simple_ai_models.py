#!/usr/bin/env python3
"""
Standalone AIUse demo project.

This file intentionally does NOT import from the main dlpcode project.
It loads copied model assets from ./models.

Loaded assets:
1) Classification model (PyTorch + Transformers)
2) NLP NER model (spaCy)
3) Compliance recognizer databases (SQLite files)
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import spacy
except Exception:
    spacy = None

try:
    import torch
    import torch.nn as nn
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    from transformers.modeling_outputs import SequenceClassifierOutput
except Exception:
    torch = None
    nn = None
    AutoConfig = None
    AutoModel = None
    AutoTokenizer = None
    SequenceClassifierOutput = None


# ----- Classification backbone copied as standalone implementation -----
if nn is not None and AutoModel is not None and SequenceClassifierOutput is not None:
    class EmbeddingBackboneForSequenceClassification(nn.Module):
        """Encoder + masked mean pooling + linear classification head."""

        def __init__(self, backbone_config: AutoConfig, num_labels: int):
            super().__init__()
            self.encoder = AutoModel.from_config(backbone_config)
            hidden_size = self.encoder.config.hidden_size

            self.num_labels = num_labels
            self.dropout = nn.Dropout(getattr(self.encoder.config, "hidden_dropout_prob", 0.1))
            self.classifier = nn.Linear(hidden_size, num_labels)

            self.config = self.encoder.config
            self.config.num_labels = num_labels

        def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
            outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
            if not hasattr(outputs, "last_hidden_state") or outputs.last_hidden_state is None:
                raise ValueError("Encoder output missing last_hidden_state")

            last_hidden_state = outputs.last_hidden_state

            if attention_mask is None:
                pooled = last_hidden_state.mean(dim=1)
            else:
                mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
                sum_embeddings = (last_hidden_state * mask).sum(dim=1)
                denom = mask.sum(dim=1).clamp(min=1e-6)
                pooled = sum_embeddings / denom

            pooled = self.dropout(pooled)
            logits = self.classifier(pooled)

            loss = None
            if labels is not None:
                loss = nn.CrossEntropyLoss()(logits.view(-1, self.num_labels), labels.view(-1))

            return SequenceClassifierOutput(
                loss=loss,
                logits=logits,
                hidden_states=getattr(outputs, "hidden_states", None),
                attentions=getattr(outputs, "attentions", None),
            )
else:
    class EmbeddingBackboneForSequenceClassification:
        def __init__(self, *args, **kwargs):
            raise RuntimeError(
                "Classification dependencies are missing. Install torch and transformers."
            )


@dataclass
class ModelPaths:
    model_root: Path
    classification_version_dir: Path
    compliance_model_version_dir: Path
    compliance_recognizer_version_dir: Path

    classification_model_dir: Path
    classification_model_file: Path
    classification_label_mapping_file: Path

    nlp_model_dir: Path

    recognizer_dlp_db: Path
    recognizer_library_db: Path


class AIUseEngine:
    """
    Self-contained loader and inference helper.

    Use this when you want a single script that loads copied model assets
    without the main FortiData service runtime.
    """

    def __init__(self, model_root: str | Path = "models", device: str = "cpu", progress: bool = True):
        self.progress = progress
        self.base_dir = Path(__file__).resolve().parent
        self.model_root = (self.base_dir / model_root).resolve()
        if not self.model_root.exists():
            raise FileNotFoundError(f"Model root not found: {self.model_root}")

        self._step(f"Initialize engine (device={device}, model_root={self.model_root})")
        self.device = torch.device(device) if torch is not None else device
        self.paths = self._discover_paths(self.model_root)

        self.classifier = None
        self.tokenizer = None
        self.label_mapping = None
        self.inverse_label_mapping = None
        self.nlp = None
        self.dlp_db_conn = None
        self.library_db_conn = None

    def _step(self, message: str) -> None:
        if self.progress:
            print(f"[STEP] {message}", flush=True)

    def _latest_version_dir(self, base: Path) -> Path:
        versions = sorted([p for p in base.iterdir() if p.is_dir()])
        if not versions:
            raise FileNotFoundError(f"No version folders in {base}")
        return versions[-1]

    def _discover_paths(self, root: Path) -> ModelPaths:
        self._step("Discover model asset paths and latest versions")
        cls_base = root / "classification_model"
        nlp_base = root / "compliance_model"
        rec_base = root / "compliance_recognizer"

        cls_ver = self._latest_version_dir(cls_base)
        nlp_ver = self._latest_version_dir(nlp_base)
        rec_ver = self._latest_version_dir(rec_base)

        classification_model_dir = cls_ver / "model"
        classification_model_file = classification_model_dir / "model.pth"
        classification_label_mapping_file = classification_model_dir / "label_mapping.json"

        nlp_model_dir = nlp_ver / "bilingual_nlp_model"

        recognizer_dlp_db = rec_ver / "dlp.db"
        recognizer_library_db = rec_ver / "library.db"

        return ModelPaths(
            model_root=root,
            classification_version_dir=cls_ver,
            compliance_model_version_dir=nlp_ver,
            compliance_recognizer_version_dir=rec_ver,
            classification_model_dir=classification_model_dir,
            classification_model_file=classification_model_file,
            classification_label_mapping_file=classification_label_mapping_file,
            nlp_model_dir=nlp_model_dir,
            recognizer_dlp_db=recognizer_dlp_db,
            recognizer_library_db=recognizer_library_db,
        )

    def load_classification_model(self) -> None:
        if torch is None or AutoConfig is None or AutoTokenizer is None:
            raise RuntimeError("Missing dependencies for classification: torch + transformers")
        model_dir = self.paths.classification_model_dir
        model_file = self.paths.classification_model_file

        self._step("Load classification model metadata")
        if not model_file.exists():
            raise FileNotFoundError(f"Missing classification model: {model_file}")

        with open(self.paths.classification_label_mapping_file, "r", encoding="utf-8") as f:
            self.label_mapping = json.load(f)
        self.inverse_label_mapping = {v: k for k, v in self.label_mapping.items()}

        self._step("Build classification model architecture and load checkpoint")
        config = AutoConfig.from_pretrained(str(model_dir), local_files_only=True)
        model = EmbeddingBackboneForSequenceClassification(
            backbone_config=config,
            num_labels=config.num_labels,
        )
        state_dict = torch.load(str(model_file), map_location=self.device)
        model.load_state_dict(state_dict)
        model.to(self.device)
        model.eval()

        self._step("Load classification tokenizer")
        tokenizer_dir = model_dir / "tokenizer"
        self.tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir), local_files_only=True)
        self.classifier = model

    def load_nlp_model(self) -> None:
        if spacy is None:
            raise RuntimeError("Missing dependency for entity extraction: spacy")
        self._step("Load spaCy NLP model")
        if not self.paths.nlp_model_dir.exists():
            raise FileNotFoundError(f"Missing NLP model dir: {self.paths.nlp_model_dir}")
        self.nlp = spacy.load(str(self.paths.nlp_model_dir))

    def load_recognizer_dbs(self) -> None:
        self._step("Connect compliance recognizer SQLite databases")
        if not self.paths.recognizer_dlp_db.exists():
            raise FileNotFoundError(f"Missing dlp.db: {self.paths.recognizer_dlp_db}")
        if not self.paths.recognizer_library_db.exists():
            raise FileNotFoundError(f"Missing library.db: {self.paths.recognizer_library_db}")

        self.dlp_db_conn = sqlite3.connect(str(self.paths.recognizer_dlp_db))
        self.library_db_conn = sqlite3.connect(str(self.paths.recognizer_library_db))

    def load_all(self) -> None:
        self._step("Start loading all assets")
        self.load_classification_model()
        self.load_nlp_model()
        self.load_recognizer_dbs()
        self._step("All assets loaded")

    def classify(self, text: str, max_length: int = 512) -> dict[str, Any]:
        self._step("Run text classification")
        if self.classifier is None or self.tokenizer is None:
            raise RuntimeError("Classification model is not loaded. Call load_all() first.")

        encoded = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
            padding=False,
        )
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)

        with torch.no_grad():
            outputs = self.classifier(input_ids=input_ids, attention_mask=attention_mask)
            probs = torch.softmax(outputs.logits, dim=-1).cpu().numpy()[0]

        pred_idx = int(probs.argmax())
        pred_label = self.inverse_label_mapping.get(pred_idx, str(pred_idx))

        return {
            "label": pred_label,
            "class_index": pred_idx,
            "probability": float(probs[pred_idx]),
            "top5": [
                {
                    "label": self.inverse_label_mapping.get(int(i), str(int(i))),
                    "class_index": int(i),
                    "probability": float(probs[i]),
                }
                for i in probs.argsort()[-5:][::-1]
            ],
        }

    def extract_entities(self, text: str) -> dict[str, Any]:
        self._step("Run entity extraction with spaCy model")
        if self.nlp is None:
            raise RuntimeError("NLP model is not loaded. Call load_all() first.")

        doc = self.nlp(text)
        entities = [
            {
                "text": ent.text,
                "label": ent.label_,
                "start": ent.start_char,
                "end": ent.end_char,
            }
            for ent in doc.ents
        ]
        return {"entities": entities, "count": len(entities)}

    def _db_summary(self, conn: sqlite3.Connection) -> dict[str, Any]:
        cur = conn.cursor()
        cur.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
        tables = [r[0] for r in cur.fetchall()]

        table_counts: dict[str, int | str] = {}
        for t in tables[:20]:
            try:
                cur.execute(f"SELECT COUNT(*) FROM \"{t}\"")
                table_counts[t] = int(cur.fetchone()[0])
            except Exception:
                table_counts[t] = "n/a"

        return {"table_count": len(tables), "sample_table_rows": table_counts}

    def recognizer_db_info(self) -> dict[str, Any]:
        self._step("Query recognizer database summary")
        if self.dlp_db_conn is None or self.library_db_conn is None:
            raise RuntimeError("Recognizer DBs are not loaded. Call load_all() first.")

        return {
            "dlp_db": self._db_summary(self.dlp_db_conn),
            "library_db": self._db_summary(self.library_db_conn),
        }

    def show_loaded_assets(self) -> dict[str, Any]:
        def size_of(path: Path) -> int | None:
            return path.stat().st_size if path.exists() else None

        return {
            "model_root": str(self.paths.model_root),
            "classification": {
                "version_dir": str(self.paths.classification_version_dir),
                "model_dir": str(self.paths.classification_model_dir),
                "model_file": str(self.paths.classification_model_file),
                "model_size_bytes": size_of(self.paths.classification_model_file),
                "label_mapping": str(self.paths.classification_label_mapping_file),
            },
            "nlp": {
                "version_dir": str(self.paths.compliance_model_version_dir),
                "model_dir": str(self.paths.nlp_model_dir),
                "loaded": self.nlp is not None,
            },
            "recognizer": {
                "version_dir": str(self.paths.compliance_recognizer_version_dir),
                "dlp_db": str(self.paths.recognizer_dlp_db),
                "dlp_db_size_bytes": size_of(self.paths.recognizer_dlp_db),
                "library_db": str(self.paths.recognizer_library_db),
                "library_db_size_bytes": size_of(self.paths.recognizer_library_db),
                "loaded": self.dlp_db_conn is not None and self.library_db_conn is not None,
            },
        }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Standalone AIUse model loader")
    parser.add_argument("--model-root", default="models", help="Folder containing copied model directories")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="Torch device")
    parser.add_argument("--show-models", action="store_true", help="Show model paths/sizes")
    parser.add_argument("--no-progress", action="store_true", help="Disable step-by-step progress output")
    parser.add_argument("--mode", choices=["full", "classify", "entities", "dbinfo"], default="full")
    parser.add_argument("--text", default="", help="Input text")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if not args.show_models and args.mode in {"classify", "entities", "full"} and not args.text:
        parser.error("--text is required for classify/entities/full")

    engine = AIUseEngine(
        model_root=args.model_root,
        device=args.device,
        progress=not args.no_progress,
    )
    if args.mode == "dbinfo":
        engine.load_recognizer_dbs()
    elif args.mode == "classify":
        engine.load_classification_model()
    elif args.mode == "entities":
        engine.load_nlp_model()
    elif args.mode == "full":
        engine.load_all()

    output: dict[str, Any] = {}

    if args.show_models:
        engine._step("Collect loaded asset details")
        output["models"] = engine.show_loaded_assets()

    if args.mode == "classify":
        output["result"] = engine.classify(args.text)
    elif args.mode == "entities":
        output["result"] = engine.extract_entities(args.text)
    elif args.mode == "dbinfo":
        output["result"] = engine.recognizer_db_info()
    elif args.mode == "full":
        output["result"] = {
            "classification": engine.classify(args.text),
            "entities": engine.extract_entities(args.text),
            "recognizer_db": engine.recognizer_db_info(),
        }

    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

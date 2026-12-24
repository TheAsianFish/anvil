"""A frozen sentence encoder and the linear heads that read it.

The encoder is never trained: a text becomes the mean of its token vectors, scaled to unit
length (what sentence-transformers computes for `all-MiniLM-L6-v2`), and a task is one weight
matrix on top. Many heads can share one encoder, so the ONNX export
(`anvil.export.export_encoder`) puts the pooled vector in the graph and leaves the heads out.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch

from anvil.errors import StudentError

FloatArray = npt.NDArray[np.float32]


class UnitPooled(torch.nn.Module):
    """Token ids to one unit vector per text: the mean of the last hidden layer over the real
    (non-padding) tokens, L2-normalised. PyTorch scoring and the ONNX export both run this
    module, so the two cannot pool differently."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        hidden = self.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        unit: torch.Tensor = torch.nn.functional.normalize(pooled, p=2.0, dim=1)
        return unit


class FrozenEncoder:
    """A Hugging Face encoder used only to embed; `max_length` is the truncation in tokens."""

    def __init__(
        self,
        model: Any,  # Any: a transformers PreTrainedModel returning `last_hidden_state`
        tokenizer: Any,  # Any: a transformers fast tokenizer
        max_length: int,
        name: str = "",
        revision: str | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.name = name
        self.revision = revision
        self.module = UnitPooled(model).eval()

    @classmethod
    def load(cls, name: str, max_length: int, revision: str | None = None) -> FrozenEncoder:
        from transformers import AutoModel, AutoTokenizer

        try:
            tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
            model = AutoModel.from_pretrained(name, revision=revision)
        except (OSError, ValueError) as exc:
            raise StudentError(
                f"could not load encoder {name!r} at revision {revision}: {exc}; check the"
                " model id and the network"
            ) from exc
        return cls(model, tokenizer, max_length, name, revision)

    def truncated_at(self, max_length: int) -> FrozenEncoder:
        """The same weights with another truncation length."""
        return FrozenEncoder(self.model, self.tokenizer, max_length, self.name, self.revision)

    @property
    def dim(self) -> int:
        return int(self.model.config.hidden_size)

    @torch.no_grad()
    def embed(self, texts: Sequence[str], batch_size: int = 64) -> FloatArray:
        """One unit vector per text, shape (len(texts), dim)."""
        out: list[FloatArray] = []
        for start in range(0, len(texts), batch_size):
            enc = self.tokenizer(
                list(texts[start : start + batch_size]),
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            out.append(self.module(enc["input_ids"], enc["attention_mask"]).float().numpy())
        if not out:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.concatenate(out).astype(np.float32)

    @torch.no_grad()
    def embed_poolings(self, texts: Sequence[str], batch_size: int = 64) -> dict[str, FloatArray]:
        """Unit vectors under each pooling the model offers: `mean` (what `embed` returns), `cls`
        (the first token) and, if the checkpoint has one, `pooler` (the layer BERT's sequence
        classifier reads)."""
        out: dict[str, list[FloatArray]] = {}
        for start in range(0, len(texts), batch_size):
            batch = list(texts[start : start + batch_size])
            enc = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            got = self.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
            vectors = {"cls": got.last_hidden_state[:, 0]}
            if getattr(got, "pooler_output", None) is not None:
                vectors["pooler"] = got.pooler_output
            out.setdefault("mean", []).append(self.embed(batch, batch_size))
            for key, value in vectors.items():
                unit = torch.nn.functional.normalize(value, p=2.0, dim=1)
                out.setdefault(key, []).append(unit.float().numpy())
        return {key: np.concatenate(parts) for key, parts in out.items()}


@dataclass(frozen=True)
class LinearHead:
    """`logits = embeddings @ weight.T + bias`, one row of `weight` per label."""

    labels: tuple[str, ...]
    weight: FloatArray  # (labels, dim)
    bias: FloatArray  # (labels,)

    def __post_init__(self) -> None:
        k = len(self.labels)
        if self.weight.ndim != 2 or self.weight.shape[0] != k or self.bias.shape != (k,):
            raise StudentError(
                f"a head for {k} labels needs weight ({k}, dim) and bias ({k},), got"
                f" {self.weight.shape} and {self.bias.shape}"
            )

    def logits(self, embeddings: FloatArray) -> FloatArray:
        out: FloatArray = (embeddings @ self.weight.T + self.bias).astype(np.float32)
        return out

    def predict(self, embeddings: FloatArray) -> list[str]:
        return [self.labels[i] for i in self.logits(embeddings).argmax(axis=1)]

    def save(self, path: Path) -> None:
        np.savez_compressed(path, labels=np.array(self.labels), weight=self.weight, bias=self.bias)

    @classmethod
    def load(cls, path: Path) -> LinearHead:
        try:
            with np.load(path) as saved:
                labels = tuple(str(x) for x in saved["labels"])
                return cls(labels, saved["weight"], saved["bias"])
        except (OSError, KeyError, ValueError) as exc:
            raise StudentError(f"{path} is not a saved linear head: {exc}") from exc

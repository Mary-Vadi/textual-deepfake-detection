"""Semantic agent: what the text says and how its ideas flow.

Each sentence is embedded with a small sentence-transformer. The document vector
(mean of sentence vectors) goes into a linear classifier, together with three
flow features: how similar neighbouring sentences are, how much that varies, and
how far the topic drifts between the first and second half. Model text is often
smoother and more on-topic than human writing, which jumps around.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from textsleuth.agents.base import Agent
from textsleuth.text import split_sentences

FLOW_FEATURES = ["coherence_mean", "coherence_std", "topic_drift"]
MAX_SENTENCES = 64


class Embedder(Protocol):
    dim: int

    def encode(self, sentences: list[str]) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    def __init__(
        self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", device: str | None = None
    ):
        self.model_name = model_name
        self.device = device
        self._model = None
        self.dim = 384

    def encode(self, sentences: list[str]) -> np.ndarray:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device=self.device)
            self.dim = self._model.get_sentence_embedding_dimension()
        return self._model.encode(sentences, normalize_embeddings=True, convert_to_numpy=True)


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


class SemanticAgent(Agent):
    name = "semantic"
    descriptions = {
        "coherence_mean": "Similarity between neighbouring sentences",
        "coherence_std": "Variation in sentence-to-sentence similarity",
        "topic_drift": "Topic drift between first and second half",
    }
    top_k = 2

    def __init__(self, model=None, embedder: Embedder | None = None):
        super().__init__(model)
        self.embedder = embedder or SentenceTransformerEmbedder()

    @property
    def feature_names(self) -> list[str]:
        return [f"emb_{i}" for i in range(self.embedder.dim)] + FLOW_FEATURES

    def skip_reason(self, prof):
        if prof["words"] < 20:
            return "fewer than 20 words"
        return None

    def base_reliability(self, prof):
        return min(1.0, prof["words"] / 80.0) ** 0.5

    def extract(self, text: str) -> np.ndarray:
        sents = [s.text for s in split_sentences(text)][:MAX_SENTENCES] or [text]
        E = np.asarray(self.embedder.encode(sents), dtype=float)
        doc = _unit(E.mean(axis=0))
        if len(E) > 1:
            sims = np.sum(E[1:] * E[:-1], axis=1)
            coh_mean, coh_std = float(sims.mean()), float(sims.std())
            half = len(E) // 2
            drift = 1.0 - float(_unit(E[:half].mean(0)) @ _unit(E[half:].mean(0)))
        else:
            coh_mean, coh_std, drift = 1.0, 0.0, 0.0
        return np.concatenate([doc, [coh_mean, coh_std, drift]])

    def _centroid_sims(self, x: np.ndarray) -> tuple[float, float]:
        d = self.embedder.dim
        doc = _unit(x[:d])
        human = _unit(self.model.human_mean[:d])
        ai = _unit(self.model.ai_mean[:d])
        return float(doc @ human), float(doc @ ai)

    def display_features(self, x):
        d = self.embedder.dim
        out = {n: round(float(v), 4) for n, v in zip(FLOW_FEATURES, x[d:])}
        if self.model is not None:
            h, a = self._centroid_sims(x)
            out |= {"sim_to_human_centroid": round(h, 4), "sim_to_ai_centroid": round(a, 4)}
        return out

    def describe(self, x):
        lines = super().describe(x)
        h, a = self._centroid_sims(x)
        content = float(self.model.contributions(x)[: self.embedder.dim].sum())
        if abs(content) >= 0.3:
            side = "AI" if content > 0 else "human"
            lines.insert(
                0,
                f"The content itself reads more like the {side} training texts "
                f"(similarity to human centroid {h:.2f}, to AI centroid {a:.2f}).",
            )
        return lines

"""Statistical agent: how predictable the text is to a language model.

Generated text tends to sit in the high-probability region of the model that wrote
it, and a different, smaller model still notices some of that. The agent scores the
text with a causal LM (GPT-2 by default) and summarises the token-level statistics.

The Fast-DetectGPT criterion is computed analytically from the same forward pass:
how far the observed log-likelihood is above what the model itself would expect,
in units of the expected spread (Bao et al., 2024).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from textsleuth.agents.base import Agent

FEATURES = [
    "mean_logp",
    "std_logp",
    "mean_logrank",
    "mean_entropy",
    "top1_rate",
    "lrr",
    "fast_detect_curvature",
]


@dataclass
class TokenStats:
    logp: np.ndarray  # log p of each observed token
    logrank: np.ndarray  # log of its rank under the model (0 = the model's top choice)
    entropy: np.ndarray  # entropy of the predictive distribution
    expected_logp: np.ndarray  # E[log p] under the model's own distribution
    var_logp: np.ndarray  # Var[log p] under the model's own distribution

    def __len__(self) -> int:
        return len(self.logp)


class LanguageModel(Protocol):
    def token_stats(self, text: str) -> TokenStats: ...


def token_stats_from_logits(logits: np.ndarray, targets: np.ndarray) -> TokenStats:
    """Numpy reference implementation. ``logits[t]`` predicts ``targets[t]``."""
    logits = np.asarray(logits, dtype=np.float64)
    shifted = logits - logits.max(axis=-1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
    probs = np.exp(log_probs)
    idx = np.arange(len(targets))
    logp = log_probs[idx, targets]
    rank = (log_probs > logp[:, None]).sum(axis=-1) + 1
    expected = (probs * log_probs).sum(axis=-1)
    var = (probs * log_probs**2).sum(axis=-1) - expected**2
    return TokenStats(logp, np.log(rank), -expected, expected, var)


def summarise(stats: TokenStats) -> dict[str, float]:
    n = len(stats)
    if n == 0:
        return dict.fromkeys(FEATURES, 0.0)
    mean_logp = float(stats.logp.mean())
    mean_logrank = float(stats.logrank.mean())
    curvature = float(
        (stats.logp.sum() - stats.expected_logp.sum()) / np.sqrt(max(stats.var_logp.sum(), 1e-9))
    )
    return {
        "mean_logp": mean_logp,
        "std_logp": float(stats.logp.std()),
        "mean_logrank": mean_logrank,
        "mean_entropy": float(stats.entropy.mean()),
        "top1_rate": float((stats.logrank == 0).mean()),
        "lrr": -mean_logp / max(mean_logrank, 1e-3),
        "fast_detect_curvature": curvature,
    }


class HFCausalLM:
    """Token statistics from a Hugging Face causal LM. Loaded on first use."""

    def __init__(self, model_name: str = "gpt2", device: str | None = None, max_tokens: int = 512):
        self.model_name = model_name
        self.device = device
        self.max_tokens = max_tokens
        self._model = None
        self._tokenizer = None

    def _load(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForCausalLM.from_pretrained(self.model_name).to(self.device).eval()

    def token_stats(self, text: str) -> TokenStats:
        import torch

        if self._model is None:
            self._load()
        tok = self._tokenizer
        ids = tok(text, truncation=True, max_length=self.max_tokens - 1)["input_ids"]
        # Prepend BOS so the first real token gets scored too.
        bos = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
        input_ids = torch.tensor([[bos, *ids]], device=self.device)
        with torch.no_grad():
            logits = self._model(input_ids).logits[0, :-1].float()
        targets = input_ids[0, 1:]
        log_probs = torch.log_softmax(logits, dim=-1)
        probs = log_probs.exp()
        logp = log_probs.gather(-1, targets[:, None]).squeeze(-1)
        rank = (log_probs > logp[:, None]).sum(-1) + 1
        expected = (probs * log_probs).sum(-1)
        var = (probs * log_probs.pow(2)).sum(-1) - expected.pow(2)
        to_np = lambda t: t.detach().cpu().double().numpy()  # noqa: E731
        return TokenStats(
            to_np(logp), np.log(to_np(rank)), -to_np(expected), to_np(expected), to_np(var)
        )


class StatisticalAgent(Agent):
    name = "statistical"
    descriptions = {
        "mean_logp": "Average token log-probability",
        "std_logp": "Spread of token log-probabilities",
        "mean_logrank": "Average log-rank of the actual tokens",
        "mean_entropy": "Average predictive entropy",
        "top1_rate": "Share of tokens that were the model's first choice",
        "lrr": "Log-likelihood to log-rank ratio",
        "fast_detect_curvature": "Fast-DetectGPT curvature",
    }

    def __init__(self, model=None, lm: LanguageModel | None = None):
        super().__init__(model)
        self.lm = lm or HFCausalLM()

    @property
    def feature_names(self) -> list[str]:
        return FEATURES

    def skip_reason(self, prof):
        if prof["words"] < 40:
            return "fewer than 40 words; token statistics are too noisy"
        return None

    def base_reliability(self, prof):
        rel = min(1.0, prof["words"] / 200.0) ** 0.5
        if prof["ascii_ratio"] < 0.9:
            rel *= 0.3  # the default scorer is an English model
        return rel

    def extract(self, text: str) -> np.ndarray:
        stats = summarise(self.lm.token_stats(text))
        return np.array([stats[f] for f in FEATURES], dtype=float)

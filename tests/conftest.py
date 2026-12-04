"""Fixtures with fake backends, so the test suite needs no model downloads.

The synthetic corpus is deliberately easy: "AI" texts use even sentence lengths,
formal connectives and a small common vocabulary; "human" texts vary sentence
length, use contractions and first person, and pick rarer words. That is enough to
check that the plumbing (fitting, combining, thresholds, scanning, API) works.
"""

from __future__ import annotations

import hashlib
import random

import numpy as np
import pandas as pd
import pytest

from textsleuth.agents.statistical import TokenStats
from textsleuth.meta import MetaAgent
from textsleuth.text import words
from textsleuth.training import TrainConfig, train

COMMON = (
    "system process result data model important approach various significant "
    "provide ensure overall key aspect role effective impact develop"
).split()
RARE = (
    "kettle drizzle grumpy wobbly sprocket marmalade tangent quirky fiddle bramble "
    "scuff gusty clatter pebble snarky dawdle muddle zany crumpet jostle"
).split()
CONNECTIVES = ["Moreover", "Furthermore", "Additionally", "Overall", "Importantly"]


def ai_text(rng: random.Random, n: int = 7) -> str:
    out = []
    for i in range(n):
        body = " ".join(rng.choice(COMMON) for _ in range(11))
        lead = rng.choice(CONNECTIVES) + ", the" if i % 2 else "The"
        out.append(f"{lead} {body}.")
    return " ".join(out)


def human_text(rng: random.Random, n: int = 7) -> str:
    out = []
    for _ in range(n):
        k = rng.choice([3, 5, 9, 16, 22])
        body = " ".join(rng.choice(RARE) for _ in range(k))
        opener = rng.choice(["I", "We", "Honestly I", "My", "It's", "Don't"])
        end = rng.choice([".", ".", "?", "!"])
        out.append(f"{opener} {body}{end}")
    return " ".join(out)


class FakeLM:
    """Common words are predictable, rare ones are not."""

    def token_stats(self, text: str) -> TokenStats:
        ws = [w.lower() for w in words(text)] or ["x"]
        logp = np.array([-1.0 if w in COMMON else -6.0 for w in ws])
        logrank = np.where(logp > -2, 0.0, np.log(40.0))
        n = len(ws)
        return TokenStats(logp, logrank, np.full(n, 3.0), np.full(n, -3.0), np.full(n, 4.0))


class FakeEmbedder:
    dim = 16

    def encode(self, sentences):
        out = np.zeros((len(sentences), self.dim))
        for i, s in enumerate(sentences):
            for w in words(s.lower()):
                out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


def corpus(n: int, seed: int) -> pd.DataFrame:
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        label = i % 2
        text = ai_text(rng) if label else human_text(rng)
        rows.append(
            {
                "text": text,
                "label": label,
                "domain": rng.choice(["news", "essays"]),
                "generator": "fake" if label else "human",
            }
        )
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("run")
    cfg = TrainConfig(
        dataset="synthetic",
        min_words=10,
        cache_dir="",
        lm="fake",
        embedder="fake",
        models_dir=str(root / "models"),
        results_dir=str(root / "results"),
    )
    splits = {"train": corpus(160, 1), "valid": corpus(120, 2), "test": corpus(80, 3)}
    results = train(cfg, lm=FakeLM(), embedder=FakeEmbedder(), splits=splits)
    return cfg, results


@pytest.fixture(scope="session")
def detector(trained) -> MetaAgent:
    cfg, _ = trained
    return MetaAgent.load(cfg.models_dir, lm=FakeLM(), embedder=FakeEmbedder())


@pytest.fixture
def rng():
    return random.Random(99)

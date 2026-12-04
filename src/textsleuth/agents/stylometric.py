"""Stylometric agent: how the text is written, not what it says.

Everything here is plain Python. The features are the usual suspects from the
authorship literature plus a few that tend to separate model output from people:
very even sentence lengths, low lexical repetition at the trigram level but also
few contractions, typos-free punctuation and similar sentence openings.
"""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

from textsleuth.agents.base import Agent
from textsleuth.text import count_syllables, paragraphs, split_sentences, words

FUNCTION_WORDS = frozenset(
    """
a about above after again against all am an and any are as at be because been before being
below between both but by can could did do does doing down during each few for from further
had has have having he her here hers herself him himself his how i if in into is it its itself
just me more most my myself no nor not now of off on once only or other our ours ourselves out
over own same she should so some such than that the their theirs them themselves then there
these they this those through to too under until up very was we were what when where which
while who whom why will with would you your yours yourself yourselves
""".split()
)

FIRST_PERSON = frozenset({"i", "me", "my", "mine", "myself", "we", "us", "our", "ours"})
HEDGES = frozenset(
    {
        "however",
        "moreover",
        "furthermore",
        "additionally",
        "overall",
        "ultimately",
        "notably",
        "importantly",
        "consequently",
        "therefore",
        "thus",
    }
)
_CONTRACTION = re.compile(r"\b\w+['’](?:s|t|re|ve|ll|d|m)\b", re.IGNORECASE)
_PUNCT = re.compile(r"[,;:!?\-–—()\"'…]")
_LIST_LINE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+", re.MULTILINE)

FEATURES = [
    "sent_len_mean",
    "sent_len_std",
    "sent_len_cv",
    "word_len_mean",
    "mattr",
    "hapax_ratio",
    "function_word_rate",
    "first_person_rate",
    "contraction_rate",
    "connective_rate",
    "comma_per_sentence",
    "punct_diversity",
    "question_exclaim_rate",
    "repeated_trigram_rate",
    "opener_diversity",
    "flesch",
    "para_len_cv",
    "list_line_rate",
]


class StylometricAgent(Agent):
    name = "stylometric"
    descriptions = {
        "sent_len_mean": "Average sentence length (words)",
        "sent_len_std": "Variation in sentence length (std, words)",
        "sent_len_cv": "Sentence-length burstiness (std / mean)",
        "word_len_mean": "Average word length (characters)",
        "mattr": "Vocabulary richness (moving-average type-token ratio)",
        "hapax_ratio": "Share of words used only once",
        "function_word_rate": "Share of function words",
        "first_person_rate": "First-person pronouns per word",
        "contraction_rate": "Contractions per word",
        "connective_rate": "Formal connectives (however, moreover, ...) per sentence",
        "comma_per_sentence": "Commas per sentence",
        "punct_diversity": "Variety of punctuation marks",
        "question_exclaim_rate": "Questions and exclamations per sentence",
        "repeated_trigram_rate": "Repeated word trigrams",
        "opener_diversity": "Variety of sentence openings",
        "flesch": "Flesch reading ease",
        "para_len_cv": "Variation in paragraph length",
        "list_line_rate": "Bullet or numbered list lines per paragraph",
    }

    @property
    def feature_names(self) -> list[str]:
        return FEATURES

    def skip_reason(self, prof):
        if prof["words"] < 30:
            return "fewer than 30 words; style statistics are meaningless this short"
        return None

    def base_reliability(self, prof):
        # Style needs a handful of sentences before the averages settle down.
        return min(1.0, prof["sentences"] / 8.0) * min(1.0, prof["words"] / 150.0) ** 0.5

    def extract(self, text: str) -> np.ndarray:
        return np.array([stylometric_features(text)[f] for f in FEATURES], dtype=float)


def mattr(tokens: list[str], window: int = 50) -> float:
    if not tokens:
        return 0.0
    if len(tokens) <= window:
        return len(set(tokens)) / len(tokens)
    counts = Counter(tokens[:window])
    total = len(counts) / window
    for i in range(window, len(tokens)):
        counts[tokens[i]] += 1
        old = tokens[i - window]
        counts[old] -= 1
        if counts[old] == 0:
            del counts[old]
        total += len(counts) / window
    return total / (len(tokens) - window + 1)


def stylometric_features(text: str) -> dict[str, float]:
    sents = split_sentences(text)
    toks = [w.lower() for w in words(text)]
    n_words = max(len(toks), 1)
    n_sents = max(len(sents), 1)

    lengths = np.array([len(words(s.text)) for s in sents] or [0], dtype=float)
    mean_len = float(lengths.mean())
    std_len = float(lengths.std())

    counts = Counter(toks)
    trigrams = Counter(zip(toks, toks[1:], toks[2:]))
    repeated = sum(c - 1 for c in trigrams.values() if c > 1)

    openers = [w[0].lower() for s in sents if (w := words(s.text))]
    punct = _PUNCT.findall(text)

    syllables = sum(count_syllables(w) for w in toks)
    flesch = 206.835 - 1.015 * (n_words / n_sents) - 84.6 * (syllables / n_words)

    paras = paragraphs(text)
    para_lens = np.array([len(words(p)) for p in paras] or [0], dtype=float)
    para_cv = float(para_lens.std() / para_lens.mean()) if para_lens.mean() > 0 else 0.0

    return {
        "sent_len_mean": mean_len,
        "sent_len_std": std_len,
        "sent_len_cv": std_len / mean_len if mean_len else 0.0,
        "word_len_mean": float(np.mean([len(w) for w in toks])) if toks else 0.0,
        "mattr": mattr(toks),
        "hapax_ratio": sum(1 for c in counts.values() if c == 1) / n_words,
        "function_word_rate": sum(counts[w] for w in FUNCTION_WORDS if w in counts) / n_words,
        "first_person_rate": sum(counts[w] for w in FIRST_PERSON if w in counts) / n_words,
        "contraction_rate": len(_CONTRACTION.findall(text)) / n_words,
        "connective_rate": sum(counts[w] for w in HEDGES if w in counts) / n_sents,
        "comma_per_sentence": text.count(",") / n_sents,
        "punct_diversity": len(set(punct)) / math.log2(len(punct) + 2),
        "question_exclaim_rate": (text.count("?") + text.count("!")) / n_sents,
        "repeated_trigram_rate": repeated / max(len(toks) - 2, 1),
        "opener_diversity": len(set(openers)) / max(len(openers), 1),
        "flesch": float(np.clip(flesch, -50, 130)),
        "para_len_cv": para_cv,
        "list_line_rate": len(_LIST_LINE.findall(text)) / max(len(paras), 1),
    }

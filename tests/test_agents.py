import importlib.util

import numpy as np
import pytest

from tests.conftest import FakeEmbedder, FakeLM, ai_text, human_text
from textsleuth.agents import NotFittedError, SemanticAgent, StatisticalAgent, StylometricAgent
from textsleuth.agents.statistical import summarise, token_stats_from_logits
from textsleuth.agents.stylometric import mattr, stylometric_features
from textsleuth.text import profile


def test_stylometric_features_are_finite(rng):
    for text in (ai_text(rng), human_text(rng)):
        feats = stylometric_features(text)
        assert all(np.isfinite(v) for v in feats.values())


def test_stylometric_picks_up_obvious_differences(rng):
    a = stylometric_features(ai_text(rng))
    h = stylometric_features(human_text(rng))
    assert a["sent_len_std"] < h["sent_len_std"]
    assert a["connective_rate"] > h["connective_rate"]
    assert h["first_person_rate"] > a["first_person_rate"]


def test_mattr_bounds():
    assert mattr([]) == 0.0
    assert mattr(["a"] * 100) == pytest.approx(1 / 50)
    assert mattr([str(i) for i in range(120)]) == 1.0


def test_token_stats_from_logits_by_hand():
    logits = np.array([[2.0, 0.0, 0.0], [0.0, 0.0, 5.0]])
    stats = token_stats_from_logits(logits, np.array([1, 2]))
    p0 = np.exp(logits[0]) / np.exp(logits[0]).sum()
    assert stats.logp[0] == pytest.approx(np.log(p0[1]))
    assert np.exp(stats.logrank).tolist() == pytest.approx([2.0, 1.0])
    assert stats.entropy[0] == pytest.approx(-(p0 * np.log(p0)).sum())
    assert (stats.var_logp >= 0).all()


def test_curvature_is_positive_for_greedy_text():
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(50, 30)) * 3
    greedy = logits.argmax(1)
    uniform = rng.integers(0, 30, size=50)
    c_greedy = summarise(token_stats_from_logits(logits, greedy))["fast_detect_curvature"]
    c_random = summarise(token_stats_from_logits(logits, uniform))["fast_detect_curvature"]
    assert c_greedy > 0 > c_random


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is None or importlib.util.find_spec("transformers") is None,
    reason="torch/transformers not installed",
)
def test_hf_backend_matches_numpy_reference():
    import torch
    from transformers import GPT2Config, GPT2LMHeadModel

    from textsleuth.agents.statistical import HFCausalLM

    class Tok:
        bos_token_id, eos_token_id = 0, 0

        def __call__(self, text, truncation=True, max_length=512):
            return {"input_ids": [3 + (ord(c) % 60) for c in text][:max_length]}

    torch.manual_seed(0)
    model = GPT2LMHeadModel(
        GPT2Config(vocab_size=64, n_positions=128, n_embd=32, n_layer=2, n_head=2)
    ).eval()
    lm = HFCausalLM("tiny", device="cpu")
    lm._model, lm._tokenizer = model, Tok()
    text = "hello there, general kenobi"
    got = lm.token_stats(text)

    ids = torch.tensor([[0, *Tok()(text)["input_ids"]]])
    logits = model(ids).logits[0, :-1].detach().double().numpy()
    want = token_stats_from_logits(logits, ids[0, 1:].numpy())
    for field in ("logp", "logrank", "entropy", "expected_logp", "var_logp"):
        np.testing.assert_allclose(getattr(got, field), getattr(want, field), rtol=1e-4, atol=1e-4)


def test_agents_skip_short_text():
    prof = profile("Too short to say anything.")
    for agent in (
        StylometricAgent(),
        StatisticalAgent(lm=FakeLM()),
        SemanticAgent(embedder=FakeEmbedder()),
    ):
        f = agent.analyse("Too short to say anything.", prof)
        assert not f.ran and f.skipped


def test_unfitted_agent_raises(rng):
    with pytest.raises(NotFittedError):
        StylometricAgent().analyse(ai_text(rng))


def test_semantic_feature_vector_shape(rng):
    agent = SemanticAgent(embedder=FakeEmbedder())
    x = agent.extract(ai_text(rng))
    assert x.shape == (FakeEmbedder.dim + 3,)
    assert len(agent.feature_names) == len(x)

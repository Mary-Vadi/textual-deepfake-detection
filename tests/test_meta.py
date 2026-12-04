import json
from pathlib import Path

from tests.conftest import ai_text, human_text
from textsleuth.meta import MetaAgent
from textsleuth.types import Report


def test_training_writes_models_and_results(trained):
    cfg, results = trained
    models = Path(cfg.models_dir)
    manifest = json.loads((models / "manifest.json").read_text())
    assert manifest["agents"] == ["stylometric", "statistical", "semantic"]
    for name in manifest["agents"] + ["combiner"]:
        assert (models / f"{name}.json").exists()
    assert (Path(cfg.results_dir) / "results.md").exists()
    assert results["splits"]["test"]["meta"]["auroc"] > 0.95


def test_clear_cases(detector, rng):
    assert detector.analyse(ai_text(rng, 9)).verdict == "ai"
    assert detector.analyse(human_text(rng, 9)).verdict == "human"


def test_report_shape(detector, rng):
    r = detector.analyse(ai_text(rng))
    assert isinstance(r, Report)
    assert 0 <= r.probability <= 1
    assert abs(sum(r.weights.values()) - 1) < 0.01
    assert r.trace[0].startswith("Profiled")
    assert r.trace[-1].startswith("Verdict")
    assert "not proof" in r.explanation
    json.dumps(r.to_dict())  # must be serialisable for the API


def test_too_short(detector):
    r = detector.analyse("Just a few words here.")
    assert r.verdict == "uncertain" and r.probability is None
    assert r.findings == []


def test_mixed_text_gets_scanned(detector, rng):
    text = human_text(rng, 8) + "\n\n" + ai_text(rng, 8)
    r = detector.analyse(text)
    assert r.segments, r.trace
    first, last = r.segments[0], r.segments[-1]
    assert first.probability < last.probability
    assert r.verdict == "mixed"


def test_scan_can_be_turned_off(detector, rng):
    text = human_text(rng, 8) + "\n\n" + ai_text(rng, 8)
    assert detector.analyse(text, scan_segments=False).segments == []


def test_narrator_failure_falls_back(detector, rng):
    class Broken:
        def narrate(self, report):
            raise ConnectionError("no server")

    d = MetaAgent(detector.agents, detector.combiner, narrator=Broken())
    r = d.analyse(ai_text(rng))
    assert "Verdict:" in r.explanation
    assert any("Narrator failed" in t for t in r.trace)


def test_narrator_is_used(detector, rng):
    class Echo:
        def narrate(self, report):
            return f"narrated {report.verdict}"

    d = MetaAgent(detector.agents, detector.combiner, narrator=Echo())
    assert d.analyse(ai_text(rng)).explanation == "narrated ai"

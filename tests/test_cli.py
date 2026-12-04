import json

from tests.conftest import ai_text
from textsleuth import cli
from textsleuth.meta import MetaAgent


def test_analyse_json(detector, rng, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(MetaAgent, "load", classmethod(lambda cls, *a, **k: detector))
    f = tmp_path / "t.txt"
    f.write_text(ai_text(rng))
    assert cli.main(["analyse", str(f), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["verdict"] == "ai"


def test_analyse_readable(detector, rng, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(MetaAgent, "load", classmethod(lambda cls, *a, **k: detector))
    f = tmp_path / "t.txt"
    f.write_text(ai_text(rng))
    cli.main(["analyse", str(f), "--trace"])
    out = capsys.readouterr().out
    assert "Verdict: likely AI-generated" in out
    assert "Trace:" in out and "stylometric" in out

"""Command line: train the detector, analyse texts, or start the web app."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import textwrap

from textsleuth.meta import VERDICT_TEXT


def _cmd_analyse(args) -> int:
    from textsleuth.meta import MetaAgent
    from textsleuth.narrator import OpenAICompatibleNarrator

    text = sys.stdin.read() if args.file == "-" else open(args.file, encoding="utf-8").read()
    detector = MetaAgent.load(
        args.models, narrator=OpenAICompatibleNarrator.from_env(), device=args.device
    )
    report = detector.analyse(text, scan_segments=not args.no_scan)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
        return 0

    p = "n/a" if report.probability is None else f"{report.probability:.2f}"
    print(f"\nVerdict: {VERDICT_TEXT[report.verdict]}   P(AI) = {p}\n")
    for f in report.findings:
        if not f.ran:
            print(f"  {f.agent:<12} skipped: {f.skipped}")
            continue
        w = report.weights.get(f.agent, 0)
        print(
            f"  {f.agent:<12} P(AI) {f.probability:.2f}  reliability {f.reliability:.2f}  "
            f"weight {w:.0%}"
        )
        for e in f.evidence:
            print(textwrap.fill(e, 88, initial_indent="      - ", subsequent_indent="        "))
    if report.segments:
        print("\nWindows:")
        for s in report.segments:
            print(f"  chars {s.start:>5}-{s.end:<5} P(AI) {s.probability:.2f}  {s.text[:60]!r}")
    print()
    print(textwrap.fill(report.explanation, 88))
    if args.trace:
        print("\nTrace:")
        for step in report.trace:
            print("  " + step)
    return 0


def _cmd_train(args) -> int:
    from textsleuth.training import TrainConfig, train

    cfg = TrainConfig.from_yaml(args.config) if args.config else TrainConfig()
    if args.device:
        cfg.device = args.device
    results = train(cfg)
    for split, e in results["splits"].items():
        m = e["meta"]
        print(
            f"{split:<14} AUROC {m['auroc']:.3f}  human FPR {m['human_fpr']:.1%}  "
            f"AI recall {m['ai_recall']:.1%}  abstain {m['abstain_rate']:.1%}"
        )
    print(f"\nModels written to {cfg.models_dir}/, results to {cfg.results_dir}/")
    return 0


def _cmd_serve(args) -> int:
    import os

    import uvicorn

    os.environ["TEXTSLEUTH_MODELS_DIR"] = args.models
    uvicorn.run("textsleuth.api:app", host=args.host, port=args.port)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="textsleuth", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("analyse", help="analyse a text file (use - for stdin)")
    a.add_argument("file")
    a.add_argument("--models", default="models")
    a.add_argument("--json", action="store_true", help="print the full report as JSON")
    a.add_argument("--trace", action="store_true", help="show the meta-agent's steps")
    a.add_argument("--no-scan", action="store_true", help="skip the sentence-window scan")
    a.add_argument("--device", default=None)
    a.set_defaults(func=_cmd_analyse)

    t = sub.add_parser("train", help="fit the agents and the meta-agent")
    t.add_argument("--config", default=None, help="YAML file, see configs/")
    t.add_argument("--device", default=None)
    t.set_defaults(func=_cmd_train)

    s = sub.add_parser("serve", help="start the web app and API")
    s.add_argument("--models", default="models")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(func=_cmd_serve)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

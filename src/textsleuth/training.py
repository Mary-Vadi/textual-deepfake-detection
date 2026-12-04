"""Training and evaluation.

Data flow (labels: 1 = AI, 0 = human):

    train  -> fit each agent's calibrated linear model
    val_a  -> fit the meta-agent's combiner (which agent to trust how much)
    val_b  -> choose the decision thresholds
    test   -> report numbers, including MAGE's unseen-domain GPT-4 sets

Agents are fitted on one split and the combiner on another, so the combiner learns
how the agents behave on texts they have not seen.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from textsleuth.agents import (
    Agent,
    HFCausalLM,
    SemanticAgent,
    SentenceTransformerEmbedder,
    StatisticalAgent,
    StylometricAgent,
)
from textsleuth.calibration import LinearModel
from textsleuth.combiner import Combiner
from textsleuth.text import profile as text_profile

log = logging.getLogger("textsleuth.train")

MAGE_REPO = "yaful/MAGE"
MAGE_FILES = {
    "train": "train.csv",
    "valid": "valid.csv",
    "test": "test.csv",
    "ood_gpt4": "test_ood_set_gpt.csv",
    "ood_gpt4_para": "test_ood_set_gpt_para.csv",
}


@dataclass
class TrainConfig:
    dataset: str = "mage"  # "mage" or a path to a .csv / .jsonl with text,label[,domain]
    revision: str | None = None
    n_train: int = 3000
    n_val: int = 1200
    n_test: int = 1500
    n_ood: int = 600
    min_words: int = 40
    agents: list[str] = field(default_factory=lambda: ["stylometric", "statistical", "semantic"])
    lm: str = "gpt2"
    embedder: str = "sentence-transformers/all-MiniLM-L6-v2"
    max_tokens: int = 512
    target_fpr: float = 0.05
    target_miss: float = 0.05
    seed: int = 13
    cache_dir: str = "data/cache"
    models_dir: str = "models"
    results_dir: str = "results"
    device: str | None = None

    @classmethod
    def from_yaml(cls, path: str | Path) -> TrainConfig:
        import yaml

        return cls(**(yaml.safe_load(Path(path).read_text()) or {}))


# --------------------------------------------------------------------------- data


def parse_mage_src(src: str) -> tuple[str, str]:
    """'wp_machine_continuation_flan_t5_base' -> ('wp', 'flan_t5_base')."""
    if src.endswith("_human"):
        return src[: -len("_human")], "human"
    if "_machine_" in src:
        domain, rest = src.split("_machine_", 1)
        for prompt in ("continuation_", "topical_", "specified_"):
            if rest.startswith(prompt):
                rest = rest[len(prompt) :]
        return domain, rest
    # OOD files use e.g. 'cnn_gpt4' / 'cnn_human_para'
    head = src.split("_")[0]
    return head, "human" if "_human" in src else "gpt4"


def load_mage(split: str, cache_dir: str, revision: str | None = None):
    import pandas as pd
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        MAGE_REPO, MAGE_FILES[split], repo_type="dataset", revision=revision, cache_dir=cache_dir
    )
    df = pd.read_csv(path)
    parsed = [parse_mage_src(s) for s in df["src"].astype(str)]
    return pd.DataFrame(
        {
            "text": df["text"].astype(str),
            "label": 1 - df["label"].astype(int),  # MAGE uses 1 = human
            "domain": [d for d, _ in parsed],
            "generator": [g for _, g in parsed],
        }
    )


def load_table(path: str):
    import pandas as pd

    p = Path(path)
    df = pd.read_json(p, lines=True) if p.suffix == ".jsonl" else pd.read_csv(p)
    if "domain" not in df:
        df["domain"] = "all"
    if "generator" not in df:
        df["generator"] = np.where(df["label"] == 1, "unknown", "human")
    return df[["text", "label", "domain", "generator"]]


def sample(df, n: int, seed: int, min_words: int):
    """Balanced by label and spread across domains as evenly as the data allows."""
    import pandas as pd

    df = df[df["text"].str.split().str.len() >= min_words]
    parts = []
    for label in (0, 1):
        sub = df[df["label"] == label]
        k = min(n // 2, len(sub))
        domains = sorted(sub["domain"].unique())
        per = max(1, k // max(len(domains), 1))
        picked = pd.concat(
            [g.sample(min(len(g), per), random_state=seed) for _, g in sub.groupby("domain")]
            or [sub.head(0)]
        )
        if len(picked) < k:
            rest = sub.drop(picked.index)
            picked = pd.concat(
                [picked, rest.sample(min(len(rest), k - len(picked)), random_state=seed)]
            )
        parts.append(picked.head(k))
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def load_splits(cfg: TrainConfig) -> dict:
    if cfg.dataset == "mage":
        raw = {s: load_mage(s, cfg.cache_dir, cfg.revision) for s in MAGE_FILES}
        sizes = {
            "train": cfg.n_train,
            "valid": cfg.n_val,
            "test": cfg.n_test,
            "ood_gpt4": cfg.n_ood,
            "ood_gpt4_para": cfg.n_ood,
        }
        return {s: sample(df, sizes[s], cfg.seed, cfg.min_words) for s, df in raw.items()}

    df = load_table(cfg.dataset)
    df = sample(df, len(df), cfg.seed, cfg.min_words)
    n = len(df)
    a, b = int(0.6 * n), int(0.8 * n)
    return {"train": df.iloc[:a], "valid": df.iloc[a:b], "test": df.iloc[b:]}


# ----------------------------------------------------------------------- features


def build_agents(cfg: TrainConfig, lm=None, embedder=None) -> list[Agent]:
    agents: list[Agent] = []
    for name in cfg.agents:
        if name == "stylometric":
            agents.append(StylometricAgent())
        elif name == "statistical":
            agents.append(StatisticalAgent(lm=lm or HFCausalLM(cfg.lm, cfg.device, cfg.max_tokens)))
        elif name == "semantic":
            agents.append(
                SemanticAgent(
                    embedder=embedder or SentenceTransformerEmbedder(cfg.embedder, cfg.device)
                )
            )
        else:
            raise ValueError(f"unknown agent {name}")
    return agents


def extract_features(agent: Agent, texts: list[str], cache: Path | None, tag: str) -> np.ndarray:
    key = hashlib.sha1(("\n\x00".join(texts) + agent.name + tag).encode()).hexdigest()[:16]
    path = cache / f"{agent.name}-{key}.npy" if cache else None
    if path and path.exists():
        return np.load(path)
    t0 = time.time()
    rows = []
    for i, t in enumerate(texts, 1):
        rows.append(agent.extract(t))
        if i % 250 == 0:
            log.info("%s: %d/%d texts (%.0fs)", agent.name, i, len(texts), time.time() - t0)
    X = np.vstack(rows)
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, X)
    return X


def agent_outputs(agent: Agent, X: np.ndarray, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """P(AI) and reliability per text, exactly as the agent reports them at inference."""
    P, R = np.full(len(texts), np.nan), np.zeros(len(texts))
    for i, (x, t) in enumerate(zip(X, texts)):
        prof = text_profile(t)
        if agent.skip_reason(prof):
            continue
        f = agent.finding_from_features(x, prof)
        P[i], R[i] = f.probability, f.reliability
    return P, R


# ------------------------------------------------------------------------ metrics


def metrics(y: np.ndarray, p: np.ndarray, t_ai: float, t_human: float) -> dict:
    from sklearn.metrics import roc_auc_score

    y, p = np.asarray(y), np.asarray(p)
    ok = ~np.isnan(p)
    y, p = y[ok], p[ok]
    flagged = p >= t_ai
    cleared = p <= t_human
    decided = flagged | cleared
    out = {
        "n": int(len(y)),
        "auroc": float(roc_auc_score(y, p)) if len(set(y)) == 2 else float("nan"),
        "balanced_acc_at_0.5": float(((p[y == 1] >= 0.5).mean() + (p[y == 0] < 0.5).mean()) / 2),
        "human_fpr": float(flagged[y == 0].mean()) if (y == 0).any() else float("nan"),
        "ai_recall": float(flagged[y == 1].mean()) if (y == 1).any() else float("nan"),
        "abstain_rate": float((~decided).mean()),
        "accuracy_when_decided": float(
            ((flagged & (y == 1)) | (cleared & (y == 0)))[decided].mean()
        )
        if decided.any()
        else float("nan"),
    }
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in out.items()}


# --------------------------------------------------------------------------- main


def train(cfg: TrainConfig, lm=None, embedder=None, splits: dict | None = None) -> dict:
    rng = np.random.default_rng(cfg.seed)
    splits = splits or load_splits(cfg)
    for name, df in splits.items():
        log.info("%s: %d texts (%d AI)", name, len(df), int(df["label"].sum()))

    val = splits["valid"]
    idx = rng.permutation(len(val))
    splits["val_a"] = val.iloc[idx[: len(val) // 2]].reset_index(drop=True)
    splits["val_b"] = val.iloc[idx[len(val) // 2 :]].reset_index(drop=True)
    eval_names = [s for s in splits if s not in ("train", "valid", "val_a", "val_b")]

    agents = build_agents(cfg, lm, embedder)
    cache = Path(cfg.cache_dir) / "features" if cfg.cache_dir else None
    tag = f"{cfg.lm}|{cfg.embedder}|{cfg.max_tokens}"

    outputs: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    for agent in agents:
        feats = {
            s: extract_features(agent, splits[s]["text"].tolist(), cache, tag)
            for s in ["train", "val_a", "val_b", *eval_names]
        }
        y_tr = splits["train"]["label"].to_numpy()
        agent.model = LinearModel.fit(
            feats["train"],
            y_tr,
            agent.feature_names,
            C=0.1 if agent.name == "semantic" else 1.0,
            seed=cfg.seed,
        )
        outputs[agent.name] = {
            s: agent_outputs(agent, X, splits[s]["text"].tolist()) for s, X in feats.items()
        }
        log.info("fitted %s agent", agent.name)

    names = [a.name for a in agents]

    def stack(split):
        P = np.column_stack([outputs[a][split][0] for a in names])
        R = np.column_stack([outputs[a][split][1] for a in names])
        return P, R

    combiner = Combiner.fit(names, *stack("val_a"), splits["val_a"]["label"].to_numpy())
    combiner.set_thresholds(
        combiner.predict(*stack("val_b")),
        splits["val_b"]["label"].to_numpy(),
        fpr=cfg.target_fpr,
        miss=cfg.target_miss,
    )
    combiner.meta |= {"trained_on": cfg.dataset, "n_train": len(splits["train"])}

    results: dict = {"config": cfg.__dict__, "combiner": combiner.to_dict(), "splits": {}}
    for s in eval_names:
        df = splits[s]
        y = df["label"].to_numpy()
        P, R = stack(s)
        p = combiner.predict(P, R)
        entry = {"meta": metrics(y, p, combiner.t_ai, combiner.t_human), "agents": {}}
        for j, a in enumerate(names):
            entry["agents"][a] = metrics(y, P[:, j], combiner.t_ai, combiner.t_human)["auroc"]
        if df["domain"].nunique() > 1:
            entry["by_domain"] = {
                d: metrics(y[m], p[m], combiner.t_ai, combiner.t_human)
                for d in sorted(df["domain"].unique())
                if (m := (df["domain"] == d).to_numpy()).sum() >= 20
            }
        results["splits"][s] = entry

    save(agents, combiner, cfg, results)
    return results


def save(agents: list[Agent], combiner: Combiner, cfg: TrainConfig, results: dict) -> None:
    models = Path(cfg.models_dir)
    models.mkdir(parents=True, exist_ok=True)
    for a in agents:
        a.model.save(models / f"{a.name}.json")
    combiner.save(models / "combiner.json")
    manifest = {
        "agents": [a.name for a in agents],
        "lm": cfg.lm,
        "embedder": cfg.embedder,
        "max_tokens": cfg.max_tokens,
        "window": 4,
    }
    (models / "manifest.json").write_text(json.dumps(manifest, indent=2))

    out = Path(cfg.results_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(results, indent=2, default=str))
    (out / "results.md").write_text(results_markdown(results))


def results_markdown(results: dict) -> str:
    c = results["combiner"]
    lines = [
        "# Results",
        "",
        f"Thresholds chosen on held-out validation data: AI above {c['t_ai']:.3f}, "
        f"human below {c['t_human']:.3f}. Agent weights: "
        + ", ".join(f"{a} {w:.2f}" for a, w in c["coef"].items())
        + ".",
        "",
        "| Split | n | AUROC | Human FPR | AI recall | Abstain | Acc. when decided |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for s, e in results["splits"].items():
        m = e["meta"]
        lines.append(
            f"| {s} | {m['n']} | {m['auroc']:.3f} | {m['human_fpr']:.1%} | {m['ai_recall']:.1%} "
            f"| {m['abstain_rate']:.1%} | {m['accuracy_when_decided']:.1%} |"
        )
    lines += [
        "",
        "AUROC of each agent on its own:",
        "",
        "| Split | " + " | ".join(next(iter(results["splits"].values()))["agents"]) + " |",
        "|---|" + "---:|" * len(next(iter(results["splits"].values()))["agents"]),
    ]
    for s, e in results["splits"].items():
        lines.append(f"| {s} | " + " | ".join(f"{v:.3f}" for v in e["agents"].values()) + " |")
    return "\n".join(lines) + "\n"

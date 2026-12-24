"""ArSAS Arabic sentiment classification: the default workload for the sweeps.

ArSAS (Elmadany et al., LREC 2018) is 19,897 Levantine Arabic tweets labelled
Negative / Neutral / Positive / Mixed. It is small enough that a whole
hyper-parameter sweep finishes in minutes on one CPU core, which is the point of
using it as the example workload.

The split is fixed once and shared by every run, so two configurations are always
compared on the same validation and test rows. The test split is not touched by
the sweep at all; only ``sweepkit finalize`` scores the winning configuration on
it.
"""

from __future__ import annotations

import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
SOURCE_URL = (
    "https://huggingface.co/datasets/arbml/ArSAS/resolve/main/"
    "data/train-00000-of-00001-34595f80773a1fab.parquet"
)
LABELS = ["Negative", "Neutral", "Positive", "Mixed"]


def load_frame(refresh: bool = False) -> pd.DataFrame:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / "arsas.parquet"
    if refresh or not path.exists():
        print(f"[data] downloading {SOURCE_URL}")
        with urllib.request.urlopen(SOURCE_URL, timeout=180) as resp, open(path, "wb") as fh:
            fh.write(resp.read())
    df = pd.read_parquet(path)
    df = df.rename(columns={"Tweet_text": "text", "label": "label_id"})
    df["label"] = df["label_id"].map({i: name for i, name in enumerate(LABELS)})
    df = df.dropna(subset=["text", "label"])
    df["text"] = df["text"].astype(str)
    return df[["text", "label"]].reset_index(drop=True)


def split_frame(df: pd.DataFrame, seed: int = 0) -> dict[str, pd.DataFrame]:
    """70/15/15 stratified split. Identical for every run of every sweep."""
    train_val, test = train_test_split(df, test_size=0.15, random_state=seed, stratify=df["label"])
    train, val = train_test_split(train_val, test_size=0.1765, random_state=seed, stratify=train_val["label"])
    return {"train": train, "val": val, "test": test}


def build_pipeline(config: dict, seed: int) -> Pipeline:
    kind = config.get("features__kind", "word")
    ngram_max = int(config.get("features__ngram_max", 2))
    min_df = int(config.get("features__min_df", 2))
    sublinear = bool(config.get("features__sublinear", True))

    def word():
        return TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, ngram_max),
            min_df=min_df,
            sublinear_tf=sublinear,
            lowercase=False,
            dtype=np.float32,
        )

    def char():
        return TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, max(3, ngram_max + 2)),
            min_df=min_df,
            sublinear_tf=sublinear,
            lowercase=False,
            dtype=np.float32,
        )

    if kind == "word":
        feats = word()
    elif kind == "char":
        feats = char()
    elif kind == "union":
        feats = FeatureUnion([("word", word()), ("char", char())])
    else:
        raise ValueError(f"unknown features__kind {kind!r}")

    weight = config.get("clf__class_weight") or None
    if weight in ("", "none", None):
        weight = None
    C = float(config.get("clf__C", 1.0))
    if config.get("clf__kind", "linearsvc") == "linearsvc":
        clf = LinearSVC(C=C, class_weight=weight, max_iter=4000, random_state=seed)
    else:
        clf = LogisticRegression(C=C, class_weight=weight, max_iter=1000, random_state=seed)
    return Pipeline([("features", feats), ("clf", clf)])


def run_config(config: dict, budget: float = 1.0, seed: int = 0, splits: dict | None = None) -> dict:
    """Train one configuration on ``budget`` of the training split and score it."""
    splits = splits or split_frame(load_frame())
    train = splits["train"]
    if budget < 1.0:
        train = train.groupby("label", group_keys=False).sample(
            frac=budget, random_state=seed
        )
    val = splits["val"]

    pipeline = build_pipeline(config, seed)
    t0 = time.time()
    pipeline.fit(train["text"].tolist(), train["label"].tolist())
    fit_seconds = time.time() - t0

    pred = pipeline.predict(val["text"].tolist())
    truth = val["label"].tolist()
    return {
        "macro_f1": round(float(f1_score(truth, pred, average="macro", labels=LABELS, zero_division=0)), 5),
        "accuracy": round(float(accuracy_score(truth, pred)), 5),
        "fit_seconds": round(fit_seconds, 3),
        "n_train": int(len(train)),
    }


def finalize(config: dict, seed: int = 0) -> dict:
    """Refit the winning configuration on train+val and score it on test."""
    splits = split_frame(load_frame())
    train = pd.concat([splits["train"], splits["val"]], ignore_index=True)
    pipeline = build_pipeline(config, seed)
    t0 = time.time()
    pipeline.fit(train["text"].tolist(), train["label"].tolist())
    fit_seconds = time.time() - t0
    pred = pipeline.predict(splits["test"]["text"].tolist())
    truth = splits["test"]["label"].tolist()
    return {
        "macro_f1": round(float(f1_score(truth, pred, average="macro", labels=LABELS, zero_division=0)), 5),
        "accuracy": round(float(accuracy_score(truth, pred)), 5),
        "fit_seconds": round(fit_seconds, 3),
        "n_train": int(len(train)),
        "n_test": int(len(truth)),
    }


WORKLOADS = {"arsas": {"run_config": run_config, "finalize": finalize, "metric": "macro_f1"}}


def get_workload(name: str) -> dict:
    if name not in WORKLOADS:
        raise SystemExit(f"unknown workload {name!r}; available: {', '.join(WORKLOADS)}")
    return WORKLOADS[name]

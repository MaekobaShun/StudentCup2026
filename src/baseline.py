"""Simple logistic-regression baseline for Student Cup 2026.

Loads train/test, drops free-text and ID columns, one-hot encodes
remaining categoricals, and writes a submission CSV with F1-oriented
class-weighted logistic regression.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "train.csv"
TEST_PATH = ROOT / "test.csv"
OUT_PATH = ROOT / "submissions" / "baseline_logistic.csv"


def _drop_cols(df: pd.DataFrame) -> list[str]:
    drop: list[str] = []
    for col in df.columns:
        if col in {"企業ID", "企業名"}:
            drop.append(col)
            continue
        if df[col].dtype == object and df[col].astype(str).str.len().mean() > 40:
            drop.append(col)
    return drop


def build_pipeline(num_cols: list[str], cat_cols: list[str]) -> Pipeline:
    preprocessor = ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                num_cols,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_cols,
            ),
        ]
    )
    return Pipeline(
        [
            ("pre", preprocessor),
            (
                "model",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    solver="lbfgs",
                ),
            ),
        ]
    )


def main() -> None:
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    target = next(c for c in train.columns if c not in test.columns)
    y = train[target]
    x = train.drop(columns=[target])

    drop = _drop_cols(x)
    x = x.drop(columns=drop)
    x_test = test.drop(columns=[c for c in drop if c in test.columns])[x.columns]

    num_cols = x.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in x.columns if c not in num_cols]
    clf = build_pipeline(num_cols, cat_cols)

    x_tr, x_va, y_tr, y_va = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )
    clf.fit(x_tr, y_tr)
    val_f1 = f1_score(y_va, clf.predict(x_va))
    print(f"validation F1: {val_f1:.4f}")

    clf.fit(x, y)
    pred = clf.predict(x_test).astype(int)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({0: test["企業ID"], 1: pred}).to_csv(OUT_PATH, header=False, index=False)
    print(f"wrote {OUT_PATH} ({len(pred)} rows)")


if __name__ == "__main__":
    main()

"""LightGBM baseline for Student Cup 2026.

Drops free-text / ID columns, treats remaining object columns as
categories, tunes the decision threshold on a holdout split for F1,
then refits on all training data and writes a submission CSV.
"""

from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "train.csv"
TEST_PATH = ROOT / "test.csv"
OUT_PATH = ROOT / "submissions" / "baseline_lightgbm.csv"

LGBM_PARAMS = {
    "objective": "binary",
    "metric": "binary_logloss",
    "boosting_type": "gbdt",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "is_unbalance": True,
    "verbosity": -1,
    "seed": 42,
    "n_jobs": -1,
}


def _drop_cols(df: pd.DataFrame) -> list[str]:
    drop: list[str] = []
    for col in df.columns:
        if col in {"企業ID", "企業名"}:
            drop.append(col)
            continue
        if df[col].dtype == object and df[col].astype(str).str.len().mean() > 40:
            drop.append(col)
    return drop


def _prepare_features(
    train_x: pd.DataFrame, test_x: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    drop = _drop_cols(train_x)
    x = train_x.drop(columns=drop).copy()
    x_test = test_x.drop(columns=[c for c in drop if c in test_x.columns])[x.columns].copy()

    cat_cols = x.select_dtypes(include=["object", "category"]).columns.tolist()
    for col in cat_cols:
        merged = pd.concat([x[col], x_test[col]], axis=0).astype("category")
        x[col] = merged.iloc[: len(x)].cat.set_categories(merged.cat.categories)
        x_test[col] = merged.iloc[len(x) :].cat.set_categories(merged.cat.categories)

    return x, x_test, cat_cols


def _best_threshold(y_true: np.ndarray, proba: np.ndarray) -> tuple[float, float]:
    thresholds = np.linspace(0.05, 0.95, 19)
    scores = [f1_score(y_true, (proba >= t).astype(int)) for t in thresholds]
    best_i = int(np.argmax(scores))
    return float(thresholds[best_i]), float(scores[best_i])


def main() -> None:
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    target = next(c for c in train.columns if c not in test.columns)
    y = train[target]
    x, x_test, cat_cols = _prepare_features(train.drop(columns=[target]), test)

    x_tr, x_va, y_tr, y_va = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )
    dtrain = lgb.Dataset(x_tr, label=y_tr, categorical_feature=cat_cols, free_raw_data=False)
    dvalid = lgb.Dataset(
        x_va, label=y_va, categorical_feature=cat_cols, reference=dtrain, free_raw_data=False
    )
    model = lgb.train(
        LGBM_PARAMS,
        dtrain,
        num_boost_round=500,
        valid_sets=[dvalid],
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)],
    )
    va_proba = model.predict(x_va, num_iteration=model.best_iteration)
    threshold, val_f1 = _best_threshold(y_va.to_numpy(), va_proba)
    print(f"best_iteration: {model.best_iteration}")
    print(f"threshold: {threshold:.2f}")
    print(f"validation F1: {val_f1:.4f}")

    dfull = lgb.Dataset(x, label=y, categorical_feature=cat_cols)
    final_model = lgb.train(
        LGBM_PARAMS,
        dfull,
        num_boost_round=model.best_iteration or 100,
    )
    test_pred = (final_model.predict(x_test) >= threshold).astype(int)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({0: test["企業ID"], 1: test_pred}).to_csv(OUT_PATH, header=False, index=False)
    print(f"wrote {OUT_PATH} ({len(test_pred)} rows)")


if __name__ == "__main__":
    main()

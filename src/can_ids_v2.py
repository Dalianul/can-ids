# can_ids_v2.py
# Extended CAN-IDS pipeline: Logistic Regression (baseline) +
# Random Forest + Histogram-based Gradient Boosting.

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, roc_curve, confusion_matrix,
                             classification_report, ConfusionMatrixDisplay)

COLUMNS = ["ID_t","ID_tm1","ID_tm2","ID_tm3","ID_tm4",
           "B0","B1","B2","B3","B4","B5","B6","B7","label"]


def load_dataset(csv_path):
    return pd.read_csv(csv_path, sep=";", header=None, names=COLUMNS, dtype=np.int32)


def evaluate(name, y_true, y_pred, y_proba, out_dir: Path):
    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec  = recall_score(y_true, y_pred, zero_division=0)
    f1   = f1_score(y_true, y_pred, zero_division=0)
    auc  = roc_auc_score(y_true, y_proba) if y_proba is not None else None

    print(f"\n===== {name} =====")
    print(f"  Acc {acc:.4f}  P {prec:.4f}  R {rec:.4f}  F1 {f1:.4f}  AUC {auc:.4f}")
    print(classification_report(y_true, y_pred,
          target_names=["benign","attack"], digits=4))

    cm = confusion_matrix(y_true, y_pred)
    slug = name.lower().replace(" ", "_")
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(cm, display_labels=["benign","attack"]).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(f"Confusion Matrix — {name}")
    fig.tight_layout()
    fig.savefig(out_dir / f"cm_{slug}.png", dpi=140)
    plt.close(fig)

    if y_proba is not None:
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(fpr, tpr, label=f"AUC = {auc:.4f}")
        ax.plot([0, 1], [0, 1], "--", color="grey")
        ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
        ax.set_title(f"ROC — {name}"); ax.legend(loc="lower right")
        fig.tight_layout()
        fig.savefig(out_dir / f"roc_{slug}.png", dpi=140)
        plt.close(fig)

    return dict(model=name, accuracy=acc, precision=prec, recall=rec, f1=f1, auc=auc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out-dir", default="results_v2")
    ap.add_argument("--subsample", type=int, default=400000)
    ap.add_argument("--rf-trees", type=int, default=40)
    args = ap.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    df = load_dataset(args.csv)
    print(f"Loaded {df.shape} — attack rate: {df.label.mean():.2%}")

    if args.subsample and args.subsample < len(df):
        df, _ = train_test_split(df, train_size=args.subsample,
                                 random_state=42, stratify=df["label"])
        print(f"Subsampled to {len(df):,}")

    X = df.drop(columns=["label"]).values
    y = df["label"].values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    results = []
    times   = {}

    # Model 1: Logistic Regression
    print("\n[1/3] Logistic Regression...")
    t0 = time.time()
    lr = Pipeline([("scaler", StandardScaler()),
                   ("clf", LogisticRegression(max_iter=1000))])
    lr.fit(X_train, y_train)
    times["Logistic Regression"] = time.time() - t0
    results.append(evaluate("Logistic Regression", y_test,
                             lr.predict(X_test), lr.predict_proba(X_test)[:, 1], out_dir))

    # Model 2: Random Forest
    print(f"\n[2/3] Random Forest ({args.rf_trees} trees)...")
    t0 = time.time()
    rf = RandomForestClassifier(n_estimators=args.rf_trees, max_depth=25,
                                min_samples_leaf=2, n_jobs=-1, random_state=42,
                                class_weight="balanced_subsample")
    rf.fit(X_train, y_train)
    times["Random Forest"] = time.time() - t0
    results.append(evaluate("Random Forest", y_test,
                             rf.predict(X_test), rf.predict_proba(X_test)[:, 1], out_dir))

    # Model 3: Histogram Gradient Boosting
    # Why: a fast, modern boosting method built into sklearn. Often beats RF on
    # tabular data while staying lightweight enough for embedded deployment.
    # Since sklearn 1.3 it supports class_weight natively.
    print("\n[3/3] HistGradientBoosting...")
    t0 = time.time()
    hgb = HistGradientBoostingClassifier(
        max_iter=200, max_depth=10, learning_rate=0.1,
        class_weight="balanced", random_state=42,
    )
    hgb.fit(X_train, y_train)
    times["HistGradientBoosting"] = time.time() - t0
    results.append(evaluate("HistGradientBoosting", y_test,
                             hgb.predict(X_test), hgb.predict_proba(X_test)[:, 1], out_dir))

    # --- Comparison table ---
    df_res = pd.DataFrame(results)
    df_res["train_time_s"] = df_res["model"].map(times)
    df_res.to_csv(out_dir / "summary_v2.csv", index=False)

    print("\n" + "=" * 90)
    print("FINAL COMPARISON (3 models)")
    print("=" * 90)
    print(df_res[["model","accuracy","precision","recall","f1","auc","train_time_s"]]
          .round(4).to_string(index=False))
    print(f"\nSaved under: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
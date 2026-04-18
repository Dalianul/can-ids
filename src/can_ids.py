# can_ids.py
# CAN bus intrusion detection — CloudIDS dataset
# Trains LogisticRegression (baseline) and RandomForestClassifier (main model).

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
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve,
    ConfusionMatrixDisplay,
)

# Column layout of CloudIDS "*IDs_Datafield_Classification.csv" files:
#   ID_t : current CAN ID
#   ID_tm1..ID_tm4 : previous 4 CAN IDs (0 if not yet seen)
#   B0..B7 : 8 bytes of the CAN data field (0..255)
#   label : 0 = benign, 1 = attack
COLUMNS = ["ID_t", "ID_tm1", "ID_tm2", "ID_tm3", "ID_tm4",
           "B0", "B1", "B2", "B3", "B4", "B5", "B6", "B7", "label"]


def load_dataset(csv_path: str) -> pd.DataFrame:
    """Read a CloudIDS classification CSV (semicolon-separated, no header)."""
    return pd.read_csv(csv_path, sep=";", header=None, names=COLUMNS,
                       dtype=np.int32, engine="c")


def evaluate(name, y_true, y_pred, y_proba=None, out_dir=None):
    """Print accuracy / precision / recall / F1 / ROC-AUC and save plots."""
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    auc = roc_auc_score(y_true, y_proba) if y_proba is not None else None

    print(f"\n===== {name} =====")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-score : {f1:.4f}")
    if auc is not None:
        print(f"ROC-AUC  : {auc:.4f}")

    print("\nClassification report:")
    print(classification_report(y_true, y_pred,
          target_names=["benign (0)", "attack (1)"], digits=4))

    cm = confusion_matrix(y_true, y_pred)
    print("Confusion matrix [rows=true, cols=pred]:")
    print(cm)

    if out_dir is not None:
        out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(5, 4))
        ConfusionMatrixDisplay(cm, display_labels=["benign", "attack"]).plot(
            ax=ax, cmap="Blues", colorbar=False, values_format="d")
        ax.set_title(f"Confusion Matrix — {name}")
        fig.tight_layout()
        fig.savefig(out_dir / f"cm_{name.lower().replace(' ', '_')}.png", dpi=140)
        plt.close(fig)

        if y_proba is not None and auc is not None:
            fpr, tpr, _ = roc_curve(y_true, y_proba)
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.plot(fpr, tpr, label=f"AUC = {auc:.4f}")
            ax.plot([0, 1], [0, 1], "--", color="grey")
            ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
            ax.set_title(f"ROC — {name}"); ax.legend(loc="lower right")
            fig.tight_layout()
            fig.savefig(out_dir / f"roc_{name.lower().replace(' ', '_')}.png", dpi=140)
            plt.close(fig)

    return dict(accuracy=acc, precision=prec, recall=rec, f1=f1, auc=auc, cm=cm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Path to *IDs_Datafield_Classification.csv")
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--random-state", type=int, default=42)
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--rf-trees", type=int, default=40)
    ap.add_argument("--subsample", type=int, default=0,
                    help="If >0, stratified-subsample this many rows before splitting")
    args = ap.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    # ---------- 1) Load ----------
    print(f"[1/5] Loading: {args.csv}")
    t0 = time.time()
    df = load_dataset(args.csv)
    print(f"    shape = {df.shape} — {time.time()-t0:.1f}s")
    print("    class balance:")
    print(df["label"].value_counts().rename({0: "benign", 1: "attack"}).to_string())

    if args.subsample and args.subsample < len(df):
        df, _ = train_test_split(df, train_size=args.subsample,
                                 random_state=args.random_state, stratify=df["label"])
        df = df.reset_index(drop=True)
        print(f"    subsampled to {len(df)} rows (stratified)")

    # ---------- 2) Split ----------
    X = df.drop(columns=["label"]).values
    y = df["label"].values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state, stratify=y)
    print(f"\n[2/5] Split:  train={X_train.shape}  test={X_test.shape}")

    # ---------- 3) Logistic Regression (baseline) ----------
    # Features live on very different scales (IDs up to ~1600, bytes up to 255),
    # so we put a StandardScaler in front of LR.
    print("\n[3/5] Training Logistic Regression (baseline)...")
    t0 = time.time()
    lr = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, solver="lbfgs")),
    ])
    lr.fit(X_train, y_train)
    print(f"    trained in {time.time()-t0:.1f}s")
    y_pred_lr = lr.predict(X_test)
    y_proba_lr = lr.predict_proba(X_test)[:, 1]
    res_lr = evaluate("Logistic Regression", y_test, y_pred_lr, y_proba_lr, out_dir)

    # ---------- 4) Random Forest (main model) ----------
    # Handles non-linear patterns in the (current ID, previous IDs, data bytes)
    # feature space far better than LR. class_weight rebalances the attack class.
    print(f"\n[4/5] Training Random Forest ({args.rf_trees} trees)...")
    t0 = time.time()
    rf = RandomForestClassifier(
        n_estimators=args.rf_trees,
        max_depth=25,
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=args.random_state,
        class_weight="balanced_subsample",
    )
    rf.fit(X_train, y_train)
    print(f"    trained in {time.time()-t0:.1f}s")
    y_pred_rf = rf.predict(X_test)
    y_proba_rf = rf.predict_proba(X_test)[:, 1]
    res_rf = evaluate("Random Forest", y_test, y_pred_rf, y_proba_rf, out_dir)

    # ---------- 5) Feature importance ----------
    print("\n[5/5] Feature importance (Random Forest):")
    fi = pd.Series(rf.feature_importances_,
                   index=COLUMNS[:-1]).sort_values(ascending=False)
    print(fi.to_string())
    fig, ax = plt.subplots(figsize=(6, 4))
    fi.plot.bar(ax=ax, color="#2c7fb8")
    ax.set_title("Feature importance — Random Forest"); ax.set_ylabel("Importance")
    fig.tight_layout(); fig.savefig(out_dir / "feature_importance_rf.png", dpi=140)
    plt.close(fig)

    # ---------- Summary CSV ----------
    summary = pd.DataFrame([
        {"model": "Logistic Regression",
         **{k: res_lr[k] for k in ["accuracy","precision","recall","f1","auc"]}},
        {"model": "Random Forest",
         **{k: res_rf[k] for k in ["accuracy","precision","recall","f1","auc"]}},
    ])
    summary.to_csv(out_dir / "summary.csv", index=False)
    print("\n===== SUMMARY =====")
    print(summary.to_string(index=False))
    print(f"\nArtifacts saved under: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
# cross_vehicle.py
# Cross-vehicle generalisation test: train on two vehicles, test on the third.
# If an IDS is to be useful in production, it must generalise to cars it has
# never seen during training.

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             classification_report, ConfusionMatrixDisplay)

COLUMNS = ["ID_t","ID_tm1","ID_tm2","ID_tm3","ID_tm4",
           "B0","B1","B2","B3","B4","B5","B6","B7","label"]


def load_vehicle_combined(base_dir: Path, vehicle: str) -> pd.DataFrame:
    """Load the 'Combined' dataset (replay + fuzzing) for a given vehicle."""
    path = (base_dir / "Combined" / f"Vehicle {vehicle}" /
            f"Vehicle {vehicle} - Replay 0x181, 0x161, 0x1a5, Fuzzing 0x244, 0x284, 0x354 - IDs_Datafield_Classification.csv")
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path, sep=";", header=None, names=COLUMNS, dtype=np.int32)


def evaluate(name, y_true, y_pred, y_proba):
    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec  = recall_score(y_true, y_pred, zero_division=0)
    f1   = f1_score(y_true, y_pred, zero_division=0)
    auc  = roc_auc_score(y_true, y_proba)
    print(f"\n--- {name} ---")
    print(f"  Accuracy {acc:.4f}  Precision {prec:.4f}  Recall {rec:.4f}  "
          f"F1 {f1:.4f}  AUC {auc:.4f}")
    return dict(model=name, accuracy=acc, precision=prec, recall=rec, f1=f1, auc=auc)


def experiment(base_dir: Path, train_vehicles, test_vehicle, out_dir: Path):
    """Train on train_vehicles (list), test on test_vehicle (str)."""
    print(f"\n{'='*80}")
    print(f"EXPERIMENT: train={'+'.join(train_vehicles)}  →  test={test_vehicle}")
    print(f"{'='*80}")

    # Load & concatenate training data
    train_frames = [load_vehicle_combined(base_dir, v) for v in train_vehicles]
    train = pd.concat(train_frames, ignore_index=True)
    test  = load_vehicle_combined(base_dir, test_vehicle)

    print(f"Train: {len(train):>9,} frames  ({train.label.mean():.1%} attacks)")
    print(f"Test : {len(test):>9,} frames  ({test .label.mean():.1%} attacks)")

    # Optional subsample for speed (keeps stratification)
    if len(train) > 400_000:
        from sklearn.model_selection import train_test_split
        train, _ = train_test_split(train, train_size=400_000, random_state=42,
                                    stratify=train["label"])
        print(f"       (subsampled train to {len(train):,} stratified)")

    X_train, y_train = train.drop(columns=["label"]).values, train["label"].values
    X_test,  y_test  = test .drop(columns=["label"]).values, test ["label"].values

    rows = []

    # Logistic Regression baseline
    print("\nTraining Logistic Regression...")
    t0 = time.time()
    lr = Pipeline([("scaler", StandardScaler()),
                   ("clf", LogisticRegression(max_iter=1000))])
    lr.fit(X_train, y_train)
    print(f"  done in {time.time()-t0:.1f}s")
    rows.append(evaluate("Logistic Regression", y_test,
                          lr.predict(X_test), lr.predict_proba(X_test)[:, 1]))

    # Random Forest
    print("Training Random Forest...")
    t0 = time.time()
    rf = RandomForestClassifier(n_estimators=40, max_depth=25, min_samples_leaf=2,
                                n_jobs=-1, random_state=42,
                                class_weight="balanced_subsample")
    rf.fit(X_train, y_train)
    print(f"  done in {time.time()-t0:.1f}s")
    rf_pred  = rf.predict(X_test)
    rf_proba = rf.predict_proba(X_test)[:, 1]
    rows.append(evaluate("Random Forest", y_test, rf_pred, rf_proba))

    # Save RF confusion matrix
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(confusion_matrix(y_test, rf_pred),
                           display_labels=["benign", "attack"]).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(f"RF — train {'+'.join(train_vehicles)} → test {test_vehicle}")
    fig.tight_layout()
    fig.savefig(out_dir / f"cm_cross_{'_'.join(train_vehicles)}_to_{test_vehicle}.png", dpi=140)
    plt.close(fig)

    return pd.DataFrame(rows).assign(train=" + ".join(train_vehicles),
                                     test=test_vehicle)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", required=True,
                    help="Path to the 'Datasets with attacks' folder")
    ap.add_argument("--out-dir", default="results_cross_vehicle")
    args = ap.parse_args()

    base_dir = Path(args.base_dir)
    out_dir  = Path(args.out_dir)

    all_rows = []
    # The three leave-one-vehicle-out combinations:
    for test_v in ["A", "B", "C"]:
        train_v = [v for v in ["A", "B", "C"] if v != test_v]
        res = experiment(base_dir, train_v, test_v, out_dir)
        all_rows.append(res)

    # Final summary
    summary = pd.concat(all_rows, ignore_index=True)
    summary.to_csv(out_dir / "cross_vehicle_summary.csv", index=False)

    print("\n\n" + "=" * 80)
    print("FINAL CROSS-VEHICLE SUMMARY")
    print("=" * 80)
    print(summary[["train", "test", "model", "accuracy", "precision",
                   "recall", "f1", "auc"]].to_string(index=False))

    # Compare with same-vehicle baseline
    rf_cross = summary[summary.model == "Random Forest"]
    print(f"\nMean RF across cross-vehicle splits:")
    print(f"  Accuracy: {rf_cross.accuracy.mean():.4f}  F1: {rf_cross.f1.mean():.4f}  "
          f"AUC: {rf_cross.auc.mean():.4f}")
    print(f"\nAll artifacts saved under: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
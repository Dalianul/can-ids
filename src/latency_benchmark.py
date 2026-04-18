# latency_benchmark.py
# Measures per-frame inference latency for the trained IDS models.
# A 1 kHz CAN bus needs sub-millisecond inference to be deployable.

import argparse
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

COLUMNS = ["ID_t","ID_tm1","ID_tm2","ID_tm3","ID_tm4",
           "B0","B1","B2","B3","B4","B5","B6","B7","label"]


def bench(model, X, n_warmup=1000, n_iter=5):
    """Run the predictions multiple times and return mean/std latency in microseconds/frame."""
    # Warm-up (first predict triggers JIT/cache behaviour in sklearn, skew the number otherwise)
    _ = model.predict(X[:n_warmup])

    # Batched prediction (realistic for an IDS processing the whole bus)
    batch_times = []
    for _ in range(n_iter):
        t0 = time.perf_counter()
        _ = model.predict(X)
        batch_times.append((time.perf_counter() - t0) / len(X) * 1e6)  # us/frame

    # Single-frame prediction (worst-case online IDS scenario)
    single_times = []
    for i in range(n_iter):
        t0 = time.perf_counter()
        for j in range(1000):
            _ = model.predict(X[j:j+1])
        single_times.append((time.perf_counter() - t0) / 1000 * 1e6)  # us/frame

    return {
        "batch_mean_us": np.mean(batch_times),
        "batch_std_us": np.std(batch_times),
        "single_mean_us": np.mean(single_times),
        "single_std_us": np.std(single_times),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--subsample", type=int, default=400000)
    ap.add_argument("--rf-trees", type=int, default=40)
    args = ap.parse_args()

    # Load + split (same protocol as can_ids.py for consistency)
    df = pd.read_csv(args.csv, sep=";", header=None, names=COLUMNS, dtype=np.int32)
    if args.subsample and args.subsample < len(df):
        df, _ = train_test_split(df, train_size=args.subsample,
                                 random_state=42, stratify=df["label"])
    X = df.drop(columns=["label"]).values
    y = df["label"].values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    print(f"Training models on {len(X_train):,} frames...")

    lr = Pipeline([("scaler", StandardScaler()),
                   ("clf", LogisticRegression(max_iter=1000))])
    lr.fit(X_train, y_train)

    rf = RandomForestClassifier(n_estimators=args.rf_trees, max_depth=25,
                                min_samples_leaf=2, n_jobs=-1, random_state=42,
                                class_weight="balanced_subsample")
    rf.fit(X_train, y_train)

    # Benchmark on the test set
    print(f"\nBenchmarking on {len(X_test):,} test frames (5 iterations each)...\n")
    results = []
    for name, model in [("Logistic Regression", lr), ("Random Forest", rf)]:
        r = bench(model, X_test)
        r["model"] = name
        r["throughput_batch_fps"] = 1e6 / r["batch_mean_us"]
        r["throughput_single_fps"] = 1e6 / r["single_mean_us"]
        results.append(r)

    # Pretty print
    df_res = pd.DataFrame(results)[["model", "batch_mean_us", "batch_std_us",
                                     "single_mean_us", "single_std_us",
                                     "throughput_batch_fps", "throughput_single_fps"]]
    print("=" * 95)
    print("LATENCY RESULTS  (μs = microseconds per CAN frame)")
    print("=" * 95)
    print(df_res.round(2).to_string(index=False))
    print()

    # CAN bus context
    CAN_RATE_HZ = 1000  # typical CAN-C high-speed bus: ~1 frame/ms
    print(f"Reference: a 1 kHz (1,000 frame/s) CAN bus needs <1000 μs/frame to keep up.")
    for r in results:
        ratio_batch  = 1000 / r["batch_mean_us"]
        ratio_single = 1000 / r["single_mean_us"]
        print(f"  {r['model']:<22s}  batch: {ratio_batch:>7.1f}x real-time   "
              f"single-frame: {ratio_single:>6.1f}x real-time")

    df_res.to_csv("latency_results.csv", index=False)
    print("\nSaved: latency_results.csv")


if __name__ == "__main__":
    main()
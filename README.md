# CAN-IDS — Machine Learning-Based Intrusion Detection on the Automotive CAN Bus

> Master's project · TASI course · Polytechnic University of Timisoara, 2026
> Authors: Ruben Dalian Ardelean · Haralambie Ardelean

A comparative study of three supervised classifiers — **Logistic Regression**, **Random Forest**, and **Histogram-based Gradient Boosting** — for detecting intrusions on the Controller Area Network (CAN) bus, evaluated on the [CloudIDS](https://github.com/andrtu2/CloudIDS) dataset.

This project extends the minimum-viable setup by adding (i) an aggregated evaluation over all 22 labelled subsets of CloudIDS, (ii) a leave-one-vehicle-out cross-vehicle generalisation analysis, and (iii) per-frame inference latency measurements for deployment realism.

---

## Key results

| | In-distribution (Vehicle A Combined) | Aggregated mean (22 subsets) | Cross-vehicle (mean) |
|---|---|---|---|
| **Logistic Regression** — F1 | 0.263 | 0.142 | 0.285 |
| **Random Forest** — F1 | **0.825** | **0.842** | 0.737 |
| **Random Forest** — ROC-AUC | **0.976** | **0.978** | **0.963** |

Headline findings:

- **Logistic Regression is inadequate** as a CAN-IDS — misses ~85% of attacks despite a superficially acceptable 87% accuracy.
- **Random Forest and HGB perform equivalently** (F1 within 1 percentage point of each other), ruling out ensemble-family dependence.
- **Replay attacks are near-perfectly detected** (F1 = 0.98), **fuzzing is the harder residual problem** (F1 = 0.81).
- **Cross-vehicle F1 drops ~10 pp** on an unseen vehicle, but ROC-AUC stays above 0.96 — the issue is threshold calibration, not separability.
- **Batched inference runs at 0.44 μs/frame** on consumer CPU — well within the 1 ms/frame envelope of a 1 kHz CAN bus.

Full write-up and methodology: [`docs/CAN-IDS_paper_IEEE.docx`](docs/CAN-IDS_paper_IEEE.docx)

---

## Repository layout

```
src/                 Training and evaluation scripts
  can_ids.py          Main pipeline — LR + RF on one CSV
  can_ids_v2.py       Extended — adds HistGradientBoosting
  cross_vehicle.py    Leave-one-vehicle-out experiment (A+B → C, etc.)
  latency_benchmark.py Per-frame inference timing

results/             Metrics, confusion matrices, ROC curves (pre-computed)
  aggregated_results.csv      22-subset aggregate
  latency_results.csv         inference timing
  single_dataset/             Vehicle A Combined figures
  cross_vehicle/              cross-vehicle confusion matrices
  three_models/               LR / RF / HGB comparison figures

docs/                Paper (IEEE format) and presentation deck
```

---

## Getting started

### 1. Clone and set up the environment

```powershell
git clone https://github.com/Dalianul/can-ids.git
cd can-ids

# Create Python 3.12 virtual environment (3.14 has wheel-availability issues)
python -m venv venv
venv\Scripts\activate   # Windows
# source venv/bin/activate  # Linux/macOS

python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Download the CloudIDS dataset

The dataset is **not redistributed in this repo**. Get it from the official source:

https://github.com/andrtu2/CloudIDS

Clone it next to this repo, or copy the `Datasets with attacks/` folder into a `datasets/` directory inside this project.

### 3. Reproduce the headline result

```powershell
# Random Forest + Logistic Regression on Vehicle A Combined
python src/can_ids.py `
  --csv "..\datasets\Datasets with attacks\Combined\Vehicle A\Vehicle A - Replay 0x181, 0x161, 0x1a5, Fuzzing 0x244, 0x284, 0x354 - IDs_Datafield_Classification.csv" `
  --out-dir results/single_dataset
```

Expected output:

```
Logistic Regression  Acc 0.873  F1 0.263  AUC 0.764
Random Forest        Acc 0.947  F1 0.825  AUC 0.976
```

### 4. Reproduce the cross-vehicle experiment

```powershell
python src/cross_vehicle.py --base-dir "..\datasets\Datasets with attacks"
```

Trains on two vehicles' Combined subsets and tests on the third, for all three leave-one-out folds.

### 5. Reproduce the latency measurements

```powershell
python src/latency_benchmark.py --csv "<path to any classification CSV>"
```

---

## Dataset attribution

All experiments use the **CloudIDS** dataset by Tudor et al., distributed at https://github.com/andrtu2/CloudIDS. We use the pre-processed `*IDs_Datafield_Classification.csv` files, which annotate each CAN frame with 14 integer fields: the current CAN identifier, four preceding identifiers, eight payload bytes, and a binary label (0 = benign, 1 = attack).

If you use this code, please also cite the CloudIDS authors.

---

## Limitations

This is an undergraduate course project; we note two limitations explicitly:

- **Single random seed.** All results use `random_state=42`. A more rigorous evaluation would use k-fold cross-validation or multiple seeds to report variance.
- **No adversarial robustness.** We did not evaluate whether the classifier can be evaded by carefully crafted frames from an attacker aware of the IDS.

Three directions for future work are discussed in the paper: per-vehicle threshold calibration, domain-adaptation techniques, and deep sequence models (LSTM, Transformer) that exploit longer histories than the four preceding identifiers used here.

---

## License

MIT — see [LICENSE](LICENSE).

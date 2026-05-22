"""
anomaly_detection.py  —  AIM-04 Sensor Drift Anomaly Detection
Compares three unsupervised ML detectors against the IQR statistical baseline.
This is the correct ML approach for sensor drift on telemetry CSV data
where no external ground-truth labels exist.

Run: python anomaly_detection.py
"""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)

# ── CONFIG ────────────────────────────────────────────────────────────────────
GLOBAL_MEAN  = 88.744
FEATURES     = ["Reactor_Temp_C", "Jacket_Flow_Rate_L_min",
                "Pressure_atm", "Reactant_A_Conc_mol_L",
                "Product_B_Conc_mol_L", "Temp_Drift"]
RANDOM_STATE = 42

print("=" * 65)
print("  AIM-04: UNSUPERVISED ANOMALY DETECTION COMPARISON")
print("=" * 65)

# ── STEP 1: Load and prepare data ─────────────────────────────────────────────
df = pd.read_csv("data/dataset_cleaned.csv")
print(f"[DETECT] Loaded {len(df)} rows from dataset_cleaned.csv")

if "Temp_Drift" not in df.columns:
    df["Temp_Drift"] = df["Reactor_Temp_C"] - GLOBAL_MEAN

# ── STEP 2: Build IQR-based reference labels ──────────────────────────────────
# The IQR method from the statistical pipeline serves as the reference baseline.
# These are NOT external ground-truth labels — they are the statistical pipeline's
# own anomaly flags, used to evaluate whether ML models can replicate and extend it.
d    = df["Temp_Drift"].values
q1, q3 = np.percentile(d, [25, 75])
iqr  = q3 - q1
lb   = q1 - 1.5 * iqr
ub   = q3 + 1.5 * iqr
df["IQR_Label"] = ((df["Temp_Drift"] < lb) | (df["Temp_Drift"] > ub)).astype(int)

n_anom  = df["IQR_Label"].sum()
contam  = df["IQR_Label"].mean()

print(f"\n[DETECT] IQR Reference Baseline:")
print(f"  Bounds              : ({lb:.4f}, {ub:.4f}) °C")
print(f"  Flagged anomalies   : {n_anom} / {len(df)} readings ({contam*100:.1f}%)")
print(f"  Contamination rate  : {contam:.4f}\n")

# ── STEP 3: Scale features ────────────────────────────────────────────────────
X      = df[FEATURES].values
y_true = df["IQR_Label"].values
scaler = StandardScaler()
X_sc   = scaler.fit_transform(X)

# ── STEP 4: Train detectors ───────────────────────────────────────────────────
# Train One-Class SVM on normal readings only (correct protocol for OCSVM)
X_normal = X_sc[y_true == 0]

detectors = {
    "Isolation Forest (IF)": IsolationForest(
        contamination=contam, random_state=RANDOM_STATE),
    "Local Outlier Factor (LOF)": LocalOutlierFactor(
        n_neighbors=20, contamination=contam),
    "One-Class SVM (OCSVM)": OneClassSVM(
        kernel="rbf", nu=contam),
}

results = []

print("=" * 65)
print("  DETECTOR RESULTS")
print("=" * 65)

for name, det in detectors.items():
    if name == "One-Class SVM (OCSVM)":
        det.fit(X_normal)
        raw_pred = det.predict(X_sc)
    elif name == "Local Outlier Factor (LOF)":
        raw_pred = det.fit_predict(X_sc)
    else:
        raw_pred = det.fit_predict(X_sc)

    # sklearn convention: -1 = anomaly → remap to 1
    y_pred = (raw_pred == -1).astype(int)

    acc  = (y_pred == y_true).mean() * 100
    f1   = f1_score(y_true, y_pred, zero_division=0) * 100
    cm   = confusion_matrix(y_true, y_pred)
    rep  = classification_report(y_true, y_pred,
                                 target_names=["Normal", "Drift Anomaly"],
                                 output_dict=True, zero_division=0)

    prec = rep["Drift Anomaly"]["precision"] * 100
    rec  = rep["Drift Anomaly"]["recall"]    * 100
    tn, fp, fn, tp = cm.ravel()

    results.append({
        "Detector":     name,
        "Accuracy (%)": round(acc, 2),
        "Precision (%)": round(prec, 2),
        "Recall (%)":   round(rec, 2),
        "F1-Score (%)": round(f1, 2),
        "TP": tp, "FP": fp, "TN": tn, "FN": fn
    })

    print(f"\n  [{name}]")
    print(f"    Accuracy    : {acc:.2f}%")
    print(f"    Precision   : {prec:.2f}%  (of flagged anomalies, how many are real)")
    print(f"    Recall      : {rec:.2f}%  (of real anomalies, how many were found)")
    print(f"    F1-Score    : {f1:.2f}%")
    print(f"    Confusion Matrix:")
    print(f"      True Normal flagged Normal   (TN) : {tn}")
    print(f"      True Normal flagged Anomaly  (FP) : {fp}")
    print(f"      True Anomaly flagged Normal  (FN) : {fn}")
    print(f"      True Anomaly flagged Anomaly (TP) : {tp}")

# ── STEP 5: Summary ───────────────────────────────────────────────────────────
res_df = pd.DataFrame(results).sort_values("Accuracy (%)", ascending=False)
res_df["Rank"] = range(1, len(res_df) + 1)

print("\n" + "=" * 65)
print("  FINAL SUMMARY TABLE")
print("=" * 65)
print(res_df[["Rank", "Detector", "Accuracy (%)",
              "Precision (%)", "Recall (%)", "F1-Score (%)"]].to_string(index=False))

best = res_df.iloc[0]
print(f"\n[DETECT] Best Detector  : {best['Detector']}")
print(f"[DETECT] Best Accuracy  : {best['Accuracy (%)']:.2f}%")
print(f"[DETECT] Best F1-Score  : {best['F1-Score (%)']:.2f}%")

# Save
res_df.to_csv("outputs/anomaly_detection_results.csv", index=False)
print("\n[DETECT] Results saved to outputs/anomaly_detection_results.csv")
print("=" * 65)
print("  ANOMALY DETECTION PIPELINE COMPLETE.")
print("=" * 65)
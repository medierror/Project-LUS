"""
Malware Detection System - Flask Web Application Backend
Trains RF and GB models on synthetic behavioral data and serves a live prediction API.
"""
import sys
import io
import os
import base64

# Fix Windows CP1252 encoding for print statements
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
)
from sklearn.decomposition import PCA

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Dataset definition
# ---------------------------------------------------------------------------
FEATURE_NAMES = [
    "api_calls_per_sec", "network_connections", "file_write_ops",
    "registry_modifications", "process_injections", "crypto_api_calls",
    "privilege_escalations", "suspicious_dll_loads", "memory_alloc_rate_mb",
    "entropy_of_executable", "avg_cpu_usage_pct", "self_replication_score",
    "c2_beacon_interval_sec", "obfuscation_score", "code_section_entropy",
]

# UI metadata: label, unit, slider range, and typical normal/malware values
# NOTE: c2_beacon_interval_sec is INVERTED — lower = more malicious.
#       The 'inverted' flag tells the frontend to flip the risk-color logic.
FEATURE_META = {
    "api_calls_per_sec":      {"label": "API Calls / sec",       "unit": "calls/s", "min": 0,   "max": 500, "normal": 50,   "malware": 200,  "inverted": False},
    "network_connections":    {"label": "Network Connections",    "unit": "count",   "min": 0,   "max": 150, "normal": 5,    "malware": 40,   "inverted": False},
    "file_write_ops":         {"label": "File Write Ops / sec",   "unit": "ops/s",   "min": 0,   "max": 200, "normal": 10,   "malware": 80,   "inverted": False},
    "registry_modifications": {"label": "Registry Modifications", "unit": "count",   "min": 0,   "max": 120, "normal": 3,    "malware": 35,   "inverted": False},
    "process_injections":     {"label": "Process Injections",     "unit": "count",   "min": 0,   "max": 50,  "normal": 0.2,  "malware": 15,   "inverted": False},
    "crypto_api_calls":       {"label": "Crypto API Calls",       "unit": "count",   "min": 0,   "max": 100, "normal": 2,    "malware": 30,   "inverted": False},
    "privilege_escalations":  {"label": "Privilege Escalations",  "unit": "count",   "min": 0,   "max": 30,  "normal": 0.1,  "malware": 8,    "inverted": False},
    "suspicious_dll_loads":   {"label": "Suspicious DLL Loads",   "unit": "count",   "min": 0,   "max": 40,  "normal": 0.3,  "malware": 12,   "inverted": False},
    "memory_alloc_rate_mb":   {"label": "Memory Alloc Rate",      "unit": "MB/s",    "min": 0,   "max": 400, "normal": 20,   "malware": 120,  "inverted": False},
    "entropy_of_executable":  {"label": "Executable Entropy",     "unit": "bits",    "min": 0,   "max": 8,   "normal": 5.5,  "malware": 7.2,  "inverted": False},
    "avg_cpu_usage_pct":      {"label": "Avg CPU Usage",          "unit": "%",       "min": 0,   "max": 100, "normal": 15,   "malware": 70,   "inverted": False},
    "self_replication_score": {"label": "Self-Replication Score", "unit": "0-10",    "min": 0,   "max": 10,  "normal": 0.05, "malware": 5,    "inverted": False},
    "c2_beacon_interval_sec": {"label": "C2 Beacon Interval",     "unit": "sec",     "min": 1,   "max": 500, "normal": 300,  "malware": 30,   "inverted": True},
    "obfuscation_score":      {"label": "Obfuscation Score",      "unit": "0-1",     "min": 0,   "max": 1,   "normal": 0.1,  "malware": 0.85, "inverted": False},
    "code_section_entropy":   {"label": "Code Section Entropy",   "unit": "bits",    "min": 0,   "max": 8,   "normal": 5.0,  "malware": 7.5,  "inverted": False},
}

# ---------------------------------------------------------------------------
# Generate synthetic dataset
# ---------------------------------------------------------------------------
NUM_NORMAL  = 1_500
NUM_MALWARE = 1_000
np.random.seed(42)

normal_data = {
    "api_calls_per_sec":      np.random.normal(50,  15,   NUM_NORMAL),
    "network_connections":    np.random.normal(5,   3,    NUM_NORMAL),
    "file_write_ops":         np.random.normal(10,  5,    NUM_NORMAL),
    "registry_modifications": np.random.normal(3,   2,    NUM_NORMAL),
    "process_injections":     np.random.exponential(0.2,  NUM_NORMAL),
    "crypto_api_calls":       np.random.normal(2,   1,    NUM_NORMAL),
    "privilege_escalations":  np.random.exponential(0.1,  NUM_NORMAL),
    "suspicious_dll_loads":   np.random.exponential(0.3,  NUM_NORMAL),
    "memory_alloc_rate_mb":   np.random.normal(20,  8,    NUM_NORMAL),
    "entropy_of_executable":  np.random.normal(5.5, 0.5,  NUM_NORMAL),
    "avg_cpu_usage_pct":      np.random.normal(15,  10,   NUM_NORMAL),
    "self_replication_score": np.random.exponential(0.05, NUM_NORMAL),
    "c2_beacon_interval_sec": np.random.normal(300, 100,  NUM_NORMAL),
    "obfuscation_score":      np.clip(np.random.normal(0.1, 0.05, NUM_NORMAL), 0, 1),
    "code_section_entropy":   np.random.normal(5.0, 0.4,  NUM_NORMAL),
}
malware_data = {
    "api_calls_per_sec":      np.random.normal(200, 60,  NUM_MALWARE),
    "network_connections":    np.random.normal(40,  15,  NUM_MALWARE),
    "file_write_ops":         np.random.normal(80,  25,  NUM_MALWARE),
    "registry_modifications": np.random.normal(35,  12,  NUM_MALWARE),
    "process_injections":     np.random.normal(15,  5,   NUM_MALWARE),
    "crypto_api_calls":       np.random.normal(30,  10,  NUM_MALWARE),
    "privilege_escalations":  np.random.normal(8,   3,   NUM_MALWARE),
    "suspicious_dll_loads":   np.random.normal(12,  4,   NUM_MALWARE),
    "memory_alloc_rate_mb":   np.random.normal(120, 40,  NUM_MALWARE),
    "entropy_of_executable":  np.random.normal(7.2, 0.4, NUM_MALWARE),
    "avg_cpu_usage_pct":      np.random.normal(70,  20,  NUM_MALWARE),
    "self_replication_score": np.random.normal(5,   2,   NUM_MALWARE),
    "c2_beacon_interval_sec": np.random.normal(30,  15,  NUM_MALWARE),
    "obfuscation_score":      np.clip(np.random.normal(0.85, 0.1, NUM_MALWARE), 0, 1),
    "code_section_entropy":   np.random.normal(7.5, 0.3, NUM_MALWARE),
}

df_normal           = pd.DataFrame(normal_data,  columns=FEATURE_NAMES)
df_malware          = pd.DataFrame(malware_data, columns=FEATURE_NAMES)
df_normal["label"]  = 0
df_malware["label"] = 1
df = pd.concat([df_normal, df_malware], ignore_index=True).sample(frac=1, random_state=42)

# Clip negative values where they make no physical sense
NON_NEGATIVE = [f for f in FEATURE_NAMES
                if f not in ("entropy_of_executable", "code_section_entropy", "obfuscation_score")]
df[NON_NEGATIVE] = df[NON_NEGATIVE].clip(lower=0)

# ---------------------------------------------------------------------------
# Train/test split & scaling
# ---------------------------------------------------------------------------
X = df[FEATURE_NAMES].values
y = df["label"].values
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)
scaler    = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# ---------------------------------------------------------------------------
# Model training
# ---------------------------------------------------------------------------
rf = RandomForestClassifier(
    n_estimators=300, min_samples_leaf=2,
    class_weight="balanced", random_state=42, n_jobs=-1,
)
rf.fit(X_train_s, y_train)

gb = GradientBoostingClassifier(
    n_estimators=300, learning_rate=0.08,
    max_depth=5, subsample=0.8, random_state=42,
)
gb.fit(X_train_s, y_train)

y_pred_rf = rf.predict(X_test_s)
y_prob_rf = rf.predict_proba(X_test_s)[:, 1]
y_pred_gb = gb.predict(X_test_s)
y_prob_gb = gb.predict_proba(X_test_s)[:, 1]

# Feature importance (sorted descending)
feature_importance = sorted(
    zip(FEATURE_NAMES, rf.feature_importances_),
    key=lambda x: x[1], reverse=True,
)

# PCA for 2-D scatter
pca_model = PCA(n_components=2, random_state=42)
scaler2   = StandardScaler()
X_all     = np.vstack([X_train, X_test])
y_all     = np.concatenate([y_train, y_test])
X_pca     = pca_model.fit_transform(scaler2.fit_transform(X_all))

print("[OK] Models trained and ready.")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def img_to_b64(path: str) -> str:
    """Return base64-encoded PNG or empty string if file not found."""
    if os.path.exists(path):
        with open(path, "rb") as fh:
            return base64.b64encode(fh.read()).decode()
    return ""


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/stats")
def stats():
    """Return dataset info, model metrics, feature importance, and PCA coords."""
    cm_rf = confusion_matrix(y_test, y_pred_rf).tolist()
    cm_gb = confusion_matrix(y_test, y_pred_gb).tolist()
    return jsonify({
        "dataset": {
            "total":    int(len(df)),
            "normal":   int(NUM_NORMAL),
            "malware":  int(NUM_MALWARE),
            "features": len(FEATURE_NAMES),
        },
        "models": {
            "rf": {
                "accuracy":  round(accuracy_score(y_test, y_pred_rf), 4),
                "precision": round(precision_score(y_test, y_pred_rf), 4),
                "recall":    round(recall_score(y_test, y_pred_rf), 4),
                "f1":        round(f1_score(y_test, y_pred_rf), 4),
                "auc":       round(roc_auc_score(y_test, y_prob_rf), 4),
                "cm":        cm_rf,
            },
            "gb": {
                "accuracy":  round(accuracy_score(y_test, y_pred_gb), 4),
                "precision": round(precision_score(y_test, y_pred_gb), 4),
                "recall":    round(recall_score(y_test, y_pred_gb), 4),
                "f1":        round(f1_score(y_test, y_pred_gb), 4),
                "auc":       round(roc_auc_score(y_test, y_prob_gb), 4),
                "cm":        cm_gb,
            },
        },
        "feature_importance": [
            {"name": n, "value": round(v, 5)} for n, v in feature_importance
        ],
        "feature_meta":  FEATURE_META,
        "feature_names": FEATURE_NAMES,
        "pca": {
            "points":   X_pca.tolist(),
            "labels":   y_all.tolist(),
            "variance": [round(v * 100, 1) for v in pca_model.explained_variance_ratio_],
        },
    })


@app.route("/api/predict", methods=["POST"])
def predict():
    """Accept feature values and return malware probability from both models."""
    data   = request.get_json(force=True)
    values = [float(data.get(f, 0)) for f in FEATURE_NAMES]
    X_in   = scaler.transform([values])

    prob_rf   = float(rf.predict_proba(X_in)[0][1])
    prob_gb   = float(gb.predict_proba(X_in)[0][1])
    ensemble  = (prob_rf + prob_gb) / 2

    return jsonify({
        "rf":       round(prob_rf  * 100, 2),
        "gb":       round(prob_gb  * 100, 2),
        "ensemble": round(ensemble * 100, 2),
        "verdict":  "MALWARE" if ensemble >= 0.5 else "NORMAL",
    })


@app.route("/api/images")
def images():
    """Return all 8 pre-generated PNG figures as base64 strings."""
    out_dir = os.path.join(os.path.dirname(__file__), "malware_detection_output")
    fnames  = [
        "fig1_feature_distributions.png",
        "fig2_class_dist_and_metrics.png",
        "fig3_confusion_matrices.png",
        "fig4_roc_curves.png",
        "fig5_feature_importance.png",
        "fig6_pca_scatter.png",
        "fig7_malware_gauge.png",
        "fig8_correlation_heatmap.png",
    ]
    return jsonify({f: img_to_b64(os.path.join(out_dir, f)) for f in fnames})


if __name__ == "__main__":
    app.run(debug=False, port=5000)

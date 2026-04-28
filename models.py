"""
models.py — AI-Based Anomaly Detection for Cloud Security
Uses Isolation Forest (primary) + DBSCAN (secondary) as per the framework.
Reference: AI Based Anomaly Detection Systems for Cloud Security (Oye Emma, Dean Maxwell, 2024)
"""

import sqlite3
import numpy as np
import json
from sklearn.ensemble import IsolationForest
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
import warnings
warnings.filterwarnings("ignore")

DB = "logs.db"


# ─────────────────────────────────────────────
# 1. DATA LOADING
# ─────────────────────────────────────────────

def load_data():
    """Load all logs from SQLite into a list of dicts."""
    conn = sqlite3.connect(DB)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    cur.execute("SELECT * FROM logs")
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


# ─────────────────────────────────────────────
# 2. FEATURE ENGINEERING
# ─────────────────────────────────────────────

def engineer_features(rows):
    """
    Convert raw log rows into a numeric feature matrix.
    Features chosen to match the framework's data collection strategy
    (network traffic, user activity, system performance metrics).
    """
    le_user   = LabelEncoder()
    le_api    = LabelEncoder()
    le_region = LabelEncoder()

    users   = [r["user"]   for r in rows]
    apis    = [r["api"]    for r in rows]
    regions = [r["region"] for r in rows]

    user_enc   = le_user.fit_transform(users)
    api_enc    = le_api.fit_transform(apis)
    region_enc = le_region.fit_transform(regions)

    features = []
    for i, r in enumerate(rows):
        features.append([
            user_enc[i],            # encoded user identity
            api_enc[i],             # encoded API call type
            region_enc[i],          # encoded region
            float(r["response_time"]),  # response time (ms) — key metric
            float(r["bytes"]),          # bytes transferred — exfil indicator
            float(r["status"]),         # HTTP status code
        ])

    X = np.array(features, dtype=np.float64)
    y = np.array([r["is_anomaly"] for r in rows], dtype=int)  # ground truth

    encoders = {
        "user":   le_user,
        "api":    le_api,
        "region": le_region,
    }
    return X, y, encoders


# ─────────────────────────────────────────────
# 3. ISOLATION FOREST (Primary Model)
# ─────────────────────────────────────────────

def run_isolation_forest(X, contamination=0.03):
    """
    Isolation Forest: unsupervised, no labels needed.
    Ideal for cloud security where labeled anomaly data is scarce.
    contamination ~ expected fraction of anomalies in the dataset.
    Returns: binary predictions (1=anomaly, 0=normal) and anomaly scores.
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = IsolationForest(
        n_estimators=200,       # more trees = more stable
        contamination=contamination,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_scaled)

    # sklearn returns -1 for anomaly, 1 for normal → convert to 0/1
    raw_pred = model.predict(X_scaled)
    predictions = np.where(raw_pred == -1, 1, 0)

    # anomaly score: lower (more negative) = more anomalous
    scores = model.decision_function(X_scaled)  # range ~ [-0.5, 0.5]
    # normalise to [0,1] where 1 = most anomalous
    anomaly_scores = 1 - (scores - scores.min()) / (scores.max() - scores.min() + 1e-9)

    return predictions, anomaly_scores, scaler, model


# ─────────────────────────────────────────────
# 4. DBSCAN (Secondary / Cross-Validation Model)
# ─────────────────────────────────────────────

def run_dbscan(X, eps=1.5, min_samples=10):
    """
    DBSCAN: density-based clustering.
    Points in low-density regions (label == -1) are anomalies.
    Complements Isolation Forest by capturing cluster-shaped anomalies.
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    db = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1)
    labels = db.fit_predict(X_scaled)

    # DBSCAN noise points (label == -1) treated as anomalies
    predictions = np.where(labels == -1, 1, 0)
    return predictions


# ─────────────────────────────────────────────
# 5. HYBRID ENSEMBLE (IF + DBSCAN)
# ─────────────────────────────────────────────

def run_hybrid(X, contamination=0.03):
    """
    Ensemble: flag a point as anomaly only if BOTH models agree.
    Reduces false positives — key goal of the framework.
    """
    if_pred, scores, scaler, if_model = run_isolation_forest(X, contamination)
    db_pred = run_dbscan(X)

    # Strict: both must flag → lower FP rate
    hybrid_pred = np.where((if_pred == 1) & (db_pred == 1), 1, 0)
    return hybrid_pred, scores, if_pred, db_pred


# ─────────────────────────────────────────────
# 6. EVALUATION
# ─────────────────────────────────────────────

def evaluate(y_true, y_pred, model_name="Model"):
    """Print precision / recall / F1 for each model against ground truth."""
    print(f"\n{'='*50}")
    print(f"  {model_name} Evaluation")
    print(f"{'='*50}")
    print(classification_report(y_true, y_pred, target_names=["Normal", "Anomaly"]))

    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    print(f"  True Positives  (detected anomalies)  : {tp}")
    print(f"  False Positives (false alarms)         : {fp}")
    print(f"  False Negatives (missed anomalies)     : {fn}")
    print(f"  True Negatives  (correct normals)      : {tn}")

    return {"tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)}


# ─────────────────────────────────────────────
# 7. WRITE PREDICTIONS BACK TO DB
# ─────────────────────────────────────────────

def write_predictions_to_db(rows, predictions, scores):
    """
    Persist ML-predicted anomaly labels and scores back to the database.
    Adds two columns: ml_anomaly (0/1) and anomaly_score (float).
    """
    conn = sqlite3.connect(DB)
    cur = conn.cursor()

    # Add columns if they don't already exist
    try:
        cur.execute("ALTER TABLE logs ADD COLUMN ml_anomaly INTEGER DEFAULT 0")
    except sqlite3.OperationalError:
        pass  # column already exists
    try:
        cur.execute("ALTER TABLE logs ADD COLUMN anomaly_score REAL DEFAULT 0.0")
    except sqlite3.OperationalError:
        pass

    for i, row in enumerate(rows):
        cur.execute(
            "UPDATE logs SET ml_anomaly=?, anomaly_score=? WHERE id=?",
            (int(predictions[i]), round(float(scores[i]), 4), row["id"])
        )

    conn.commit()
    conn.close()
    print(f"\n✓ Wrote ML predictions for {len(rows)} rows back to {DB}")


# ─────────────────────────────────────────────
# 8. GET ML STATS (called by FastAPI)
# ─────────────────────────────────────────────

def get_ml_stats():
    """Return detection summary stats from ML predictions stored in the DB."""
    conn = sqlite3.connect(DB)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    try:
        cur.execute("SELECT COUNT(*) as c FROM logs WHERE ml_anomaly=1")
        ml_detected = cur.fetchone()["c"]

        cur.execute("SELECT COUNT(*) as c FROM logs WHERE is_anomaly=1 AND ml_anomaly=1")
        true_positives = cur.fetchone()["c"]

        cur.execute("SELECT COUNT(*) as c FROM logs WHERE is_anomaly=0 AND ml_anomaly=1")
        false_positives = cur.fetchone()["c"]

        cur.execute("SELECT COUNT(*) as c FROM logs WHERE is_anomaly=1 AND ml_anomaly=0")
        false_negatives = cur.fetchone()["c"]

        cur.execute("SELECT COUNT(*) as c FROM logs WHERE is_anomaly=1")
        total_true = cur.fetchone()["c"]

        cur.execute("SELECT AVG(anomaly_score) as s FROM logs WHERE ml_anomaly=1")
        avg_score = cur.fetchone()["s"] or 0

        conn.close()
        precision = true_positives / (true_positives + false_positives + 1e-9)
        recall    = true_positives / (total_true + 1e-9)
        f1        = 2 * precision * recall / (precision + recall + 1e-9)

        return {
            "ml_detected":     ml_detected,
            "true_positives":  true_positives,
            "false_positives": false_positives,
            "false_negatives": false_negatives,
            "precision":       round(precision, 3),
            "recall":          round(recall, 3),
            "f1_score":        round(f1, 3),
            "avg_anomaly_score": round(avg_score, 4),
        }
    except Exception as e:
        conn.close()
        return {"error": str(e), "ml_detected": 0}


def get_score_distribution():
    """Return anomaly score buckets for histogram chart."""
    conn = sqlite3.connect(DB)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    try:
        cur.execute("SELECT anomaly_score FROM logs")
        scores = [row["anomaly_score"] for row in cur.fetchall() if row["anomaly_score"] is not None]
        conn.close()
        buckets = [0] * 10
        for s in scores:
            idx = min(int(s * 10), 9)
            buckets[idx] += 1
        return {"labels": [f"{i/10:.1f}-{(i+1)/10:.1f}" for i in range(10)], "counts": buckets}
    except Exception:
        conn.close()
        return {"labels": [], "counts": []}


def get_top_anomalous_users():
    """Return users sorted by number of ML-flagged events."""
    conn = sqlite3.connect(DB)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    try:
        cur.execute("""
            SELECT user, COUNT(*) as flagged
            FROM logs WHERE ml_anomaly=1
            GROUP BY user ORDER BY flagged DESC LIMIT 10
        """)
        rows = [dict(r) for r in cur.fetchall()]
        conn.close()
        return rows
    except Exception:
        conn.close()
        return []


# ─────────────────────────────────────────────
# 9. MAIN — Train & Persist
# ─────────────────────────────────────────────

def train_and_persist():
    """
    Full pipeline: load → engineer features → train → evaluate → persist.
    Call this once to initialise (or re-train) the ML layer.
    """
    print("Loading data …")
    rows = load_data()
    print(f"  {len(rows)} log records loaded.")

    print("\nEngineering features …")
    X, y, encoders = engineer_features(rows)

    print("\nRunning Isolation Forest …")
    if_pred, scores, _, _ = run_isolation_forest(X)
    evaluate(y, if_pred, "Isolation Forest")

    print("\nRunning DBSCAN …")
    db_pred = run_dbscan(X)
    evaluate(y, db_pred, "DBSCAN")

    print("\nRunning Hybrid Ensemble (IF ∩ DBSCAN) …")
    hybrid_pred, scores, _, _ = run_hybrid(X)
    evaluate(y, hybrid_pred, "Hybrid Ensemble")

    print("\nPersisting hybrid predictions to database …")
    write_predictions_to_db(rows, hybrid_pred, scores)

    stats = get_ml_stats()
    print(f"\n{'='*50}")
    print("  Final ML Stats")
    print(f"{'='*50}")
    for k, v in stats.items():
        print(f"  {k:25s}: {v}")

    return stats


if __name__ == "__main__":
    train_and_persist()
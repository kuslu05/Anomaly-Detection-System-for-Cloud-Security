"""
main.py — FastAPI backend for Cloud Security Anomaly Detection Dashboard
Run with: uvicorn main:app --reload
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import threading

from database import (
    get_all_logs,
    get_anomalies,
    get_stats,
    get_logs_by_user,
    get_logs_by_region,
)
from models import (
    train_and_persist,
    get_ml_stats,
    get_score_distribution,
    get_top_anomalous_users,
    load_data,
)

import sqlite3
DB = "logs.db"

app = FastAPI(
    title="Cloud Security Anomaly Detection API",
    description="AI-based anomaly detection system for cloud security logs",
    version="1.0.0",
)

# Allow frontend (any origin) to call the API during development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────
# Health check
# ─────────────────────────────────────────────
@app.get("/")
def root():
    return {"status": "ok", "message": "Cloud Security Anomaly Detection API is running."}


# ─────────────────────────────────────────────
# Dashboard summary stats
# ─────────────────────────────────────────────
@app.get("/api/stats")
def stats():
    """Combined stats: raw DB stats + ML model stats."""
    db_stats = get_stats()
    ml_stats = get_ml_stats()
    return {**db_stats, **ml_stats}


# ─────────────────────────────────────────────
# Logs
# ─────────────────────────────────────────────
@app.get("/api/logs")
def logs(limit: int = 100):
    """Return the most recent N log records."""
    return get_all_logs(limit=limit)


@app.get("/api/anomalies")
def anomalies():
    """Return ground-truth labelled anomalies (injected during log generation)."""
    return get_anomalies()


@app.get("/api/ml-anomalies")
def ml_anomalies(limit: int = 200):
    """Return logs flagged as anomalies by the ML model."""
    conn = sqlite3.connect(DB)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    try:
        cur.execute(
            "SELECT * FROM logs WHERE ml_anomaly=1 ORDER BY anomaly_score DESC LIMIT ?",
            (limit,)
        )
        rows = [dict(r) for r in cur.fetchall()]
        conn.close()
        return rows
    except Exception as e:
        conn.close()
        raise HTTPException(status_code=500, detail=str(e))


# ─────────────────────────────────────────────
# Charts / aggregations
# ─────────────────────────────────────────────
@app.get("/api/logs-by-user")
def logs_by_user():
    return get_logs_by_user()


@app.get("/api/logs-by-region")
def logs_by_region():
    return get_logs_by_region()


@app.get("/api/score-distribution")
def score_distribution():
    """Anomaly score histogram for the score distribution chart."""
    return get_score_distribution()


@app.get("/api/top-anomalous-users")
def top_anomalous_users():
    """Users with the most ML-flagged events."""
    return get_top_anomalous_users()


@app.get("/api/timeline")
def timeline():
    """
    Returns hourly counts of normal vs anomalous events for the last 24 h.
    Used to draw the activity timeline chart.
    """
    conn = sqlite3.connect(DB)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    cur.execute("""
        SELECT
            strftime('%H:00', timestamp) as hour,
            SUM(CASE WHEN ml_anomaly=1 THEN 1 ELSE 0 END) as anomalies,
            SUM(CASE WHEN ml_anomaly=0 THEN 1 ELSE 0 END) as normal
        FROM logs
        GROUP BY hour
        ORDER BY hour
    """)
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


@app.get("/api/api-breakdown")
def api_breakdown():
    """Count of events per API call type."""
    conn = sqlite3.connect(DB)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    cur.execute("""
        SELECT api, COUNT(*) as count,
               SUM(CASE WHEN ml_anomaly=1 THEN 1 ELSE 0 END) as flagged
        FROM logs
        GROUP BY api
        ORDER BY count DESC
    """)
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


# ─────────────────────────────────────────────
# ML Training trigger
# ─────────────────────────────────────────────
_training_lock = threading.Lock()
_training_status = {"running": False, "done": False, "error": None}


@app.post("/api/train")
def train():
    """
    Trigger ML model training in the background.
    Returns immediately; poll /api/train/status for progress.
    """
    if _training_status["running"]:
        return {"status": "already_running"}

    def _run():
        _training_status["running"] = True
        _training_status["done"]    = False
        _training_status["error"]   = None
        try:
            train_and_persist()
            _training_status["done"] = True
        except Exception as e:
            _training_status["error"] = str(e)
        finally:
            _training_status["running"] = False

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    return {"status": "started"}


@app.get("/api/train/status")
def train_status():
    return _training_status
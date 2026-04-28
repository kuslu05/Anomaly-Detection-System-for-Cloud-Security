import sqlite3

DB = 'logs.db'

def get_connection():
    conn = sqlite3.connect(DB)
    conn.row_factory = sqlite3.Row  # returns rows as dictionaries
    return conn

def get_all_logs(limit=100):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT * FROM logs ORDER BY timestamp DESC LIMIT ?", (limit,))
    rows = cur.fetchall()
    conn.close()
    return [dict(row) for row in rows]

def get_anomalies():
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT * FROM logs WHERE is_anomaly = 1 ORDER BY timestamp DESC")
    rows = cur.fetchall()
    conn.close()
    return [dict(row) for row in rows]

def get_stats():
    conn = get_connection()
    cur = conn.cursor()
    
    cur.execute("SELECT COUNT(*) as total FROM logs")
    total = cur.fetchone()['total']
    
    cur.execute("SELECT COUNT(*) as anomalies FROM logs WHERE is_anomaly = 1")
    anomalies = cur.fetchone()['anomalies']
    
    cur.execute("SELECT COUNT(*) as errors FROM logs WHERE status != 200")
    errors = cur.fetchone()['errors']
    
    cur.execute("SELECT AVG(response_time) as avg_response FROM logs")
    avg_response = cur.fetchone()['avg_response']
    
    conn.close()
    return {
        "total_logs": total,
        "total_anomalies": anomalies,
        "total_errors": errors,
        "avg_response_time": round(avg_response, 3)
    }

def get_logs_by_user():
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        SELECT user, COUNT(*) as count 
        FROM logs 
        GROUP BY user 
        ORDER BY count DESC
    """)
    rows = cur.fetchall()
    conn.close()
    return [dict(row) for row in rows]

def get_logs_by_region():
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        SELECT region, COUNT(*) as count 
        FROM logs 
        GROUP BY region 
        ORDER BY count DESC
    """)
    rows = cur.fetchall()
    conn.close()
    return [dict(row) for row in rows]
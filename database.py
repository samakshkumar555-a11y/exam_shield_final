import sqlite3
from datetime import datetime

DB_NAME = "visionguard.db"

def init_db():
    """Initializes the incidents table if it does not exist."""
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS incidents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            desk_id TEXT NOT NULL,
            student_id TEXT NOT NULL,
            violation_type TEXT NOT NULL,
            yaw_angle REAL NOT NULL,
            pitch_angle REAL NOT NULL,
            duration REAL NOT NULL,
            snapshot_path TEXT NOT NULL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()

def log_incident(desk_id: str, student_id: str, violation_type: str, 
                 yaw: float, pitch: float, duration: float, snapshot_path: str):
    """Inserts a new violation entry into the database."""
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO incidents (desk_id, student_id, violation_type, yaw_angle, pitch_angle, duration, snapshot_path, timestamp)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (desk_id, student_id, violation_type, yaw, pitch, duration, snapshot_path, datetime.utcnow().isoformat()))
    conn.commit()
    conn.close()

def get_recent_incidents(limit: int = 20):
    """Fetches the latest violation records for dashboard display."""
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute("""
        SELECT id, desk_id, student_id, violation_type, yaw_angle, pitch_angle, duration, snapshot_path, timestamp
        FROM incidents
        ORDER BY id DESC
        LIMIT ?
    """, (limit,))
    rows = cursor.fetchall()
    conn.close()
    
    incidents = []
    for r in rows:
        incidents.append({
            "id": r[0],
            "desk_id": r[1],
            "student_id": r[2],
            "violation_type": r[3],
            "yaw": r[4],
            "pitch": r[5],
            "duration": r[6],
            "snapshot_path": r[7],
            "timestamp": r[8]
        })
    return incidents

# --- Standalone Test Block ---
if __name__ == "__main__":
    print("[*] Initializing Database...")
    init_db()
    
    print("[*] Inserting Dummy Incident...")
    log_incident(
        desk_id="DESK-04",
        student_id="STU-042",
        violation_type="PERSISTENT_HEAD_GLANCE",
        yaw=38.5,
        pitch=12.0,
        duration=2.1,
        snapshot_path="evidence/dummy_test.jpg"
    )
    
    print("[*] Fetching Records...")
    records = get_recent_incidents(limit=5)
    print("[+] Successfully fetched:", records)
import sqlite3
from datetime import datetime

DB_NAME = "field_data.db"

def init_db():
    conn = sqlite3.connect(DB_NAME)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS field_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            latitude REAL NOT NULL,
            longitude REAL NOT NULL,
            detection_result TEXT
        )
    """)
    conn.commit()
    conn.close()

def insert_record(latitude, longitude, detection_result=None):
    conn = sqlite3.connect(DB_NAME)
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO field_records (timestamp, latitude, longitude, detection_result)
        VALUES (?, ?, ?, ?)
    """, (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), latitude, longitude, detection_result))
    conn.commit()
    conn.close()

def fetch_all():
    conn = sqlite3.connect(DB_NAME)
    cur = conn.cursor()
    cur.execute("SELECT * FROM field_records ORDER BY id DESC")
    rows = cur.fetchall()
    conn.close()
    return rows

def fetch_latest():
    conn = sqlite3.connect(DB_NAME)
    cur = conn.cursor()
    cur.execute("SELECT * FROM field_records ORDER BY id DESC LIMIT 1")
    row = cur.fetchone()
    conn.close()
    return row

def clear_database():
    conn = sqlite3.connect(DB_NAME)
    cur = conn.cursor()
    cur.execute("DELETE FROM field_records")
    conn.commit()
    conn.close()

if __name__ == "__main__":
    init_db()
    print("Database initialized.")

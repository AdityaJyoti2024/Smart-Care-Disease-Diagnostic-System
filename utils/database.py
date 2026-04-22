import sqlite3
import datetime
import os

DB_NAME = "smart_care.db"

def get_db_connection():
    conn = sqlite3.connect(DB_NAME)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db_connection()
    c = conn.cursor()
    
    # Create Patients Table
    c.execute('''
        CREATE TABLE IF NOT EXISTS patients (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            age INTEGER,
            gender TEXT
        )
    ''')
    
    # Create History Records Table
    c.execute('''
        CREATE TABLE IF NOT EXISTS records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id INTEGER,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            diabetes_prob REAL,
            skin_risk_level TEXT,
            overall_risk_score REAL,
            overall_risk_category TEXT,
            FOREIGN KEY (patient_id) REFERENCES patients (id)
        )
    ''')
    
    # Check if demo patient exists, if not create one
    c.execute('SELECT * FROM patients WHERE name = "Demo User"')
    if not c.fetchone():
        c.execute('INSERT INTO patients (name, age, gender) VALUES (?, ?, ?)', ("Demo User", 30, "M"))
        print("Created Demo User")
    
    conn.commit()
    conn.close()
    print("Database Initialized.")

def save_record(patient_id, diabetes_prob, skin_risk, risk_score, risk_category):
    conn = get_db_connection()
    c = conn.cursor()
    c.execute('''
        INSERT INTO records (patient_id, diabetes_prob, skin_risk_level, overall_risk_score, overall_risk_category)
        VALUES (?, ?, ?, ?, ?)
    ''', (patient_id, diabetes_prob, skin_risk, risk_score, risk_category))
    conn.commit()
    conn.close()

def get_patient_history(patient_id):
    conn = get_db_connection()
    records = conn.execute('SELECT * FROM records WHERE patient_id = ? ORDER BY timestamp ASC', (patient_id,)).fetchall()
    conn.close()
    return [dict(ix) for ix in records]

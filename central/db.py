import sqlite3
import json
import os

DB_DIR = "/app/data"
DB_PATH = os.path.join(DB_DIR, "omni.db")

def get_db():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    os.makedirs(DB_DIR, exist_ok=True)
    conn = get_db()
    cursor = conn.cursor()
    
    # Workers Table
    # status: pending, active, disconnected
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS workers (
            worker_id TEXT PRIMARY KEY,
            custom_name TEXT,
            host TEXT,
            port INTEGER,
            status TEXT,
            last_seen TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            gpus_json TEXT
        )
    ''')
    
    # Deployments Table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS deployments (
            id TEXT PRIMARY KEY,
            name TEXT,
            model TEXT,
            served_model_name TEXT,
            deployment_type TEXT,
            status TEXT,
            gpus_json TEXT,
            nodes_json TEXT
        )
    ''')
    
    # Simple migration for existing DB
    try:
        cursor.execute("ALTER TABLE deployments ADD COLUMN served_model_name TEXT")
    except sqlite3.OperationalError:
        pass # Column already exists

    try:
        cursor.execute("ALTER TABLE deployments ADD COLUMN engine TEXT DEFAULT 'vllm'")
    except sqlite3.OperationalError:
        pass # Column already exists

    # Engine/deploy settings (max_len, gpu_util, extra_args, parsers, image,
    # is_embedding, block_size) so the UI can show what a deployment actually
    # runs with and redeploy it without the operator retyping everything.
    try:
        cursor.execute("ALTER TABLE deployments ADD COLUMN config_json TEXT")
    except sqlite3.OperationalError:
        pass # Column already exists
    
    # One-time host enrollment tokens issued from the Hosts page ("Add host").
    # Only a SHA-256 of the token is kept; the plaintext is shown once. A token
    # is redeemed by /agent/enroll for one worker_id (re-running the installer
    # for that same id is allowed until it expires), and the worker that then
    # registers under that id is accepted without manual approval.
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS enroll_tokens (
            token_hash TEXT PRIMARY KEY,
            note TEXT,
            created_at REAL,
            expires_at REAL,
            used_at REAL,
            used_by TEXT
        )
    ''')

    # Platform settings (key → value), e.g. the Dynamo runtime image every
    # deployment and both frontends run (Settings page; see runtime.py).
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS settings (
            key TEXT PRIMARY KEY,
            value TEXT,
            updated_at REAL
        )
    ''')

    # Configs Table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS configs (
            name TEXT PRIMARY KEY,
            config_json TEXT
        )
    ''')
    
    conn.commit()
    conn.close()

init_db()

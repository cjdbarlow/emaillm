#!/usr/bin/env python3
# Shared database setup and constants for the email classifier project

import json
import sqlite3
from pathlib import Path

# Setup
PROJECT_ROOT = Path(__file__).parent.parent
DB_PATH = PROJECT_ROOT / "data" / "emails.db"
CONFIG_PATH = PROJECT_ROOT / "config" / "accounts.json"

def _load_config():
    with open(CONFIG_PATH) as f:
        return json.load(f)

_config = _load_config()
CATEGORIES = _config["categories"]
CATEGORY_DESCRIPTIONS = _config.get("category_descriptions", {})
CLASSIFIER_EXCLUDED = _config.get("classifier_excluded", [])
PRECISION_TARGETS = _config.get("precision_targets", {})
TRAIN_VAL_TEST_SPLIT = _config.get("train_val_test_split", [0.70, 0.15, 0.15])
LABELLED_ACCOUNT = _config["labelled_account"]
UNLABELLED_ACCOUNT = _config["unlabelled_account"]

SCHEMA = """
    CREATE TABLE IF NOT EXISTS emails (
        id INTEGER PRIMARY KEY,
        mail_id TEXT UNIQUE,
        subject TEXT,
        sender TEXT,
        sender_domain TEXT,
        recipient TEXT,
        recipient_count INTEGER DEFAULT 1,
        body TEXT,
        attachment_names TEXT,
        date_received INTEGER,
        account TEXT,
        current_mailbox TEXT,

        -- Labelling
        is_labelled BOOLEAN DEFAULT 0,
        human_label TEXT,

        -- Prediction
        embeddings BLOB,
        predicted_label TEXT,
        confidence REAL,
        prediction_source TEXT,
        llm_reasoning TEXT,
        svc_raw_prediction TEXT,
        svc_raw_confidence REAL,

        -- Review
        reviewed BOOLEAN DEFAULT 0,
        final_label TEXT,

        -- Execution
        moved BOOLEAN DEFAULT 0,
        moved_at TEXT
    );

    CREATE INDEX IF NOT EXISTS idx_current_mailbox ON emails(current_mailbox);
    CREATE INDEX IF NOT EXISTS idx_predicted_label ON emails(predicted_label);
    CREATE INDEX IF NOT EXISTS idx_confidence ON emails(confidence);
    CREATE INDEX IF NOT EXISTS idx_sender_domain ON emails(sender_domain);
    CREATE INDEX IF NOT EXISTS idx_is_labelled ON emails(is_labelled);
    CREATE INDEX IF NOT EXISTS idx_human_label ON emails(human_label);
    CREATE INDEX IF NOT EXISTS idx_mail_id ON emails(mail_id);
"""

def _migrate(conn):
    """Add new columns to existing databases that predate the current schema."""
    cur = conn.cursor()
    cur.execute("PRAGMA table_info(emails)")
    existing = {row[1] for row in cur.fetchall()}
    if "svc_raw_prediction" not in existing:
        conn.execute("ALTER TABLE emails ADD COLUMN svc_raw_prediction TEXT")
    if "svc_raw_confidence" not in existing:
        conn.execute("ALTER TABLE emails ADD COLUMN svc_raw_confidence REAL")
    conn.commit()


def get_connection():
    """Create database and tables if needed, return connection."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(SCHEMA)
    _migrate(conn)
    conn.commit()
    return conn

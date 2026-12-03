import sqlite3
from pathlib import Path

def build_flat_table(db_path="data/banking_fraud.db", sql_path="sql/01_flat_table.sql"):
    with sqlite3.connect(db_path) as conn:
        conn.executescript(Path(sql_path).read_text())
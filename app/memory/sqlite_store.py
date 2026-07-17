import sqlite3
import json
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional
import aiosqlite
from app.config import settings
from app.utils import logger

class SQLiteStore:
    def __init__(self, db_path: str = None):
        self.db_path = db_path or settings.SQLITE_DB_PATH
        # Ensure parent directory exists
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self):
        """Synchronously initialize tables if they do not exist."""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    user_query TEXT,
                    final_answer TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT,
                    role TEXT,
                    content TEXT,
                    reasoning_content TEXT,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id)
                )
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS plans (
                    session_id TEXT PRIMARY KEY,
                    plan_steps_json TEXT,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id)
                )
            """)
            conn.commit()
            conn.close()
            logger.info("SQLite database tables verified/created successfully.")
        except Exception as e:
            logger.error(f"Error initializing SQLite DB: {e}")
            raise e

    async def create_session(self, session_id: str, user_query: str):
        """Creates a new session in relational memory."""
        try:
            async with aiosqlite.connect(self.db_path) as db:
                await db.execute(
                    "INSERT OR IGNORE INTO sessions (session_id, user_query) VALUES (?, ?)",
                    (session_id, user_query)
                )
                await db.commit()
        except Exception as e:
            logger.error(f"Error creating session {session_id}: {e}")

    async def update_session_answer(self, session_id: str, final_answer: str):
        """Updates session record with the completed output."""
        try:
            async with aiosqlite.connect(self.db_path) as db:
                await db.execute(
                    "UPDATE sessions SET final_answer = ? WHERE session_id = ?",
                    (final_answer, session_id)
                )
                await db.commit()
        except Exception as e:
            logger.error(f"Error updating session final answer {session_id}: {e}")

    async def add_message(self, session_id: str, role: str, content: str, reasoning_content: Optional[str] = None):
        """Records a single message exchange."""
        try:
            async with aiosqlite.connect(self.db_path) as db:
                await db.execute(
                    "INSERT INTO messages (session_id, role, content, reasoning_content) VALUES (?, ?, ?, ?)",
                    (session_id, role, content, reasoning_content)
                )
                await db.commit()
        except Exception as e:
            logger.error(f"Error adding message to session {session_id}: {e}")

    async def save_plan(self, session_id: str, plan_steps: List[Dict[str, Any]]):
        """Saves current plan status."""
        try:
            plan_json = json.dumps(plan_steps)
            async with aiosqlite.connect(self.db_path) as db:
                await db.execute(
                    "INSERT OR REPLACE INTO plans (session_id, plan_steps_json, updated_at) VALUES (?, ?, ?)",
                    (session_id, plan_json, datetime.now().isoformat())
                )
                await db.commit()
        except Exception as e:
            logger.error(f"Error saving plan for session {session_id}: {e}")

    async def get_session_messages(self, session_id: str) -> List[Dict[str, Any]]:
        """Retrieves conversational trace for a session."""
        try:
            async with aiosqlite.connect(self.db_path) as db:
                db.row_factory = aiosqlite.Row
                async with db.execute(
                    "SELECT role, content, reasoning_content, timestamp FROM messages WHERE session_id = ? ORDER BY id ASC",
                    (session_id,)
                ) as cursor:
                    rows = await cursor.fetchall()
                    return [dict(row) for row in rows]
        except Exception as e:
            logger.error(f"Error fetching messages for session {session_id}: {e}")
            return []

    async def get_plan(self, session_id: str) -> Optional[List[Dict[str, Any]]]:
        """Retrieves active plan details."""
        try:
            async with aiosqlite.connect(self.db_path) as db:
                async with db.execute(
                    "SELECT plan_steps_json FROM plans WHERE session_id = ?",
                    (session_id,)
                ) as cursor:
                    row = await cursor.fetchone()
                    if row:
                        return json.loads(row[0])
                    return None
        except Exception as e:
            logger.error(f"Error fetching plan for session {session_id}: {e}")
            return None

    async def clear_all(self):
        """Wipes SQLite store content."""
        try:
            async with aiosqlite.connect(self.db_path) as db:
                await db.execute("DELETE FROM messages")
                await db.execute("DELETE FROM plans")
                await db.execute("DELETE FROM sessions")
                await db.commit()
            logger.info("SQLite store wiped successfully.")
        except Exception as e:
            logger.error(f"Error cleaning SQLite tables: {e}")
            raise e

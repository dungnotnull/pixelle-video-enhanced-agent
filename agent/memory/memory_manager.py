"""
Memory manager: persistent SQLite storage for generation sessions,
quality reports, benchmark results, LLM cost logs, and knowledge hashes.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, List


DB_SCHEMA = """
CREATE TABLE IF NOT EXISTS generation_sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL UNIQUE,
    prompt TEXT NOT NULL,
    backend_used TEXT,
    output_path TEXT,
    num_frames INTEGER,
    fps INTEGER,
    latency_ms REAL,
    fvd REAL,
    clip_score REAL,
    psnr_db REAL,
    ssim REAL,
    passes_gate INTEGER,
    issues TEXT,
    warnings TEXT,
    generation_params TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS benchmark_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    baseline_metrics TEXT,
    improved_metrics TEXT,
    delta TEXT,
    overall_pass INTEGER,
    narrative TEXT,
    proposals_applied TEXT,
    markdown_path TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS improvement_proposals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    title TEXT,
    rationale TEXT,
    expected_gain TEXT,
    doi TEXT,
    implementation_hint TEXT,
    relevance_score REAL,
    is_cited INTEGER,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS llm_cost_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    provider TEXT NOT NULL,
    model TEXT,
    task TEXT,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    cost_usd REAL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS knowledge_hashes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    paper_hash TEXT NOT NULL UNIQUE,
    title TEXT,
    doi TEXT,
    added_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_sessions_created ON generation_sessions(created_at);
CREATE INDEX IF NOT EXISTS idx_sessions_session_id ON generation_sessions(session_id);
CREATE INDEX IF NOT EXISTS idx_benchmark_session ON benchmark_results(session_id);
CREATE INDEX IF NOT EXISTS idx_cost_provider ON llm_cost_log(provider);
CREATE INDEX IF NOT EXISTS idx_hash_hash ON knowledge_hashes(paper_hash);
"""


class MemoryManager:
    def __init__(self, db_path: str = "data/pixelle_agent.db"):
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _init_db(self):
        with self._lock:
            conn = self._connect()
            conn.executescript(DB_SCHEMA)
            conn.commit()
            conn.close()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.row_factory = sqlite3.Row
        return conn

    # ── Generation sessions ──────────────────────────────────────────────────

    def save_generation_session(
        self,
        session_id: str,
        prompt: str,
        backend_used: str,
        output_path: str,
        generation_result: dict,
        quality_report: dict,
    ) -> None:
        now = datetime.utcnow().isoformat()
        with self._lock:
            conn = self._connect()
            conn.execute(
                """
                INSERT OR REPLACE INTO generation_sessions
                (session_id, prompt, backend_used, output_path, num_frames, fps,
                 latency_ms, fvd, clip_score, psnr_db, ssim, passes_gate,
                 issues, warnings, generation_params, created_at)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    session_id,
                    prompt[:1000],
                    backend_used,
                    output_path,
                    generation_result.get("num_frames"),
                    generation_result.get("fps"),
                    generation_result.get("latency_ms"),
                    quality_report.get("fvd"),
                    quality_report.get("clip_score"),
                    quality_report.get("psnr_db"),
                    quality_report.get("ssim"),
                    int(quality_report.get("passes_gate", False)),
                    json.dumps(quality_report.get("issues", [])),
                    json.dumps(quality_report.get("warnings", [])),
                    json.dumps(generation_result.get("generation_params", {})),
                    now,
                ),
            )
            conn.commit()
            conn.close()

    def get_recent_sessions(self, limit: int = 20) -> List[dict]:
        with self._lock:
            conn = self._connect()
            rows = conn.execute(
                "SELECT * FROM generation_sessions ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            conn.close()
        return [dict(r) for r in rows]

    def get_session(self, session_id: str) -> Optional[dict]:
        with self._lock:
            conn = self._connect()
            row = conn.execute(
                "SELECT * FROM generation_sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            conn.close()
        return dict(row) if row else None

    # ── Benchmark results ────────────────────────────────────────────────────

    def save_benchmark(
        self,
        session_id: str,
        baseline_metrics: dict,
        improved_metrics: dict,
        delta: dict,
        overall_pass: bool,
        narrative: str,
        proposals_applied: list,
        markdown_path: str,
    ) -> None:
        now = datetime.utcnow().isoformat()
        with self._lock:
            conn = self._connect()
            conn.execute(
                """
                INSERT INTO benchmark_results
                (session_id, baseline_metrics, improved_metrics, delta,
                 overall_pass, narrative, proposals_applied, markdown_path, created_at)
                VALUES (?,?,?,?,?,?,?,?,?)
                """,
                (
                    session_id,
                    json.dumps(baseline_metrics),
                    json.dumps(improved_metrics),
                    json.dumps(delta),
                    int(overall_pass),
                    narrative,
                    json.dumps(proposals_applied),
                    markdown_path,
                    now,
                ),
            )
            conn.commit()
            conn.close()

    def get_benchmark_history(self, limit: int = 10) -> List[dict]:
        with self._lock:
            conn = self._connect()
            rows = conn.execute(
                "SELECT * FROM benchmark_results ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            conn.close()
        results = []
        for row in rows:
            d = dict(row)
            for field in ["baseline_metrics", "improved_metrics", "delta", "proposals_applied"]:
                try:
                    d[field] = json.loads(d[field])
                except Exception:
                    d[field] = d[field]
            results.append(d)
        return results

    # ── Improvement proposals ────────────────────────────────────────────────

    def save_proposals(self, session_id: str, proposals: list) -> None:
        now = datetime.utcnow().isoformat()
        with self._lock:
            conn = self._connect()
            for p in proposals:
                conn.execute(
                    """
                    INSERT INTO improvement_proposals
                    (session_id, title, rationale, expected_gain, doi,
                     implementation_hint, relevance_score, is_cited, created_at)
                    VALUES (?,?,?,?,?,?,?,?,?)
                    """,
                    (
                        session_id,
                        p.get("title", ""),
                        p.get("rationale", ""),
                        p.get("expected_gain", ""),
                        p.get("doi", ""),
                        p.get("implementation_hint", ""),
                        p.get("relevance_score", 0.0),
                        int(p.get("is_cited", False)),
                        now,
                    ),
                )
            conn.commit()
            conn.close()

    # ── LLM cost logging ─────────────────────────────────────────────────────

    def log_llm_cost(
        self,
        provider: str,
        model: str,
        task: str,
        prompt_tokens: int,
        completion_tokens: int,
        cost_usd: float,
    ) -> None:
        now = datetime.utcnow().isoformat()
        with self._lock:
            conn = self._connect()
            conn.execute(
                """
                INSERT INTO llm_cost_log
                (provider, model, task, prompt_tokens, completion_tokens, cost_usd, created_at)
                VALUES (?,?,?,?,?,?,?)
                """,
                (provider, model, task, prompt_tokens, completion_tokens, cost_usd, now),
            )
            conn.commit()
            conn.close()

    def get_cost_summary(self, days: int = 30) -> dict:
        since = (datetime.utcnow() - timedelta(days=days)).isoformat()
        with self._lock:
            conn = self._connect()
            rows = conn.execute(
                """
                SELECT provider, model, SUM(cost_usd) as total_cost,
                       SUM(prompt_tokens) as total_prompt_tokens,
                       SUM(completion_tokens) as total_completion_tokens,
                       COUNT(*) as call_count
                FROM llm_cost_log
                WHERE created_at >= ?
                GROUP BY provider, model
                """,
                (since,),
            ).fetchall()
            conn.close()
        return {
            "period_days": days,
            "providers": [dict(r) for r in rows],
            "total_cost_usd": sum(r["total_cost"] for r in rows),
        }

    # ── Knowledge deduplication ──────────────────────────────────────────────

    def is_known_paper(self, doi_or_url: str) -> bool:
        paper_hash = hashlib.sha256(doi_or_url.encode()).hexdigest()
        with self._lock:
            conn = self._connect()
            row = conn.execute(
                "SELECT id FROM knowledge_hashes WHERE paper_hash = ?",
                (paper_hash,),
            ).fetchone()
            conn.close()
        return row is not None

    def mark_paper_known(self, doi_or_url: str, title: str = "") -> None:
        paper_hash = hashlib.sha256(doi_or_url.encode()).hexdigest()
        now = datetime.utcnow().isoformat()
        with self._lock:
            conn = self._connect()
            conn.execute(
                "INSERT OR IGNORE INTO knowledge_hashes (paper_hash, title, doi, added_at) VALUES (?,?,?,?)",
                (paper_hash, title, doi_or_url, now),
            )
            conn.commit()
            conn.close()

    def get_stats(self) -> dict:
        with self._lock:
            conn = self._connect()
            sessions = conn.execute("SELECT COUNT(*) FROM generation_sessions").fetchone()[0]
            benchmarks = conn.execute("SELECT COUNT(*) FROM benchmark_results").fetchone()[0]
            papers = conn.execute("SELECT COUNT(*) FROM knowledge_hashes").fetchone()[0]
            total_cost = conn.execute("SELECT COALESCE(SUM(cost_usd),0) FROM llm_cost_log").fetchone()[0]
            conn.close()
        return {
            "generation_sessions": sessions,
            "benchmark_results": benchmarks,
            "known_papers": papers,
            "total_llm_cost_usd": round(total_cost, 4),
        }

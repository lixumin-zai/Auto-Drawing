"""Persistent async background JobManager for Auto-Draw Agent tasks (aligned with mask-labeling)."""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
from typing import Any, Awaitable, Callable, Literal
import uuid
from pydantic import BaseModel, Field

from .storage import open_database

JobStatus = Literal["queued", "running", "completed", "failed", "cancelled"]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class JobSummary(BaseModel):
    id: str
    mode: str
    workspace_id: str | None = None
    title: str
    status: JobStatus
    progress: float = 0.0
    stage: str = ""
    cost_cny: float = 0.0
    error: str | None = None
    created_at: str
    updated_at: str
    finished_at: str | None = None


class JobDetail(JobSummary):
    config: dict[str, Any] = Field(default_factory=dict)
    events: list[dict[str, Any]] = Field(default_factory=list)
    result: dict[str, Any] | None = None


class JobManager:
    def __init__(self) -> None:
        self._tasks: dict[str, asyncio.Task[Any]] = {}
        self._subscribers: dict[str, list[asyncio.Queue[dict[str, Any] | None]]] = {}

    def create_job(
        self,
        *,
        mode: str,
        title: str,
        workspace_id: str | None = None,
        config: dict[str, Any] | None = None,
    ) -> JobSummary:
        job_id = f"job_{uuid.uuid4().hex[:12]}"
        now = _now_iso()
        with open_database() as db:
            db.execute(
                """
                INSERT INTO jobs (id, mode, workspace_id, title, status, progress, stage, config_json, events_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (job_id, mode, workspace_id, title[:120], "queued", 0.0, "排队中", json.dumps(config or {}), "[]", now, now),
            )
        return JobSummary(
            id=job_id, mode=mode, workspace_id=workspace_id, title=title[:120],
            status="queued", progress=0.0, stage="排队中", created_at=now, updated_at=now,
        )

    def _broadcast(self, job_id: str, event: dict[str, Any] | None) -> None:
        for q in list(self._subscribers.get(job_id, [])):
            q.put_nowait(event)

    def append_event(self, job_id: str, event: dict[str, Any], *, stage: str | None = None, progress: float | None = None, cost_cny: float | None = None) -> None:
        now = _now_iso()
        with open_database() as db:
            row = db.execute("SELECT events_json, stage, progress, cost_cny FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if not row:
                return
            events = json.loads(row["events_json"])
            events.append(event)
            if len(events) > 200:
                events = events[-200:]
            db.execute(
                "UPDATE jobs SET events_json = ?, stage = ?, progress = ?, cost_cny = ?, updated_at = ? WHERE id = ?",
                (
                    json.dumps(events, ensure_ascii=False),
                    stage if stage is not None else row["stage"],
                    progress if progress is not None else row["progress"],
                    cost_cny if cost_cny is not None else row["cost_cny"],
                    now,
                    job_id,
                ),
            )
        self._broadcast(job_id, event)

    def start_job(
        self,
        job_id: str,
        runner: Callable[[Callable[[dict[str, Any]], Awaitable[None]]], Awaitable[dict[str, Any]]],
    ) -> None:
        async def _run() -> None:
            now = _now_iso()
            with open_database() as db:
                db.execute("UPDATE jobs SET status = 'running', stage = '执行中', updated_at = ? WHERE id = ?", (now, job_id))

            async def _emit(ev: dict[str, Any]) -> None:
                self.append_event(
                    job_id,
                    ev,
                    stage=str(ev.get("stage") or ev.get("type") or "running"),
                    progress=ev.get("progress"),
                    cost_cny=ev.get("cumulative_cost"),
                )

            try:
                result = await runner(_emit)
                fin = _now_iso()
                with open_database() as db:
                    db.execute(
                        "UPDATE jobs SET status = 'completed', progress = 1.0, stage = '已完成', result_json = ?, updated_at = ?, finished_at = ? WHERE id = ?",
                        (json.dumps(result, ensure_ascii=False), fin, fin, job_id),
                    )
                self._broadcast(job_id, {"type": "result", "result": result})
            except asyncio.CancelledError:
                fin = _now_iso()
                with open_database() as db:
                    db.execute(
                        "UPDATE jobs SET status = 'cancelled', stage = '已取消', updated_at = ?, finished_at = ? WHERE id = ?",
                        (fin, fin, job_id),
                    )
                self._broadcast(job_id, {"type": "cancelled"})
            except Exception as exc:
                fin = _now_iso()
                with open_database() as db:
                    db.execute(
                        "UPDATE jobs SET status = 'failed', stage = '失败', error = ?, updated_at = ?, finished_at = ? WHERE id = ?",
                        (str(exc), fin, fin, job_id),
                    )
                self._broadcast(job_id, {"type": "error", "message": str(exc)})
            finally:
                self._broadcast(job_id, None)
                self._tasks.pop(job_id, None)

        self._tasks[job_id] = asyncio.create_task(_run())

    def cancel_job(self, job_id: str) -> bool:
        task = self._tasks.get(job_id)
        if task and not task.done():
            task.cancel()
            return True
        return False

    def list_jobs(self, limit: int = 30) -> list[JobSummary]:
        with open_database() as db:
            rows = db.execute("SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
            return [self._row_summary(r) for r in rows]

    def get_job(self, job_id: str) -> JobDetail | None:
        with open_database() as db:
            r = db.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if not r:
                return None
            return JobDetail(
                **self._row_summary(r).model_dump(),
                config=json.loads(r["config_json"] or "{}"),
                events=json.loads(r["events_json"] or "[]"),
                result=json.loads(r["result_json"]) if r["result_json"] else None,
            )

    async def subscribe(self, job_id: str) -> Any:
        q: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        self._subscribers.setdefault(job_id, []).append(q)
        try:
            while True:
                ev = await q.get()
                if ev is None:
                    break
                yield ev
        finally:
            subs = self._subscribers.get(job_id, [])
            if q in subs:
                subs.remove(q)

    def _row_summary(self, r: Any) -> JobSummary:
        return JobSummary(
            id=r["id"],
            mode=r["mode"],
            workspace_id=r["workspace_id"],
            title=r["title"],
            status=r["status"],
            progress=r["progress"],
            stage=r["stage"],
            cost_cny=r["cost_cny"],
            error=r["error"],
            created_at=r["created_at"],
            updated_at=r["updated_at"],
            finished_at=r["finished_at"],
        )


job_manager = JobManager()

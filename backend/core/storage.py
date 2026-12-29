"""Local-first SQLite workspace storage + SHA-256 deduplicated AssetStore (aligned with mask-labeling)."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import sqlite3
from typing import Any, Iterator
import uuid
from PIL import Image
from pydantic import BaseModel

from .image_io import load_image_from_data_url_or_path


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_db_path() -> Path:
    default = Path(__file__).resolve().parents[1] / "data" / "autodraw.sqlite3"
    return Path(os.getenv("AUTODRAW_DATABASE", str(default)))


def get_assets_root() -> Path:
    env_dir = os.getenv("AUTODRAW_ASSETS_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    return get_db_path().parent / "assets"


@contextmanager
def open_database() -> Iterator[sqlite3.Connection]:
    db_path = get_db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS assets (
                id TEXT PRIMARY KEY,
                sha256 TEXT UNIQUE NOT NULL,
                name TEXT NOT NULL,
                mime TEXT NOT NULL,
                width INTEGER NOT NULL,
                height INTEGER NOT NULL,
                size_bytes INTEGER NOT NULL,
                rel_path TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS workspaces (
                id TEXT PRIMARY KEY,
                mode TEXT NOT NULL,
                name TEXT NOT NULL,
                base_asset_id TEXT,
                document_json TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY,
                mode TEXT NOT NULL,
                workspace_id TEXT,
                title TEXT NOT NULL,
                status TEXT NOT NULL,
                progress REAL NOT NULL DEFAULT 0,
                stage TEXT NOT NULL DEFAULT '',
                config_json TEXT NOT NULL DEFAULT '{}',
                events_json TEXT NOT NULL DEFAULT '[]',
                result_json TEXT,
                error TEXT,
                cost_cny REAL NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                finished_at TEXT
            );
            """
        )
        yield conn
        conn.commit()
    finally:
        conn.close()


class AssetRecord(BaseModel):
    id: str
    sha256: str
    name: str
    mime: str
    width: int
    height: int
    size_bytes: int
    url: str
    thumb_url: str
    created_at: str


class AssetStore:
    def save_image_bytes(self, raw_bytes: bytes, name: str = "upload.png", mime: str = "image/png") -> AssetRecord:
        sha = hashlib.sha256(raw_bytes).hexdigest()
        with open_database() as db:
            existing = db.execute("SELECT * FROM assets WHERE sha256 = ?", (sha,)).fetchone()
            if existing:
                return self._row_to_record(existing)

            img = Image.open(io.BytesIO(raw_bytes))
            w, h = img.size
            asset_id = f"as_{uuid.uuid4().hex[:12]}"
            ext = ".jpg" if "jpeg" in mime or "jpg" in mime else ".png"
            rel_path = f"{sha[:2]}/{sha}{ext}"
            full_path = get_assets_root() / rel_path
            full_path.parent.mkdir(parents=True, exist_ok=True)
            full_path.write_bytes(raw_bytes)
            now = _now_iso()
            db.execute(
                """
                INSERT INTO assets (id, sha256, name, mime, width, height, size_bytes, rel_path, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (asset_id, sha, name, mime, w, h, len(raw_bytes), rel_path, now),
            )
            return AssetRecord(
                id=asset_id,
                sha256=sha,
                name=name,
                mime=mime,
                width=w,
                height=h,
                size_bytes=len(raw_bytes),
                url=f"/api/assets/{asset_id}",
                thumb_url=f"/api/assets/{asset_id}/thumb",
                created_at=now,
            )

    def save_data_url(self, data_url: str, name: str = "image.png") -> AssetRecord:
        img = load_image_from_data_url_or_path(data_url)
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="PNG")
        return self.save_image_bytes(buf.getvalue(), name=name, mime="image/png")

    def get_asset_path(self, asset_id: str) -> tuple[Path, str] | None:
        with open_database() as db:
            row = db.execute("SELECT rel_path, mime FROM assets WHERE id = ?", (asset_id,)).fetchone()
            if not row:
                return None
            p = get_assets_root() / row["rel_path"]
            if not p.is_file():
                return None
            return p, row["mime"]

    def load_pil_image(self, asset_id: str) -> Image.Image | None:
        info = self.get_asset_path(asset_id)
        if not info:
            return None
        return Image.open(info[0]).convert("RGB")

    def _row_to_record(self, row: sqlite3.Row) -> AssetRecord:
        aid = row["id"]
        return AssetRecord(
            id=aid,
            sha256=row["sha256"],
            name=row["name"],
            mime=row["mime"],
            width=row["width"],
            height=row["height"],
            size_bytes=row["size_bytes"],
            url=f"/api/assets/{aid}",
            thumb_url=f"/api/assets/{aid}/thumb",
            created_at=row["created_at"],
        )


class WorkspaceStore:
    def list_workspaces(self) -> list[dict[str, Any]]:
        with open_database() as db:
            rows = db.execute(
                "SELECT id, mode, name, base_asset_id, document_json, updated_at, created_at FROM workspaces ORDER BY updated_at DESC"
            ).fetchall()
            out = []
            for r in rows:
                doc = json.loads(r["document_json"])
                out.append({
                    "id": r["id"],
                    "mode": r["mode"],
                    "name": r["name"],
                    "base_asset_id": r["base_asset_id"],
                    "layer_count": len(doc.get("layers", [])),
                    "query_count": len(doc.get("queries", [])),
                    "updated_at": r["updated_at"],
                    "created_at": r["created_at"],
                })
            return out

    def get_workspace(self, workspace_id: str) -> dict[str, Any] | None:
        with open_database() as db:
            r = db.execute("SELECT * FROM workspaces WHERE id = ?", (workspace_id,)).fetchone()
            if not r:
                return None
            return {
                "id": r["id"],
                "mode": r["mode"],
                "name": r["name"],
                "base_asset_id": r["base_asset_id"],
                "document": json.loads(r["document_json"]),
                "updated_at": r["updated_at"],
                "created_at": r["created_at"],
            }

    def save_workspace(
        self,
        *,
        workspace_id: str | None,
        mode: str,
        name: str,
        document: dict[str, Any],
        base_asset_id: str | None = None,
    ) -> dict[str, Any]:
        wid = workspace_id or f"ws_{uuid.uuid4().hex[:10]}"
        now = _now_iso()
        doc_str = json.dumps(document, ensure_ascii=False)
        with open_database() as db:
            existing = db.execute("SELECT created_at FROM workspaces WHERE id = ?", (wid,)).fetchone()
            created = existing["created_at"] if existing else now
            db.execute(
                """
                INSERT INTO workspaces (id, mode, name, base_asset_id, document_json, updated_at, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    mode=excluded.mode,
                    name=excluded.name,
                    base_asset_id=excluded.base_asset_id,
                    document_json=excluded.document_json,
                    updated_at=excluded.updated_at
                """,
                (wid, mode, name, base_asset_id, doc_str, now, created),
            )
        return {
            "id": wid,
            "mode": mode,
            "name": name,
            "base_asset_id": base_asset_id,
            "document": document,
            "updated_at": now,
            "created_at": created,
        }

    def delete_workspace(self, workspace_id: str) -> bool:
        with open_database() as db:
            cur = db.execute("DELETE FROM workspaces WHERE id = ?", (workspace_id,))
            return cur.rowcount > 0


asset_store = AssetStore()
workspace_store = WorkspaceStore()

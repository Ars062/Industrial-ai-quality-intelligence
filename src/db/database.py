from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Mapping

from src.vision.patchcore_service import PROJECT_ROOT, RESULTS_ROOT

DB_PATH = RESULTS_ROOT / "industrial_ai.db"
DB_PATH_ENV = "INDUSTRIAL_AI_DB_PATH"
SCHEMA_VERSION = 2

TABLE_SQL: dict[str, str] = {
    "inspections": """
CREATE TABLE inspections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    image_path TEXT NOT NULL,
    pred_score REAL NOT NULL,
    pred_label INTEGER NOT NULL,
    anomaly_map TEXT NOT NULL,
    overlay TEXT NOT NULL,
    device TEXT
)
""".strip(),
    "rfqs": """
CREATE TABLE rfqs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    source_file TEXT,
    rfq_number TEXT,
    buyer TEXT,
    supplier TEXT,
    part_number TEXT,
    part_name TEXT,
    quantity INTEGER,
    currency TEXT,
    payload TEXT NOT NULL
)
""".strip(),
    "rfq_registry": """
CREATE TABLE rfq_registry (
    rfq_key TEXT PRIMARY KEY,
    rfq_id INTEGER NOT NULL REFERENCES rfqs(id)
)
""".strip(),
    "cad_analyses": """
CREATE TABLE cad_analyses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    source_file TEXT,
    validation_status TEXT,
    geometry_valid INTEGER,
    bbox_x_mm REAL,
    bbox_y_mm REAL,
    bbox_z_mm REAL,
    volume_mm3 REAL,
    surface_area_mm2 REAL,
    solid_count INTEGER,
    face_count INTEGER,
    edge_count INTEGER,
    payload TEXT NOT NULL
)
""".strip(),
}

INDEX_SQL: dict[str, str] = {
    "idx_inspections_created_at": """
CREATE INDEX idx_inspections_created_at ON inspections(created_at DESC, id DESC)
""".strip(),
    "idx_rfqs_created_at": """
CREATE INDEX idx_rfqs_created_at ON rfqs(created_at DESC, id DESC)
""".strip(),
    "idx_rfqs_rfq_number": """
CREATE INDEX idx_rfqs_rfq_number ON rfqs(rfq_number)
""".strip(),
    "idx_rfq_registry_rfq_id": """
CREATE INDEX idx_rfq_registry_rfq_id ON rfq_registry(rfq_id)
""".strip(),
    "idx_cad_analyses_created_at": """
CREATE INDEX idx_cad_analyses_created_at ON cad_analyses(created_at DESC, id DESC)
""".strip(),
}

TRIGGER_SQL: dict[str, str] = {
    "rfqs_reject_duplicate_key": """
CREATE TRIGGER rfqs_reject_duplicate_key
BEFORE INSERT ON rfqs
WHEN NEW.rfq_number IS NOT NULL AND TRIM(NEW.rfq_number) <> ''
BEGIN
    SELECT RAISE(ABORT, 'duplicate RFQ number')
    WHERE EXISTS (
        SELECT 1 FROM rfq_registry
        WHERE rfq_key = UPPER(TRIM(NEW.rfq_number))
    );
END
""".strip(),
    "rfqs_register_key": """
CREATE TRIGGER rfqs_register_key
AFTER INSERT ON rfqs
WHEN NEW.rfq_number IS NOT NULL AND TRIM(NEW.rfq_number) <> ''
BEGIN
    INSERT INTO rfq_registry(rfq_key, rfq_id)
    VALUES (UPPER(TRIM(NEW.rfq_number)), NEW.id);
END
""".strip(),
}


class DuplicateRFQError(ValueError):
    def __init__(self, rfq_number: str, existing_id: int) -> None:
        self.rfq_number = rfq_number
        self.existing_id = existing_id
        super().__init__(
            f"RFQ '{rfq_number}' already exists as id {existing_id}; duplicate RFQ numbers are not allowed."
        )


def _normalize_sql(sql: str) -> str:
    return " ".join(sql.strip().rstrip(";").split()).casefold()


def _with_if_not_exists(sql: str) -> str:
    prefix, kind, remainder = sql.split(None, 2)
    return f"{prefix} {kind} IF NOT EXISTS {remainder}"


def _object_sql(connection: sqlite3.Connection, object_type: str, name: str) -> str | None:
    row = connection.execute(
        "SELECT sql FROM sqlite_master WHERE type = ? AND name = ?",
        (object_type, name),
    ).fetchone()
    return row["sql"] if row is not None else None


def _table_exists(connection: sqlite3.Connection, name: str) -> bool:
    return _object_sql(connection, "table", name) is not None


def _user_version(connection: sqlite3.Connection) -> int:
    return int(connection.execute("PRAGMA user_version").fetchone()[0])


def _set_user_version(connection: sqlite3.Connection, version: int) -> None:
    if version < 0 or version > 2_147_483_647:
        raise ValueError(f"Invalid SQLite user_version: {version}")
    connection.execute(f"PRAGMA user_version = {int(version)}")


def _ensure_table(connection: sqlite3.Connection, name: str, desired_sql: str) -> None:
    existing_sql = _object_sql(connection, "table", name)
    if existing_sql is None:
        connection.execute(_with_if_not_exists(desired_sql))
        return
    if _normalize_sql(existing_sql) != _normalize_sql(desired_sql):
        raise RuntimeError(f"Existing table {name} has an unexpected schema; migration refused.")


def _ensure_replaceable(connection: sqlite3.Connection, object_type: str, name: str, desired_sql: str) -> None:
    existing_sql = _object_sql(connection, object_type, name)
    if existing_sql is None:
        connection.execute(_with_if_not_exists(desired_sql))
        return
    if _normalize_sql(existing_sql) != _normalize_sql(desired_sql):
        connection.execute(f"DROP {object_type.upper()} \"{name}\"")
        connection.execute(desired_sql)


def _backfill_rfq_registry(connection: sqlite3.Connection) -> None:
    connection.execute(
        """
        INSERT INTO rfq_registry(rfq_key, rfq_id)
        SELECT UPPER(TRIM(rfq_number)), MIN(id)
        FROM rfqs
        WHERE rfq_number IS NOT NULL AND TRIM(rfq_number) <> ''
        GROUP BY UPPER(TRIM(rfq_number))
        ON CONFLICT(rfq_key) DO UPDATE SET rfq_id = excluded.rfq_id
        WHERE rfq_registry.rfq_id <> excluded.rfq_id
        """
    )


def _migrate(connection: sqlite3.Connection) -> None:
    current_version = _user_version(connection)
    if current_version > SCHEMA_VERSION:
        raise RuntimeError(
            f"Database user_version {current_version} is newer than supported version {SCHEMA_VERSION}."
        )

    for name, sql in TABLE_SQL.items():
        _ensure_table(connection, name, sql)
    _backfill_rfq_registry(connection)
    for name, sql in INDEX_SQL.items():
        _ensure_replaceable(connection, "index", name, sql)
    for name, sql in TRIGGER_SQL.items():
        _ensure_replaceable(connection, "trigger", name, sql)

    for name in TABLE_SQL:
        if not _table_exists(connection, name):
            raise RuntimeError(f"Migration failed: table {name} is missing.")
    for name in INDEX_SQL:
        if _object_sql(connection, "index", name) is None:
            raise RuntimeError(f"Migration failed: index {name} is missing.")
    for name in TRIGGER_SQL:
        if _object_sql(connection, "trigger", name) is None:
            raise RuntimeError(f"Migration failed: trigger {name} is missing.")
    if _user_version(connection) != SCHEMA_VERSION:
        _set_user_version(connection, SCHEMA_VERSION)


def resolve_db_path(path: str | Path | None = None) -> Path:
    if path is None:
        env_path = os.getenv(DB_PATH_ENV, "").strip()
        path = env_path if env_path else DB_PATH
    candidate = Path(path).expanduser()
    return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate


def _connect(db_path: str | Path | None = None) -> sqlite3.Connection:
    connection = sqlite3.connect(resolve_db_path(db_path), timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA busy_timeout = 30000")
    return connection


@contextmanager
def _connection(db_path: str | Path | None = None) -> Iterator[sqlite3.Connection]:
    connection = _connect(db_path)
    try:
        yield connection
    except BaseException:
        connection.rollback()
        raise
    else:
        connection.commit()
    finally:
        connection.close()


def init_db(db_path: str | Path | None = None) -> Path:
    target = resolve_db_path(db_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with _connection(target) as connection:
        _migrate(connection)
    return target


def _rfq_key(value: Any) -> str | None:
    if value is None:
        return None
    key = str(value).strip().upper()
    return key or None


def _rfq_display(value: Any) -> str:
    return str(value).strip() if value is not None else ""


def insert_inspection(
    *,
    image_path: str,
    pred_score: float,
    pred_label: int,
    anomaly_map: str,
    overlay: str,
    device: str | None = None,
    db_path: str | Path | None = None,
) -> int:
    target = init_db(db_path)
    with _connection(target) as connection:
        cursor = connection.execute(
            """
            INSERT INTO inspections
                (image_path, pred_score, pred_label, anomaly_map, overlay, device)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (image_path, pred_score, pred_label, anomaly_map, overlay, device),
        )
        return int(cursor.lastrowid or 0)


def insert_rfq(*, source_file: str, record: Mapping[str, Any], db_path: str | Path | None = None) -> int:
    target = init_db(db_path)
    payload = json.dumps(dict(record), sort_keys=True)
    rfq_number = record.get("rfq_number")
    key = _rfq_key(rfq_number)
    fields = (
        source_file,
        rfq_number,
        record.get("buyer"),
        record.get("supplier"),
        record.get("part_number"),
        record.get("part_name"),
        record.get("quantity"),
        record.get("currency"),
        payload,
    )
    with _connection(target) as connection:
        connection.execute("BEGIN IMMEDIATE")
        if key is not None:
            existing = connection.execute(
                "SELECT rfq_id FROM rfq_registry WHERE rfq_key = ?",
                (key,),
            ).fetchone()
            if existing is not None:
                raise DuplicateRFQError(_rfq_display(rfq_number), int(existing["rfq_id"]))
        try:
            cursor = connection.execute(
                """
                INSERT INTO rfqs
                    (source_file, rfq_number, buyer, supplier, part_number, part_name, quantity, currency, payload)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                fields,
            )
        except sqlite3.IntegrityError as exc:
            message = str(exc).casefold()
            if key is not None and ("duplicate rfq" in message or "rfq_registry.rfq_key" in message):
                existing = connection.execute(
                    "SELECT rfq_id FROM rfq_registry WHERE rfq_key = ?",
                    (key,),
                ).fetchone()
                if existing is not None:
                    raise DuplicateRFQError(_rfq_display(rfq_number), int(existing["rfq_id"])) from exc
            raise
        return int(cursor.lastrowid or 0)


def insert_rfq_new_id(*, source_file: str, record: Mapping[str, Any], db_path: str | Path | None = None) -> int:
    target = init_db(db_path)
    payload = json.dumps(dict(record), sort_keys=True)
    rfq_number = record.get("rfq_number")
    key = _rfq_key(rfq_number)
    fields = (
        source_file,
        rfq_number,
        record.get("buyer"),
        record.get("supplier"),
        record.get("part_number"),
        record.get("part_name"),
        record.get("quantity"),
        record.get("currency"),
        payload,
    )
    with _connection(target) as connection:
        connection.execute("BEGIN IMMEDIATE")
        if key is not None:
            connection.execute("DELETE FROM rfq_registry WHERE rfq_key = ?", (key,))
        cursor = connection.execute(
            """
            INSERT INTO rfqs
                (source_file, rfq_number, buyer, supplier, part_number, part_name, quantity, currency, payload)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            fields,
        )
        return int(cursor.lastrowid or 0)


def list_inspections(*, limit: int = 50, db_path: str | Path | None = None) -> list[dict[str, Any]]:
    target = init_db(db_path)
    with _connection(target) as connection:
        rows = connection.execute(
            "SELECT * FROM inspections ORDER BY id DESC LIMIT ?",
            (max(1, min(int(limit), 500)),),
        ).fetchall()
    return [dict(row) for row in rows]


def list_rfqs(*, limit: int = 50, db_path: str | Path | None = None) -> list[dict[str, Any]]:
    target = init_db(db_path)
    with _connection(target) as connection:
        rows = connection.execute(
            "SELECT * FROM rfqs ORDER BY id DESC LIMIT ?",
            (max(1, min(int(limit), 500)),),
        ).fetchall()
    rows = [dict(row) for row in rows]
    for row in rows:
        payload = row.pop("payload", None)
        row["data"] = json.loads(payload) if payload else {}
    return rows


def insert_cad_analysis(
    *,
    source_file: str,
    result: Mapping[str, Any],
    db_path: str | Path | None = None,
) -> int:
    target = init_db(db_path)
    measured = result.get("measured_geometry", {})
    counts = measured.get("counts", {})
    dimensions = measured.get("bbox_dimensions_mm", {})
    payload = json.dumps(dict(result), sort_keys=True)
    fields = (
        source_file,
        result.get("dimensional_validation", {}).get("status"),
        int(bool(measured.get("geometry_valid"))),
        dimensions.get("x_mm"),
        dimensions.get("y_mm"),
        dimensions.get("z_mm"),
        measured.get("volume_mm3"),
        measured.get("surface_area_mm2"),
        counts.get("solids"),
        counts.get("faces"),
        counts.get("edges"),
        payload,
    )
    with _connection(target) as connection:
        cursor = connection.execute(
            """
            INSERT INTO cad_analyses
                (source_file, validation_status, geometry_valid, bbox_x_mm, bbox_y_mm, bbox_z_mm,
                 volume_mm3, surface_area_mm2, solid_count, face_count, edge_count, payload)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            fields,
        )
        return int(cursor.lastrowid or 0)


def list_cad_analyses(*, limit: int = 50, db_path: str | Path | None = None) -> list[dict[str, Any]]:
    target = init_db(db_path)
    with _connection(target) as connection:
        rows = connection.execute(
            "SELECT * FROM cad_analyses ORDER BY id DESC LIMIT ?",
            (max(1, min(int(limit), 500)),),
        ).fetchall()
    rows = [dict(row) for row in rows]
    for row in rows:
        payload = row.pop("payload", None)
        row["data"] = json.loads(payload) if payload else {}
    return rows

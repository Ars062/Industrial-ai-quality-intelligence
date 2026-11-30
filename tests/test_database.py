from __future__ import annotations

import json
import os
import sqlite3
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient

from src.api.main import app
from src.db import database
from src.db.database import DuplicateRFQError
from src.llm.rfq_schema import RFQExtraction


def rfq_record(number: str, marker: str) -> dict[str, object]:
    return {
        "rfq_number": number,
        "buyer": "Acme Manufacturing",
        "supplier": "Precision Components Ltd",
        "part_number": "MN-6-SS",
        "part_name": "M6 Stainless Steel Nut",
        "quantity": 500,
        "currency": "USD",
        "marker": marker,
    }


class DatabasePathTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_custom_path_env_and_explicit_argument_are_used(self) -> None:
        default_db = self.root / "default.db"
        env_db = self.root / "env.db"
        explicit_db = self.root / "nested" / "explicit.db"

        with (
            patch.object(database, "DB_PATH", default_db),
            patch.dict(os.environ, {database.DB_PATH_ENV: str(env_db)}, clear=False),
        ):
            self.assertEqual(database.resolve_db_path(), env_db)
            self.assertEqual(database.resolve_db_path(explicit_db), explicit_db)

            env_result = database.init_db()
            self.assertEqual(env_result, env_db)
            self.assertTrue(env_db.is_file())

            explicit_result = database.init_db(explicit_db)
            self.assertEqual(explicit_result, explicit_db)
            self.assertTrue(explicit_db.is_file())
            self.assertFalse(default_db.exists())

    def test_connections_are_closed_after_every_operation(self) -> None:
        custom_db = self.root / "closed.db"
        created: list[sqlite3.Connection] = []
        real_connect = sqlite3.connect

        def spy_connect(*args: object, **kwargs: object) -> sqlite3.Connection:
            connection = real_connect(*args, **kwargs)
            created.append(connection)
            return connection

        with patch.object(database.sqlite3, "connect", side_effect=spy_connect):
            database.init_db(custom_db)
            database.insert_rfq(source_file="rfq.pdf", record=rfq_record("RFQ-1", "first"), db_path=custom_db)
            rows = database.list_rfqs(db_path=custom_db)

        self.assertEqual(len(rows), 1)
        self.assertGreater(len(created), 0)
        for connection in created:
            with self.assertRaises(sqlite3.ProgrammingError):
                connection.execute("SELECT 1")

    def test_connection_rolls_back_on_exception_and_closes(self) -> None:
        custom_db = self.root / "rollback.db"
        database.init_db(custom_db)
        created: list[sqlite3.Connection] = []
        real_connect = sqlite3.connect

        def spy_connect(*args: object, **kwargs: object) -> sqlite3.Connection:
            connection = real_connect(*args, **kwargs)
            created.append(connection)
            return connection

        with patch.object(database.sqlite3, "connect", side_effect=spy_connect):
            with self.assertRaises(RuntimeError):
                with database._connection(custom_db) as connection:
                    connection.execute(
                        """
                        INSERT INTO inspections
                            (image_path, pred_score, pred_label, anomaly_map, overlay, device)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        ("rollback.png", 0.5, 1, "map.png", "overlay.png", "cpu"),
                    )
                    raise RuntimeError("force rollback")

        with sqlite3.connect(custom_db) as connection:
            count = connection.execute("SELECT COUNT(*) FROM inspections").fetchone()[0]
        self.assertEqual(count, 0)
        self.assertGreater(len(created), 0)
        for connection in created:
            with self.assertRaises(sqlite3.ProgrammingError):
                connection.execute("SELECT 1")

    def test_newer_user_version_is_not_downgraded(self) -> None:
        custom_db = self.root / "newer.db"
        database.init_db(custom_db)
        with sqlite3.connect(custom_db) as connection:
            connection.execute("PRAGMA user_version = 99")

        with self.assertRaises(RuntimeError):
            database.init_db(custom_db)

        with sqlite3.connect(custom_db) as connection:
            self.assertEqual(connection.execute("PRAGMA user_version").fetchone()[0], 99)


class RFQDuplicateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "rfqs.db"

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_duplicate_is_rejected_case_insensitively_without_overwrite(self) -> None:
        record = rfq_record("RFQ-2049", "original")
        first_id = database.insert_rfq(source_file="rfq.pdf", record=record, db_path=self.db_path)

        variants = ("RFQ-2049", "  rfq-2049  ", "rfq-2049")
        for number in variants:
            with self.assertRaises(DuplicateRFQError) as context:
                database.insert_rfq(
                    source_file="rfq.pdf",
                    record=rfq_record(number, "duplicate"),
                    db_path=self.db_path,
                )
            self.assertEqual(context.exception.existing_id, first_id)

        rows = database.list_rfqs(limit=500, db_path=self.db_path)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["id"], first_id)
        self.assertEqual(rows[0]["data"]["marker"], "original")

        with sqlite3.connect(self.db_path) as connection:
            registry = connection.execute("SELECT rfq_key, rfq_id FROM rfq_registry").fetchall()
            user_version = connection.execute("PRAGMA user_version").fetchone()[0]
            foreign_keys_setting = connection.execute("PRAGMA foreign_keys").fetchone()[0]
        self.assertEqual(registry, [("RFQ-2049", first_id)])
        self.assertEqual(user_version, database.SCHEMA_VERSION)
        self.assertEqual(foreign_keys_setting, 0)

    def test_force_new_id_preserves_old_rows_and_allows_repeated_numbers(self) -> None:
        record = rfq_record("RFQ-2049", "original")
        first_id = database.insert_rfq(source_file="rfq.pdf", record=record, db_path=self.db_path)
        second_id = database.insert_rfq_new_id(
            source_file="rfq.pdf",
            record=rfq_record("  rfq-2049  ", "second"),
            db_path=self.db_path,
        )
        third_id = database.insert_rfq_new_id(
            source_file="rfq.pdf",
            record=rfq_record("RFQ-2049", "third"),
            db_path=self.db_path,
        )

        rows = database.list_rfqs(limit=500, db_path=self.db_path)
        self.assertEqual([row["id"] for row in rows], [third_id, second_id, first_id])
        self.assertEqual([row["data"]["marker"] for row in rows], ["third", "second", "original"])

        with sqlite3.connect(self.db_path) as connection:
            registry = connection.execute("SELECT rfq_key, rfq_id FROM rfq_registry").fetchall()
        self.assertEqual(registry, [("RFQ-2049", first_id)])

    def test_legacy_duplicates_are_preserved_with_earliest_canonical_id(self) -> None:
        legacy_rows: list[tuple[int, str]] = []
        with sqlite3.connect(self.db_path) as connection:
            connection.execute(database.TABLE_SQL["inspections"])
            connection.execute(database.TABLE_SQL["rfqs"])
            for index in range(14):
                record = rfq_record("RFQ-2049", f"legacy-{index}")
                payload = json.dumps(record, sort_keys=True)
                cursor = connection.execute(
                    """
                    INSERT INTO rfqs
                        (source_file, rfq_number, buyer, supplier, part_number, part_name, quantity, currency, payload)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        f"legacy-{index}.pdf",
                        record["rfq_number"],
                        record["buyer"],
                        record["supplier"],
                        record["part_number"],
                        record["part_name"],
                        record["quantity"],
                        record["currency"],
                        payload,
                    ),
                )
                legacy_rows.append((int(cursor.lastrowid), payload))
        expected_rows = sorted(legacy_rows)

        result = database.init_db(self.db_path)
        self.assertEqual(result, self.db_path)

        with sqlite3.connect(self.db_path) as connection:
            after_rows = sorted(
                connection.execute("SELECT id, payload FROM rfqs ORDER BY id").fetchall()
            )
            registry = connection.execute("SELECT rfq_key, rfq_id FROM rfq_registry").fetchall()
            indexes = {
                row[0]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'index' AND name NOT LIKE 'sqlite_%'"
                )
            }
            triggers = {
                row[0]
                for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'trigger'")
            }
            user_version = connection.execute("PRAGMA user_version").fetchone()[0]
            schema_version = connection.execute("PRAGMA schema_version").fetchone()[0]

        self.assertEqual(after_rows, expected_rows)
        self.assertEqual(registry, [("RFQ-2049", 1)])
        self.assertTrue(set(database.INDEX_SQL).issubset(indexes))
        self.assertTrue(set(database.TRIGGER_SQL).issubset(triggers))
        self.assertEqual(user_version, database.SCHEMA_VERSION)
        self.assertNotEqual(user_version, schema_version)

        with self.assertRaises(DuplicateRFQError):
            database.insert_rfq(
                source_file="new.pdf",
                record=rfq_record("RFQ-2049", "new"),
                db_path=self.db_path,
            )

        with sqlite3.connect(self.db_path) as connection:
            final_count = connection.execute("SELECT COUNT(*) FROM rfqs").fetchone()[0]
            final_rows = sorted(
                connection.execute("SELECT id, payload FROM rfqs ORDER BY id").fetchall()
            )
        self.assertEqual(final_count, 14)
        self.assertEqual(final_rows, expected_rows)


    def test_concurrent_duplicates_have_exactly_one_winner(self) -> None:
        database.init_db(self.db_path)
        barrier = threading.Barrier(2)

        def attempt(marker: str) -> int:
            barrier.wait()
            return database.insert_rfq(
                source_file=f"{marker}.pdf",
                record=rfq_record("RFQ-CONCURRENT", marker),
                db_path=self.db_path,
            )

        def fake_init_db(db_path: str | Path | None = None) -> Path:
            return Path(db_path) if db_path is not None else self.db_path

        successes: list[int] = []
        failures: list[BaseException] = []
        with patch.object(database, "init_db", side_effect=fake_init_db):
            with ThreadPoolExecutor(max_workers=2) as executor:
                futures = [executor.submit(attempt, "first"), executor.submit(attempt, "second")]
                for future in futures:
                    try:
                        successes.append(future.result(timeout=30))
                    except BaseException as exc:
                        failures.append(exc)

        self.assertEqual(len(successes), 1)
        self.assertEqual(len(failures), 1)
        self.assertIsInstance(failures[0], DuplicateRFQError)
        with sqlite3.connect(self.db_path) as connection:
            rfq_count = connection.execute("SELECT COUNT(*) FROM rfqs").fetchone()[0]
            registry_count = connection.execute("SELECT COUNT(*) FROM rfq_registry").fetchone()[0]
        self.assertEqual(rfq_count, 1)
        self.assertEqual(registry_count, 1)


class RFQDuplicateAPITests(unittest.TestCase):
    def test_duplicate_rfq_returns_http_409(self) -> None:
        record = RFQExtraction(rfq_number="RFQ-DUP-TEST", quantity=1, currency="USD")
        with (
            patch("src.api.main.parse_rfq_pdf", return_value=record),
            patch("src.api.main._save_upload", return_value=Path("tests/fixtures/rfq_sample.pdf")),
            patch("src.api.main.insert_rfq", side_effect=DuplicateRFQError("RFQ-DUP-TEST", 42)),
        ):
            response = TestClient(app).post(
                "/rfq/parse",
                files={"file": ("rfq_sample.pdf", b"%PDF-1.4 smoke", "application/pdf")},
            )

        self.assertEqual(response.status_code, 409)
        detail = response.json()["detail"]
        self.assertIn("RFQ-DUP-TEST", detail)
        self.assertIn("42", detail)

    def test_force_new_returns_new_id_without_duplicate_error(self) -> None:
        record = RFQExtraction(rfq_number="RFQ-FORCE-NEW", quantity=1, currency="USD")
        with (
            patch("src.api.main.parse_rfq_pdf", return_value=record),
            patch("src.api.main._save_upload", return_value=Path("tests/fixtures/rfq_sample.pdf")),
            patch("src.api.main.insert_rfq", side_effect=AssertionError("should not be used")),
            patch("src.api.main.insert_rfq_new_id", return_value=99) as insert_new,
        ):
            response = TestClient(app).post(
                "/rfq/parse",
                data={"force_new": "true"},
                files={"file": ("rfq_sample.pdf", b"%PDF-1.4 smoke", "application/pdf")},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["id"], 99)
        insert_new.assert_called_once()


if __name__ == "__main__":
    unittest.main()

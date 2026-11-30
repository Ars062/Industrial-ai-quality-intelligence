from __future__ import annotations

import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.db import database


def cad_result(status: str, marker: str) -> dict[str, object]:
    return {
        "source_file": f"results/uploads/cad/{marker}.step",
        "measured_geometry": {
            "format": "step",
            "bbox_dimensions_mm": {"x_mm": 10.0, "y_mm": 20.0, "z_mm": 30.0},
            "volume_mm3": 6000.0,
            "surface_area_mm2": 2200.0,
            "counts": {"solids": 1, "faces": 6, "edges": 24},
            "geometry_valid": True,
        },
        "dimensional_validation": {"status": status, "failed_dimensions": []},
        "marker": marker,
    }


class CADDatabaseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "cad.db"

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_cad_records_are_persisted_and_listed(self) -> None:
        result = cad_result("pass", "first")
        record_id = database.insert_cad_analysis(
            source_file=result["source_file"], result=result, db_path=self.db_path
        )
        self.assertGreater(record_id, 0)
        rows = database.list_cad_analyses(db_path=self.db_path)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["id"], record_id)
        self.assertEqual(rows[0]["validation_status"], "pass")
        self.assertEqual(rows[0]["data"]["marker"], "first")
        self.assertEqual(rows[0]["data"]["measured_geometry"]["volume_mm3"], 6000.0)

    def test_schema_upgrade_preserves_existing_records(self) -> None:
        with sqlite3.connect(self.db_path) as connection:
            connection.execute(database.TABLE_SQL["inspections"])
            connection.execute(
                """
                INSERT INTO inspections
                    (image_path, pred_score, pred_label, anomaly_map, overlay, device)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                ("legacy.png", 0.5, 1, "map.png", "overlay.png", "cuda"),
            )
            connection.execute("PRAGMA user_version = 1")

        database.init_db(self.db_path)
        database.insert_cad_analysis(
            source_file="results/uploads/cad/migration.step",
            result=cad_result("fail", "migration"),
            db_path=self.db_path,
        )

        with sqlite3.connect(self.db_path) as connection:
            inspection_count = connection.execute("SELECT COUNT(*) FROM inspections").fetchone()[0]
            cad_count = connection.execute("SELECT COUNT(*) FROM cad_analyses").fetchone()[0]
            user_version = connection.execute("PRAGMA user_version").fetchone()[0]
            table_names = {
                row[0]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                ).fetchall()
            }

        self.assertEqual(inspection_count, 1)
        self.assertEqual(cad_count, 1)
        self.assertEqual(user_version, 2)
        self.assertIn("cad_analyses", table_names)


if __name__ == "__main__":
    unittest.main()

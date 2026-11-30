from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
from OCP.gp import gp_Pnt
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

from src.cad.geometry import CADGeometryError, analyze_step
from src.cad.validation import validate_dimensions

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "sample_box.step"


def _write_face_only_step(path: Path) -> None:
    polygon = BRepBuilderAPI_MakePolygon(
        gp_Pnt(0, 0, 0),
        gp_Pnt(10, 0, 0),
        gp_Pnt(10, 20, 0),
        gp_Pnt(0, 20, 0),
        True,
    )
    face = BRepBuilderAPI_MakeFace(polygon.Wire()).Shape()
    writer = STEPControl_Writer()
    writer.Transfer(face, STEPControl_AsIs)
    writer.Write(str(path))


class CADGeometryTests(unittest.TestCase):
    def test_valid_step_geometry_is_measured(self) -> None:
        result = analyze_step(FIXTURE)
        dimensions = result["bbox_dimensions_mm"]
        self.assertAlmostEqual(dimensions["x_mm"], 10.0, places=5)
        self.assertAlmostEqual(dimensions["y_mm"], 20.0, places=5)
        self.assertAlmostEqual(dimensions["z_mm"], 30.0, places=5)
        self.assertAlmostEqual(result["volume_mm3"], 6000.0, places=5)
        self.assertAlmostEqual(result["surface_area_mm2"], 2200.0, places=5)
        self.assertEqual(result["counts"]["solids"], 1)
        self.assertEqual(result["counts"]["faces"], 6)
        self.assertEqual(result["counts"]["edges"], 24)
        self.assertTrue(result["geometry_valid"])

    def test_invalid_file_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "bad.step"
            path.write_bytes(b"not a STEP file")
            with self.assertRaises(CADGeometryError):
                analyze_step(path)

    def test_missing_solid_geometry_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "face.step"
            _write_face_only_step(path)
            with self.assertRaisesRegex(CADGeometryError, "no solid geometry"):
                analyze_step(path)


class CADValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.geometry = {
            "bbox_dimensions_mm": {"x_mm": 10.0, "y_mm": 20.0, "z_mm": 30.0}
        }

    def test_dimensions_within_tolerance_pass(self) -> None:
        result = validate_dimensions(
            self.geometry,
            {"x": 10.0, "y": 20.0, "z": 30.0},
            {"x": 0.1, "y": 0.1, "z": 0.1},
        )
        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["failed_dimensions"], [])

    def test_dimensions_outside_tolerance_fail(self) -> None:
        result = validate_dimensions(
            self.geometry,
            {"x": 11.0, "y": 20.0},
            {"x": 0.5, "y": 0.1},
        )
        self.assertEqual(result["status"], "fail")
        self.assertEqual(result["failed_dimensions"], ["x"])
        self.assertEqual(result["specification_source"], "user_input")
        self.assertEqual(result["measured_source"], "cad_geometry")

    def test_absent_specification_is_not_requested(self) -> None:
        result = validate_dimensions(self.geometry, {}, {})
        self.assertEqual(result["status"], "not_requested")


if __name__ == "__main__":
    unittest.main()

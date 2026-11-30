from __future__ import annotations

from pathlib import Path
from typing import Any

from OCP.Bnd import Bnd_Box
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPControl import STEPControl_Reader
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer

ALLOWED_CAD_SUFFIXES = {".step", ".stp"}
MAX_CAD_BYTES = 25 * 1024 * 1024


class CADGeometryError(ValueError):
    pass


def _count_shapes(shape: Any, shape_type: Any) -> int:
    explorer = TopExp_Explorer(shape, shape_type)
    count = 0
    while explorer.More():
        count += 1
        explorer.Next()
    return count


def analyze_step(path: str | Path) -> dict[str, Any]:
    candidate = Path(path).expanduser()
    if not candidate.is_file():
        raise CADGeometryError("STEP file does not exist.")

    reader = STEPControl_Reader()
    try:
        status = reader.ReadFile(str(candidate))
    except Exception as exc:
        raise CADGeometryError(f"STEP reader failed: {exc}") from exc
    if status != IFSelect_RetDone:
        raise CADGeometryError("STEP file could not be parsed.")

    try:
        reader.TransferRoots()
        shape = reader.OneShape()
    except Exception as exc:
        raise CADGeometryError(f"STEP geometry transfer failed: {exc}") from exc

    if shape.IsNull():
        raise CADGeometryError("STEP file contains no geometry.")

    solid_count = _count_shapes(shape, TopAbs_SOLID)
    if solid_count == 0:
        raise CADGeometryError("STEP file contains no solid geometry.")

    bounds = Bnd_Box()
    BRepBndLib.Add_s(shape, bounds)
    xmin, ymin, zmin, xmax, ymax, zmax = bounds.Get()
    dimensions = {
        "x_mm": abs(float(xmax) - float(xmin)),
        "y_mm": abs(float(ymax) - float(ymin)),
        "z_mm": abs(float(zmax) - float(zmin)),
    }

    volume_properties = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, volume_properties)
    surface_properties = GProp_GProps()
    BRepGProp.SurfaceProperties_s(shape, surface_properties)

    return {
        "format": candidate.suffix.lower().lstrip("."),
        "bbox_dimensions_mm": dimensions,
        "volume_mm3": abs(float(volume_properties.Mass())),
        "surface_area_mm2": abs(float(surface_properties.Mass())),
        "counts": {
            "solids": solid_count,
            "faces": _count_shapes(shape, TopAbs_FACE),
            "edges": _count_shapes(shape, TopAbs_EDGE),
        },
        "geometry_valid": bool(BRepCheck_Analyzer(shape).IsValid()),
    }

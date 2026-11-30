# CAD Intelligence & Dimensional Validation

This phase adds a third independent workflow to the prototype. It parses STEP geometry, extracts measured dimensions and topology, and validates those measurements against nominal dimensions and tolerances supplied by the API caller.

## Scope

Supported input:

- `.step`
- `.stp`
- Maximum upload size: 25 MB

The parser uses OCP/Open CASCADE directly. The full CadQuery GUI stack is not installed or required.

## Architecture

```text
STEP/STP upload -> FastAPI /cad/analyze -> OCP STEPControl_Reader
                                  |
                                  v
                     measured geometry + validation
                                  |
                                  v
                       SQLite cad_analyses table
```

The response separates data sources explicitly:

- `measured_geometry` — values calculated from the uploaded STEP file
- `user_specification` — nominal dimensions and tolerances sent by the caller
- `dimensional_validation` — comparison result, with `measured_source` and `specification_source` fields

## Measured geometry

The analyzer returns:

- Axis-aligned bounding box dimensions X/Y/Z in mm
- Volume in mm³
- Surface area in mm²
- Solid, face, and edge counts
- Geometry validity from `BRepCheck_Analyzer`

STEP files with no solid geometry are rejected. Invalid but non-empty geometry is reported with `geometry_valid: false` rather than being silently accepted as good.

## Dimensional validation

For each supplied axis, the API compares measured bounding-box size to the nominal value:

```text
deviation = measured - nominal
pass = abs(deviation) <= tolerance
```

If no nominal dimensions are supplied, validation status is `not_requested`. If any checked axis fails, status is `fail`.

Nominal values and tolerances are user-supplied specifications. They are not inferred from STEP metadata and are not claimed to be part of the CAD geometry.

## Limitations

- A STEP file alone cannot prove physical defect detection.
- No physical scan processing or CAD-to-scan comparison is included.
- Units are treated as millimetres; STEP unit metadata is not converted.
- Bounding-box dimensions are axis-aligned and do not represent GD&T or feature-level dimensions.
- PMI, drawings, annotations, and tolerance metadata inside STEP are not interpreted.
- Mesh formats such as STL, OBJ, and 3MF are not supported.
- Assembly-level interference and manufacturing process validity are out of scope.

## Sample STEP files

A small valid sample is committed at `tests/fixtures/sample_box.step`.

To create a similar 10 × 20 × 30 mm box with the installed OCP runtime:

```bash
source .venv/bin/activate
python - <<'PY'
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

shape = BRepPrimAPI_MakeBox(10.0, 20.0, 30.0).Shape()
writer = STEPControl_Writer()
writer.Transfer(shape, STEPControl_AsIs)
writer.Write("sample_box.step")
PY
```

STEP files can also be exported from CAD tools such as FreeCAD, CadQuery, Onshape, Fusion, or SolidWorks by choosing STEP/AP214 or AP242 export.

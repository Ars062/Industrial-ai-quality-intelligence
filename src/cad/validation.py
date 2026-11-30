from __future__ import annotations

from typing import Any, Mapping

AXES = ("x", "y", "z")


def validate_dimensions(
    measured_geometry: Mapping[str, Any],
    nominal_dimensions_mm: Mapping[str, float],
    tolerances_mm: Mapping[str, float],
) -> dict[str, Any]:
    measured = measured_geometry.get("bbox_dimensions_mm", {})
    checks: dict[str, Any] = {}
    failed_dimensions: list[str] = []
    requested = False

    for axis in AXES:
        nominal = nominal_dimensions_mm.get(axis)
        if nominal is None:
            checks[axis] = {
                "measured_source": "cad_geometry",
                "measured_mm": measured.get(f"{axis}_mm"),
                "nominal_mm": None,
                "tolerance_mm": None,
                "status": "not_specified",
            }
            continue

        requested = True
        measured_value = float(measured[f"{axis}_mm"])
        nominal_value = float(nominal)
        tolerance_value = float(tolerances_mm.get(axis, 0.0))
        deviation = measured_value - nominal_value
        within_tolerance = abs(deviation) <= tolerance_value + 1e-9
        if not within_tolerance:
            failed_dimensions.append(axis)
        checks[axis] = {
            "measured_source": "cad_geometry",
            "nominal_source": "user_input",
            "measured_mm": measured_value,
            "nominal_mm": nominal_value,
            "tolerance_mm": tolerance_value,
            "deviation_mm": deviation,
            "within_tolerance": within_tolerance,
            "status": "pass" if within_tolerance else "fail",
        }

    if not requested:
        status = "not_requested"
    elif failed_dimensions:
        status = "fail"
    else:
        status = "pass"

    return {
        "status": status,
        "checks": checks,
        "failed_dimensions": failed_dimensions,
        "measured_source": "cad_geometry",
        "specification_source": "user_input",
    }

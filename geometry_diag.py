"""World-space layout diagnosis of a built model. Pure Python, no bpy.

The harness measures the axis-aligned world-space bounding box of the whole
model and of every separate mesh shell (part). This module turns those numbers
into a small report: z_min / z_max, ground contact and part overlaps.

Z is up. The ground plane is Z = 0. A model stands on the ground when its
lowest point (z_min) is 0, up to a small tolerance.
"""

DEFAULT_GROUND_TOL = 0.01
DEFAULT_GROUND_TOL_RATIO = 0.02
DEFAULT_MIN_OVERLAP_RATIO = 0.01


def _r(value, digits=4):
    return round(float(value), digits)


def _bbox_volume(bb_min, bb_max):
    volume = 1.0
    for axis in range(3):
        volume *= max(0.0, float(bb_max[axis]) - float(bb_min[axis]))
    return volume


def overlap_volume(a_min, a_max, b_min, b_max):
    """Volume of the intersection of two axis-aligned boxes (0 if they only touch)."""
    volume = 1.0
    for axis in range(3):
        span = min(float(a_max[axis]), float(b_max[axis])) - max(float(a_min[axis]), float(b_min[axis]))
        if span <= 0.0:
            return 0.0
        volume *= span
    return volume


def find_overlaps(shells, min_ratio=DEFAULT_MIN_OVERLAP_RATIO, limit=8):
    """Return significant overlaps between parts, largest first.

    shells: list of {"name": str, "bbox_min": [x, y, z], "bbox_max": [x, y, z]}
    ratio: overlap volume / bounding-box volume of the smaller part.
    Pairs that only touch (no common volume) are not reported.
    """
    overlaps = []
    for i in range(len(shells)):
        a = shells[i]
        for j in range(i + 1, len(shells)):
            b = shells[j]
            volume = overlap_volume(a["bbox_min"], a["bbox_max"], b["bbox_min"], b["bbox_max"])
            if volume <= 0.0:
                continue
            smaller = min(
                _bbox_volume(a["bbox_min"], a["bbox_max"]),
                _bbox_volume(b["bbox_min"], b["bbox_max"]),
            )
            ratio = volume / smaller if smaller > 0.0 else 1.0
            if ratio < min_ratio:
                continue
            overlaps.append({
                "a": str(a.get("name", f"part{i}")),
                "b": str(b.get("name", f"part{j}")),
                "volume": _r(volume),
                "ratio": _r(ratio, 3),
            })
    overlaps.sort(key=lambda item: item["volume"], reverse=True)
    return overlaps[:limit]


def diagnose(
    bbox_min,
    bbox_max,
    shells=(),
    *,
    ground_tol=DEFAULT_GROUND_TOL,
    ground_tol_ratio=DEFAULT_GROUND_TOL_RATIO,
    max_shells=16,
):
    """Build the layout report from the world-space bounding box and the parts."""
    if not shells:
        return {
            "z_min": 0.0,
            "z_max": 0.0,
            "height": 0.0,
            "ground_tolerance": _r(ground_tol),
            "on_ground": False,
            "below_ground": False,
            "floating": False,
            "ground_gap": 0.0,
            "overlaps": [],
            "shells": [],
        }

    z_min = float(bbox_min[2])
    z_max = float(bbox_max[2])
    height = max(0.0, z_max - z_min)
    tolerance = max(float(ground_tol), height * float(ground_tol_ratio))
    below_ground = z_min < -tolerance
    floating = z_min > tolerance

    listed = []
    for index, shell in enumerate(shells[:max_shells]):
        mn = [float(v) for v in shell["bbox_min"]]
        mx = [float(v) for v in shell["bbox_max"]]
        listed.append({
            "name": str(shell.get("name", f"part{index}")),
            "bbox_min": [_r(v) for v in mn],
            "bbox_max": [_r(v) for v in mx],
        })

    return {
        "z_min": _r(z_min),
        "z_max": _r(z_max),
        "height": _r(height),
        "ground_tolerance": _r(tolerance),
        "on_ground": not below_ground and not floating,
        "below_ground": below_ground,
        "floating": floating,
        "ground_gap": _r(z_min),
        "overlaps": find_overlaps(shells),
        "shells": listed,
    }


def layout_warnings(layout, strong_overlap_ratio=0.4):
    """Short human-readable warnings for a layout report."""
    warnings = []
    if not layout or not layout.get("shells"):
        return warnings
    z_min = float(layout.get("z_min", 0.0))
    if layout.get("below_ground"):
        warnings.append(
            f"model goes {abs(z_min):.3f} m below the ground plane (z_min = {z_min:.3f} m): "
            "move every part up"
        )
    elif layout.get("floating"):
        warnings.append(
            f"model floats {z_min:.3f} m above the ground plane (z_min = {z_min:.3f} m): "
            "move every part down"
        )
    for item in layout.get("overlaps") or []:
        if float(item.get("ratio", 0.0)) >= strong_overlap_ratio:
            percent = int(round(100.0 * float(item.get("ratio", 0.0))))
            warnings.append(
                f"parts {item.get('a')} and {item.get('b')} overlap deeply "
                f"({item.get('volume')} m^3, {percent}% of the smaller part)"
            )
    return warnings

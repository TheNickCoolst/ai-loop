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

# Strong overlap warning: a part that is mostly buried inside a much bigger part.
DEFAULT_STRONG_OVERLAP_RATIO = 0.6
DEFAULT_STRONG_OVERLAP_SIZE_RATIO = 0.5

# Support-base / upright heuristic for multi-part models (tables, chairs, shelves).
SUPPORT_BAND_FRACTION = 0.15
SUPPORT_MIN_PARTS = 3
INVERTED_MIN_BASE_SHARE = 0.5
INVERTED_MIN_AREA_RATIO = 4.0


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
            vol_a = _bbox_volume(a["bbox_min"], a["bbox_max"])
            vol_b = _bbox_volume(b["bbox_min"], b["bbox_max"])
            smaller = min(vol_a, vol_b)
            larger = max(vol_a, vol_b)
            ratio = volume / smaller if smaller > 0.0 else 1.0
            if ratio < min_ratio:
                continue
            overlaps.append({
                "a": str(a.get("name", f"part{i}")),
                "b": str(b.get("name", f"part{j}")),
                "volume": _r(volume),
                "ratio": _r(ratio, 3),
                "size_ratio": _r(smaller / larger, 3) if larger > 0.0 else 1.0,
            })
    overlaps.sort(key=lambda item: item["volume"], reverse=True)
    return overlaps[:limit]


def _band_support(shells, z_low, z_high, xy_min, xy_max):
    """Count parts and summed footprint area (xy bounding boxes) in a z band."""
    parts = 0
    area = 0.0
    for shell in shells:
        mn = shell["bbox_min"]
        mx = shell["bbox_max"]
        if min(float(mx[2]), z_high) <= max(float(mn[2]), z_low):
            continue
        parts += 1
        span_x = min(float(mx[0]), xy_max[0]) - max(float(mn[0]), xy_min[0])
        span_y = min(float(mx[1]), xy_max[1]) - max(float(mn[1]), xy_min[1])
        if span_x > 0.0 and span_y > 0.0:
            area += span_x * span_y
    return parts, area


def diagnose_support(
    shells,
    bbox_min,
    bbox_max,
    *,
    band_fraction=SUPPORT_BAND_FRACTION,
    min_parts=SUPPORT_MIN_PARTS,
    min_base_share=INVERTED_MIN_BASE_SHARE,
    min_area_ratio=INVERTED_MIN_AREA_RATIO,
):
    """Support-base / upright heuristic for multi-part models.

    Compare the footprint area (summed part xy bounding boxes) of the lowest
    and the highest band of the model height. A table or chair has small legs
    at the bottom and a big flat top at the top. If the bottom band is a big
    slab that covers at least half the footprint and has at least 4x the area
    of the top band, the model looks upside down (inverted_support).
    Models with fewer than 3 parts (a mug with a handle) are not judged.
    """
    result = {
        "band_fraction": _r(band_fraction, 2),
        "parts": len(shells),
        "evaluated": False,
        "inverted_support": False,
        "bottom_parts": 0,
        "bottom_area": 0.0,
        "top_parts": 0,
        "top_area": 0.0,
        "footprint_area": 0.0,
    }
    if len(shells) < min_parts:
        return result
    z_min = float(bbox_min[2])
    z_max = float(bbox_max[2])
    height = z_max - z_min
    if height <= 0.0:
        return result
    xy_min = [float(bbox_min[0]), float(bbox_min[1])]
    xy_max = [float(bbox_max[0]), float(bbox_max[1])]
    footprint = max(0.0, xy_max[0] - xy_min[0]) * max(0.0, xy_max[1] - xy_min[1])
    if footprint <= 0.0:
        return result
    band = height * float(band_fraction)
    bottom_parts, bottom_area = _band_support(shells, z_min, z_min + band, xy_min, xy_max)
    top_parts, top_area = _band_support(shells, z_max - band, z_max, xy_min, xy_max)
    bottom_area = min(bottom_area, footprint)
    top_area = min(top_area, footprint)
    inverted = (
        bottom_area >= min_base_share * footprint
        and bottom_area >= min_area_ratio * top_area
    )
    result.update({
        "evaluated": True,
        "inverted_support": bool(inverted),
        "bottom_parts": bottom_parts,
        "bottom_area": _r(bottom_area),
        "top_parts": top_parts,
        "top_area": _r(top_area),
        "footprint_area": _r(footprint),
    })
    return result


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
            "support": diagnose_support(shells, bbox_min, bbox_max),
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
        "support": diagnose_support(shells, bbox_min, bbox_max),
        "shells": listed,
    }


def layout_warnings(
    layout,
    strong_overlap_ratio=DEFAULT_STRONG_OVERLAP_RATIO,
    max_size_ratio=DEFAULT_STRONG_OVERLAP_SIZE_RATIO,
):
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
    support = layout.get("support") or {}
    if support.get("inverted_support"):
        warnings.append(
            "inverted_support: the model looks upside down: the lowest "
            f"{int(round(100 * float(support.get('band_fraction', SUPPORT_BAND_FRACTION))))}% of its height "
            f"has {support.get('bottom_area')} m^2 footprint area ({support.get('bottom_parts')} parts), "
            f"the highest part only {support.get('top_area')} m^2 ({support.get('top_parts')} parts). "
            "The big flat part (tabletop, seat) must be at the top, the small legs/feet at the bottom"
        )
    for item in layout.get("overlaps") or []:
        if (
            float(item.get("ratio", 0.0)) >= strong_overlap_ratio
            and float(item.get("size_ratio", 1.0)) <= max_size_ratio
        ):
            percent = int(round(100.0 * float(item.get("ratio", 0.0))))
            warnings.append(
                f"parts {item.get('a')} and {item.get('b')} overlap deeply "
                f"({item.get('volume')} m^3, {percent}% of the smaller part)"
            )
    return warnings

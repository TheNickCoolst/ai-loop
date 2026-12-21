"""Edge-case tests for geometry_diag.py (no Blender needed): degenerate shapes,
diagonal floating moves, malformed layout fields and empty inputs.
"""

import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import geometry_diag  # noqa: E402


def shell(name, mn, mx):
    return {"name": name, "bbox_min": list(mn), "bbox_max": list(mx)}


def bbox_of(shells):
    lo = [min(s["bbox_min"][axis] for s in shells) for axis in range(3)]
    hi = [max(s["bbox_max"][axis] for s in shells) for axis in range(3)]
    return lo, hi


class DegenerateShapeTests(unittest.TestCase):
    def test_flat_model_has_zero_height_and_skips_support_check(self):
        shells = [shell("Plate", (-0.5, -0.5, 0.0), (0.5, 0.5, 0.0))]
        lo, hi = bbox_of(shells)
        layout = geometry_diag.diagnose(lo, hi, shells)
        self.assertTrue(layout["on_ground"])
        self.assertEqual(layout["height"], 0.0)
        self.assertFalse(layout["support"]["evaluated"])
        self.assertFalse(layout["support"]["inverted_support"])
        self.assertEqual(layout["overlaps"], [])

    def test_line_model_with_zero_footprint_skips_support_check(self):
        shells = [
            shell("A", (0.0, 0.0, 0.0), (0.0, 0.2, 0.4)),
            shell("B", (0.0, 0.2, 0.4), (0.0, 0.4, 0.8)),
            shell("C", (0.0, 0.4, 0.8), (0.0, 0.6, 1.0)),
        ]
        lo, hi = bbox_of(shells)
        layout = geometry_diag.diagnose(lo, hi, shells)
        support = layout["support"]
        self.assertFalse(support["evaluated"])
        self.assertFalse(support["inverted_support"])
        self.assertEqual(support["parts"], 3)

    def test_zero_volume_shells_never_overlap(self):
        a = shell("A", (0.0, 0.0, 0.5), (1.0, 1.0, 0.5))  # zero height
        b = shell("B", (0.2, 0.2, 0.0), (0.8, 0.8, 1.0))
        self.assertEqual(
            geometry_diag.overlap_volume(a["bbox_min"], a["bbox_max"], b["bbox_min"], b["bbox_max"]),
            0.0,
        )
        self.assertEqual(geometry_diag.find_overlaps([a, b]), [])

    def test_zero_size_shell_at_a_point_touches_but_does_not_overlap(self):
        box = shell("Box", (0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
        point = shell("Point", (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        self.assertEqual(geometry_diag.find_overlaps([box, point]), [])
        self.assertEqual(geometry_diag.diagnose_connectivity([box, point], [0, 0, 0], [1, 1, 1], tolerance=0.01)["components"], 1)

    def test_shells_without_names_get_default_part_names(self):
        a = {"bbox_min": [0, 0, 0], "bbox_max": [1, 1, 1]}
        b = {"bbox_min": [0.5, 0, 0], "bbox_max": [1.5, 1, 1]}
        overlaps = geometry_diag.find_overlaps([a, b])
        self.assertEqual(len(overlaps), 1)
        self.assertEqual(overlaps[0]["a"], "part0")
        self.assertEqual(overlaps[0]["b"], "part1")
        layout = geometry_diag.diagnose([0, 0, 0], [1.5, 1, 1], [a, b])
        self.assertEqual([item["name"] for item in layout["shells"]], ["part0", "part1"])


class DiagonalFloatingMoveTests(unittest.TestCase):
    def test_diagonal_gap_lists_each_axis_step(self):
        shells = [
            shell("Body", (-0.45, -0.45, 0.0), (0.45, 0.45, 1.0)),
            shell("Handle", (0.6, -0.05, 1.2), (0.9, 0.05, 1.4)),
        ]
        lo, hi = bbox_of(shells)
        layout = geometry_diag.diagnose(lo, hi, shells)
        floating = layout["floating_parts"]
        self.assertEqual(len(floating), 1)
        item = floating[0]
        self.assertIsNone(item["axis"])
        self.assertIsNone(item["direction"])
        self.assertAlmostEqual(item["gap"], 0.25, places=3)
        self.assertEqual(item["gap_vector"], [0.15, 0.0, 0.2])
        self.assertEqual(
            item["move"],
            "move Handle closer to Body by 0.150 m in -X, 0.200 m in -Z",
        )

    def test_multiple_floating_parts_are_sorted_by_gap_descending(self):
        shells = [
            shell("Body", (-0.45, -0.45, 0.0), (0.45, 0.45, 1.0)),
            shell("Near", (0.55, -0.05, 0.4), (0.8, 0.05, 0.6)),
            shell("Far", (-0.1, -0.1, 1.5), (0.1, 0.1, 1.6)),
        ]
        lo, hi = bbox_of(shells)
        layout = geometry_diag.diagnose(lo, hi, shells)
        names = [item["name"] for item in layout["floating_parts"]]
        self.assertEqual(names, ["Far", "Near"])
        gaps = [item["gap"] for item in layout["floating_parts"]]
        self.assertGreater(gaps[0], gaps[1])


class LayoutWarningEdgeTests(unittest.TestCase):
    def test_none_and_empty_layouts_return_no_warnings(self):
        self.assertEqual(geometry_diag.layout_warnings(None), [])
        self.assertEqual(geometry_diag.layout_warnings({}), [])
        self.assertEqual(geometry_diag.layout_warnings({"shells": [], "floating_parts": ["bad"]}), [])

    def test_malformed_entries_in_layout_are_skipped(self):
        layout = {
            "shells": [{"name": "A"}],
            "z_min": 0.0,
            "on_ground": True,
            "floating_parts": ["oops", None],
            "overlaps": ["bad", {"a": "A", "b": "B", "volume": 0.5, "ratio": 0.9, "size_ratio": 0.2}],
            "support": {"inverted_support": False},
        }
        warnings = geometry_diag.layout_warnings(layout)
        self.assertEqual(len(warnings), 1)
        self.assertIn("parts A and B overlap deeply", warnings[0])


class MalformedShellTests(unittest.TestCase):
    def _bad_shells(self):
        return [
            None,
            "not a shell",
            {"name": "NoBounds"},
            {"bbox_min": [0, 0], "bbox_max": [1, 1, 1]},
            {"bbox_min": ["a", 0, 0], "bbox_max": [1, 1, 1]},
            {"bbox_min": [0, 0, 0], "bbox_max": [1, 1, float("nan")]},
            {"bbox_min": [2, 0, 0], "bbox_max": [1, 1, 1]},
        ]

    def test_malformed_shells_are_ignored_everywhere(self):
        valid = shell("Box", (-0.5, -0.5, 0.0), (0.5, 0.5, 1.0))
        unnamed = {"bbox_min": (0.0, 0.0, 0.0), "bbox_max": (0.25, 0.25, 0.25)}
        mixed = self._bad_shells() + [unnamed, valid]
        layout = geometry_diag.diagnose([-0.5, -0.5, 0.0], [0.5, 0.5, 1.0], mixed)
        names = [item["name"] for item in layout["shells"]]
        self.assertEqual(names, ["part7", "Box"])
        self.assertTrue(layout["on_ground"])
        self.assertTrue(layout["connectivity"]["evaluated"])
        self.assertEqual(layout["connectivity"]["components"], 1)
        self.assertEqual(len(layout["overlaps"]), 1)
        self.assertEqual(layout["support"]["parts"], 2)
        json.dumps(layout, allow_nan=False)

    def test_find_overlaps_and_connectivity_ignore_malformed_shells(self):
        valid = shell("Box", (0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
        mixed = self._bad_shells() + [valid]
        self.assertEqual(geometry_diag.find_overlaps(mixed), [])
        connectivity = geometry_diag.diagnose_connectivity(mixed, [0, 0, 0], [1, 1, 1], tolerance=0.01)
        self.assertTrue(connectivity["evaluated"])
        self.assertEqual(connectivity["components"], 1)
        self.assertEqual(connectivity["floating_parts"], [])

    def test_all_malformed_shells_behave_like_an_empty_scene(self):
        layout = geometry_diag.diagnose([0, 0, 0], [1, 1, 1], self._bad_shells())
        self.assertFalse(layout["on_ground"])
        self.assertEqual(layout["shells"], [])
        self.assertEqual(layout["overlaps"], [])
        self.assertFalse(layout["connectivity"]["evaluated"])
        self.assertEqual(layout["support"]["parts"], 0)
        json.dumps(layout, allow_nan=False)

    def test_non_finite_bbox_values_are_sanitized(self):
        valid = shell("Box", (-0.5, -0.5, 0.0), (0.5, 0.5, 1.0))
        layout = geometry_diag.diagnose(
            [float("nan"), 0.0, float("inf")],
            [1.0, float("-inf"), 1.0],
            [valid],
        )
        self.assertEqual(layout["z_min"], 0.0)
        self.assertEqual(layout["z_max"], 1.0)
        self.assertTrue(layout["on_ground"])
        json.dumps(layout, allow_nan=False)

    def test_inverted_bbox_is_swapped(self):
        valid = shell("Box", (-0.5, -0.5, 0.0), (0.5, 0.5, 1.0))
        layout = geometry_diag.diagnose([0.5, 0.5, 1.0], [-0.5, -0.5, 0.0], [valid])
        self.assertEqual(layout["z_min"], 0.0)
        self.assertEqual(layout["z_max"], 1.0)
        self.assertEqual(layout["height"], 1.0)
        self.assertTrue(layout["on_ground"])
        json.dumps(layout, allow_nan=False)


class PreflightEdgeTests(unittest.TestCase):
    ALL_OK = {
        "has_mesh": True, "watertight": True, "no_loose_vertices": True,
        "on_ground": True, "upright": True, "connected": True,
    }

    def test_none_report_fails_build_without_crashing(self):
        summary = geometry_diag.preflight_report(None)
        self.assertEqual(summary["stage"], "preflight")
        self.assertFalse(summary["ok"])
        self.assertEqual(summary["failed"], ["build"])
        self.assertIsNone(summary["error"])
        json.dumps(summary)

    def test_whitespace_only_error_becomes_build_error(self):
        summary = geometry_diag.preflight_report({
            "error": "   ", "objects": ["Box"], "checks": dict(self.ALL_OK), "layout": {},
        })
        self.assertFalse(summary["ok"])
        self.assertEqual(summary["failed"], ["build"])
        self.assertEqual(summary["error"], "build error")

    def test_malformed_overlap_and_floating_entries_are_ignored(self):
        layout = {
            "z_min": 0.0, "z_max": 1.0, "on_ground": True,
            "support": {"inverted_support": False},
            "shells": [{"name": "A"}],
            "floating_parts": ["oops"],
            "overlaps": ["bad", {"a": "A", "b": "B", "ratio": 0.7, "size_ratio": 0.1}],
        }
        report = {
            "ok": True, "error": None, "objects": ["A"], "dimensions": [1, 1, 1],
            "checks": dict(self.ALL_OK), "layout": layout,
        }
        summary = geometry_diag.preflight_report(report)
        self.assertFalse(summary["ok"])
        self.assertEqual(summary["failed"], ["overlaps"])
        self.assertEqual(len(summary["layout"]["deep_overlaps"]), 1)
        self.assertEqual(summary["layout"]["deep_overlaps"][0]["a"], "A")
        self.assertEqual(summary["layout"]["floating_parts"], [])
        self.assertTrue(any("overlap deeply" in w for w in summary["warnings"]))
        json.dumps(summary)

    def test_report_without_any_layout_key_passes_or_fails_on_checks_only(self):
        report = {
            "ok": True, "error": None, "objects": ["A"],
            "checks": dict(self.ALL_OK),
        }
        summary = geometry_diag.preflight_report(report)
        self.assertTrue(summary["ok"])
        self.assertEqual(summary["failed"], [])
        self.assertEqual(summary["warnings"], [])
        self.assertEqual(summary["layout"]["overlap_pairs"], 0)


if __name__ == "__main__":
    unittest.main()

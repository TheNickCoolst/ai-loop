"""Invariant and property tests for geometry_diag.py with deterministic random boxes."""

import json
import math
import os
import random
import re
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import geometry_diag  # noqa: E402


def _box(name, lo, hi):
    return {"name": name, "bbox_min": list(lo), "bbox_max": list(hi)}


def _random_box(rng, name, *, allow_degenerate=False):
    lo = [rng.uniform(-2.0, 2.0) for _ in range(3)]
    sizes = []
    for _ in range(3):
        if allow_degenerate and rng.random() < 0.1:
            sizes.append(0.0)
        else:
            sizes.append(rng.uniform(0.05, 1.2))
    hi = [lo[axis] + sizes[axis] for axis in range(3)]
    return _box(name, lo, hi)


def _strict_json(value):
    json.dumps(value, allow_nan=False)


def _assert_finite(test, value):
    if isinstance(value, dict):
        for item in value.values():
            _assert_finite(test, item)
    elif isinstance(value, list):
        for item in value:
            _assert_finite(test, item)
    elif isinstance(value, float):
        test.assertTrue(math.isfinite(value), f"non-finite number in result: {value!r}")
    elif isinstance(value, int) and not isinstance(value, bool):
        test.assertTrue(math.isfinite(float(value)))


class OverlapVolumePropertyTests(unittest.TestCase):
    def test_random_pairs_match_analytic_and_are_symmetric(self):
        rng = random.Random(1234)
        for _ in range(80):
            a = _random_box(rng, "a")
            b = _random_box(rng, "b")
            expected = 1.0
            for axis in range(3):
                span = min(a["bbox_max"][axis], b["bbox_max"][axis]) - max(
                    a["bbox_min"][axis], b["bbox_min"][axis]
                )
                expected *= max(0.0, span)
            actual = geometry_diag.overlap_volume(
                a["bbox_min"], a["bbox_max"], b["bbox_min"], b["bbox_max"]
            )
            reverse = geometry_diag.overlap_volume(
                b["bbox_min"], b["bbox_max"], a["bbox_min"], a["bbox_max"]
            )
            self.assertAlmostEqual(actual, expected, places=10)
            self.assertAlmostEqual(actual, reverse, places=10)
            self.assertGreaterEqual(actual, 0.0)

    def test_disjoint_and_touching_boxes_have_zero_overlap(self):
        a = _box("A", [0, 0, 0], [1, 1, 1])
        disjoint = _box("B", [2, 0, 0], [3, 1, 1])
        touching = _box("C", [1, 0, 0], [2, 1, 1])
        self.assertEqual(
            geometry_diag.overlap_volume(a["bbox_min"], a["bbox_max"],
                                         disjoint["bbox_min"], disjoint["bbox_max"]),
            0.0,
        )
        self.assertEqual(
            geometry_diag.overlap_volume(a["bbox_min"], a["bbox_max"],
                                         touching["bbox_min"], touching["bbox_max"]),
            0.0,
        )
        self.assertEqual(geometry_diag.find_overlaps([a, disjoint, touching]), [])
        self.assertFalse(geometry_diag.boxes_touch(a, disjoint, 0.01))
        self.assertTrue(geometry_diag.boxes_touch(a, touching, 0.0))


class FindOverlapsPropertyTests(unittest.TestCase):
    def test_random_overlaps_are_sorted_bounded_and_order_independent(self):
        rng = random.Random(77)
        shells = [_random_box(rng, f"s{index}") for index in range(8)]
        overlaps = geometry_diag.find_overlaps(shells)
        reversed_overlaps = geometry_diag.find_overlaps(list(reversed(shells)))
        _strict_json(overlaps)
        volumes = [item["volume"] for item in overlaps]
        self.assertEqual(volumes, sorted(volumes, reverse=True))
        self.assertEqual(len(geometry_diag.find_overlaps(shells, limit=2)), min(2, len(overlaps)))

        def key(item):
            return tuple(sorted((item["a"], item["b"])))

        left = {key(item): (item["volume"], item["ratio"], item["size_ratio"]) for item in overlaps}
        right = {key(item): (item["volume"], item["ratio"], item["size_ratio"])
                 for item in reversed_overlaps}
        self.assertEqual(left, right)
        for item in overlaps:
            self.assertGreater(item["volume"], 0.0)
            self.assertGreater(item["ratio"], 0.0)
            self.assertLessEqual(item["ratio"], 1.0)
            self.assertGreaterEqual(item["size_ratio"], 0.0)
            self.assertLessEqual(item["size_ratio"], 1.0)

    def test_pair_order_swaps_a_and_b_but_keeps_numbers(self):
        a = _box("A", [0, 0, 0], [2, 2, 2])
        b = _box("B", [0.5, 0.5, 0.5], [1.5, 1.5, 1.5])
        forward = geometry_diag.find_overlaps([a, b])
        backward = geometry_diag.find_overlaps([b, a])
        self.assertEqual(len(forward), 1)
        self.assertEqual(len(backward), 1)
        self.assertEqual((forward[0]["a"], forward[0]["b"]), ("A", "B"))
        self.assertEqual((backward[0]["a"], backward[0]["b"]), ("B", "A"))
        for field in ("volume", "ratio", "size_ratio"):
            self.assertEqual(forward[0][field], backward[0][field])
        self.assertAlmostEqual(forward[0]["volume"], 1.0, places=4)
        self.assertAlmostEqual(forward[0]["ratio"], 1.0, places=3)


class DiagnoseInvariantTests(unittest.TestCase):
    def test_random_scenes_are_strict_json_and_internally_consistent(self):
        for seed in range(10):
            with self.subTest(seed=seed):
                rng = random.Random(seed)
                shells = [_random_box(rng, f"p{index}", allow_degenerate=True)
                          for index in range(5)]
                bbox_min = [min(s["bbox_min"][axis] for s in shells) - 0.1 for axis in range(3)]
                bbox_max = [max(s["bbox_max"][axis] for s in shells) + 0.1 for axis in range(3)]
                layout = geometry_diag.diagnose(bbox_min, bbox_max, shells)
                warnings = geometry_diag.layout_warnings(layout)
                preflight = geometry_diag.preflight_report({
                    "objects": [s["name"] for s in shells],
                    "checks": {},
                    "layout": layout,
                    "warnings": warnings,
                })
                for value in (layout, warnings, preflight):
                    _strict_json(value)
                    _assert_finite(self, value)
                self.assertLessEqual(layout["z_min"], layout["z_max"])
                self.assertAlmostEqual(
                    layout["height"], layout["z_max"] - layout["z_min"], places=3
                )
                self.assertEqual(
                    layout["on_ground"],
                    not layout["below_ground"] and not layout["floating"],
                )
                self.assertEqual(layout["floating_parts"], layout["connectivity"]["floating_parts"])
                self.assertGreaterEqual(
                    layout["connectivity"]["components"], layout["connectivity"]["grounded_components"]
                )
                overlaps = layout["overlaps"]
                self.assertEqual(
                    [item["volume"] for item in overlaps],
                    sorted([item["volume"] for item in overlaps], reverse=True),
                )
                for item in overlaps:
                    self.assertGreaterEqual(item["ratio"], 0.0)
                    self.assertLessEqual(item["ratio"], 1.0)
                for item in layout["floating_parts"]:
                    self.assertGreaterEqual(item["gap"], 0.0)
                    self.assertTrue(item["move"].startswith("move "), item["move"])
                self.assertEqual(
                    preflight["ok"],
                    not preflight["failed"],
                )

    def test_floating_boxes_get_sorted_moves(self):
        shells = [
            _box("Base", [0, 0, 0], [1, 1, 0.2]),
            _box("Top", [0.25, 0.25, 0.5], [0.75, 0.75, 0.8]),
            _box("Side", [-2.0, 0, 0.2], [-1.5, 0.5, 0.7]),
        ]
        layout = geometry_diag.diagnose([-2.0, 0, 0], [1, 1, 0.8], shells, ground_tol=0.01)
        _strict_json(layout)
        floating = layout["floating_parts"]
        self.assertEqual([item["name"] for item in floating], ["Side", "Top"])
        gaps = [item["gap"] for item in floating]
        self.assertEqual(gaps, sorted(gaps, reverse=True))
        self.assertEqual(floating[0]["direction"], "+x")
        self.assertIn("in +X", floating[0]["move"])
        self.assertEqual(floating[1]["direction"], "down")
        self.assertEqual(floating[0]["toward"], "Base")
        self.assertEqual(floating[1]["toward"], "Base")
        self.assertAlmostEqual(floating[1]["gap"], 0.3, places=4)
        self.assertEqual(layout["connectivity"]["components"], 3)
        self.assertEqual(layout["connectivity"]["grounded_components"], 1)
        self.assertIn("floating_part: Side", "\n".join(geometry_diag.layout_warnings(layout)))

    def test_all_floating_scene_has_no_move_list(self):
        shells = [
            _box("A", [0, 0, 1], [1, 1, 2]),
            _box("B", [2, 0, 3], [3, 1, 4]),
        ]
        connectivity = geometry_diag.diagnose_connectivity(
            shells, [0, 0, 1], [3, 1, 4], tolerance=0.01
        )
        _strict_json(connectivity)
        self.assertTrue(connectivity["evaluated"])
        self.assertEqual(connectivity["components"], 2)
        self.assertEqual(connectivity["grounded_components"], 0)
        self.assertEqual(connectivity["floating_parts"], [])

    def test_translation_preserves_overlaps_and_floating_moves(self):
        shells = [
            _box("Base", [0, 0, 0], [1, 1, 0.2]),
            _box("Float", [0.25, 0.25, 0.5], [0.75, 0.75, 1.0]),
            _box("Probe", [0.5, 0.5, 0.1], [1.5, 1.5, 0.4]),
        ]
        shift = 7.25
        moved = [{
            "name": s["name"],
            "bbox_min": [s["bbox_min"][0] + shift, s["bbox_min"][1], s["bbox_min"][2]],
            "bbox_max": [s["bbox_max"][0] + shift, s["bbox_max"][1], s["bbox_max"][2]],
        } for s in shells]
        layout = geometry_diag.diagnose([0, 0, 0], [1.5, 1.5, 1.0], shells)
        moved_layout = geometry_diag.diagnose(
            [shift, 0, 0], [1.5 + shift, 1.5, 1.0], moved
        )
        self.assertEqual(layout["overlaps"], moved_layout["overlaps"])
        self.assertEqual(layout["floating_parts"], moved_layout["floating_parts"])
        self.assertEqual(layout["support"], moved_layout["support"])
        self.assertEqual(layout["connectivity"]["components"], moved_layout["connectivity"]["components"])
        self.assertEqual(
            layout["connectivity"]["grounded_components"],
            moved_layout["connectivity"]["grounded_components"],
        )
        _strict_json(moved_layout)

    def test_mirroring_preserves_overlap_volumes(self):
        shells = [
            _box("A", [0, 0, 0], [2, 1, 1]),
            _box("B", [0.5, 0.2, 0.2], [1.0, 2, 1.5]),
        ]
        mirrored = [{
            "name": s["name"],
            "bbox_min": [-s["bbox_max"][0], s["bbox_min"][1], s["bbox_min"][2]],
            "bbox_max": [-s["bbox_min"][0], s["bbox_max"][1], s["bbox_max"][2]],
        } for s in shells]
        forward = geometry_diag.find_overlaps(shells)
        backward = geometry_diag.find_overlaps(mirrored)
        self.assertEqual(len(forward), 1)
        self.assertEqual(len(backward), 1)
        for field in ("volume", "ratio", "size_ratio"):
            self.assertEqual(forward[0][field], backward[0][field])

    def test_connectivity_is_monotone_in_tolerance(self):
        base = _box("Base", [0, 0, 0], [1, 1, 0.2])
        floating = _box("Top", [0.25, 0.25, 0.4], [0.75, 0.75, 0.8])
        for tol, expected_components in ((0.01, 2), (0.1, 2), (0.19, 2), (0.2, 1), (0.3, 1)):
            with self.subTest(tol=tol):
                result = geometry_diag.diagnose_connectivity(
                    [base, floating], [0, 0, 0], [1, 1, 0.8], tolerance=tol
                )
                self.assertEqual(result["components"], expected_components)
                self.assertEqual(
                    len(result["floating_parts"]), 0 if expected_components == 1 else 1
                )

    def test_boxes_touch_is_symmetric_and_monotone(self):
        rng = random.Random(2026)
        for _ in range(40):
            a = _random_box(rng, "a")
            b = _random_box(rng, "b")
            low = rng.uniform(0.0, 0.5)
            high = low + rng.uniform(0.0, 0.5)
            self.assertEqual(
                geometry_diag.boxes_touch(a, b, low),
                geometry_diag.boxes_touch(b, a, low),
            )
            if geometry_diag.boxes_touch(a, b, low):
                self.assertTrue(geometry_diag.boxes_touch(a, b, high))


class MalformedInputHardeningTests(unittest.TestCase):
    def test_diagnose_handles_bad_shells_bboxes_and_options(self):
        valid = _box("Valid", [0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
        huge = {"name": "Huge", "bbox_min": [0, 0, 0], "bbox_max": [10 ** 1000, 1, 1]}
        bad_shells = [
            None, "bad", 42, {"name": "NaN", "bbox_min": [float("nan"), 0, 0],
                               "bbox_max": [1, 1, 1]}, huge, valid,
        ]
        bad_inputs = [
            (bad_shells, [float("nan"), 0.0, float("inf")], [1.0, float("-inf"), 1.0]),
            (valid, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
            (None, None, None),
            ("not shells", [0, 0, 0], [1, 1, 1]),
            (42, [0, 0, 0], [1, 1, 1]),
        ]
        for shells, lo, hi in bad_inputs:
            with self.subTest(shells=type(shells).__name__):
                layout = geometry_diag.diagnose(
                    lo, hi, shells, ground_tol=float("nan"),
                    ground_tol_ratio="bad", max_shells="bad",
                )
                _strict_json(layout)
                _assert_finite(self, layout)
                self.assertIsInstance(layout, dict)

    def test_diagnose_accepts_generator_shells_and_bad_tolerance(self):
        shells = [
            _box("Base", [0, 0, 0], [1, 1, 0.2]),
            _box("Top", [0.25, 0.25, 0.5], [0.75, 0.75, 0.8]),
        ]
        layout = geometry_diag.diagnose([0, 0, 0], [1, 1, 0.8], (shell for shell in shells))
        _strict_json(layout)
        self.assertEqual(layout["support"]["parts"], 2)
        connectivity = geometry_diag.diagnose_connectivity(
            shells, None, None, tolerance=float("nan")
        )
        _strict_json(connectivity)
        _assert_finite(self, connectivity)
        self.assertTrue(connectivity["evaluated"])
        support = geometry_diag.diagnose_support(
            shells, None, None, band_fraction=float("nan"), min_parts="bad"
        )
        _strict_json(support)
        _assert_finite(self, support)
        self.assertEqual(support["band_fraction"], 0.15)
        self.assertEqual(geometry_diag.find_overlaps(42), [])

    def test_layout_warnings_reject_non_dict_and_nonfinite_values(self):
        for bad in (None, [], "layout", 7, {"shells": [], "floating_parts": "bad"}):
            with self.subTest(bad=bad):
                warnings = geometry_diag.layout_warnings(bad)
                self.assertIsInstance(warnings, list)
                _strict_json(warnings)
        layout = {
            "shells": [{"name": "A"}],
            "z_min": float("nan"),
            "support": {
                "inverted_support": True, "band_fraction": float("nan"),
                "bottom_area": float("inf"), "bottom_parts": float("nan"),
                "top_area": float("nan"), "top_parts": None,
            },
            "floating_parts": [
                {"name": "Top", "gap": float("nan"), "toward": None, "move": None},
                "bad",
            ],
            "overlaps": [
                {"a": "A", "b": "B", "volume": float("inf"),
                 "ratio": float("nan"), "size_ratio": float("nan")},
            ],
        }
        warnings = geometry_diag.layout_warnings(layout)
        self.assertIsInstance(warnings, list)
        _strict_json(warnings)
        self.assertIsNone(re.search(r"(?i)\b(nan|inf)\b", "\n".join(warnings)))

    def test_preflight_report_survives_malformed_and_non_finite_inputs(self):
        for bad in (None, [], "report", 7):
            with self.subTest(bad=bad):
                summary = geometry_diag.preflight_report(bad)
                _strict_json(summary)
                _assert_finite(self, summary)
                self.assertEqual(summary["stage"], "preflight")
        report = {
            "error": None,
            "objects": ["A"],
            "checks": ["bad"],
            "dimensions": [float("nan"), float("inf"), 1.0],
            "layout": {
                "z_min": float("nan"), "z_max": float("inf"),
                "support": ["bad"],
                "floating_parts": [
                    {"name": "Top", "gap": float("inf"), "move": None},
                ],
                "overlaps": [
                    {"a": "A", "b": "B", "ratio": "bad", "size_ratio": float("nan")},
                    {"a": "C", "b": "D", "ratio": 0.9, "size_ratio": 0.2},
                ],
            },
        }
        summary = geometry_diag.preflight_report(report)
        _strict_json(summary)
        _assert_finite(self, summary)
        self.assertEqual(summary["layout"]["deep_overlaps"][0]["a"], "C")
        self.assertEqual(len(summary["layout"]["deep_overlaps"]), 1)
        self.assertEqual(summary["layout"]["overlap_pairs"], 2)
        self.assertIn("overlaps", summary["failed"])


if __name__ == "__main__":
    unittest.main()

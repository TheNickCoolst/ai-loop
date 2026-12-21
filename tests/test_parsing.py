"""Unit tests for the parts that do not need Blender or a model."""

import json
import os
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import judge  # noqa: E402
import loop  # noqa: E402
import run  # noqa: E402


class ExtractCodeTests(unittest.TestCase):
    def test_takes_fenced_block(self):
        text = "Here is the script:\n```python\nimport bpy\nprint(1)\n```\nDone."
        self.assertEqual(loop.extract_code(text), "import bpy\nprint(1)\n")

    def test_returns_none_without_code(self):
        self.assertIsNone(loop.extract_code("no code here, sorry"))
        self.assertIsNone(loop.extract_code("```python\nnot python at all\n```"))

    def test_exclude_ignores_echoed_script(self):
        current = "import bpy\nx = 1\n"
        reply = (
            "```python\nimport bpy\nx = 1\n```\n\n"
            "```python\nimport bpy\nx = 2\n```\n"
        )
        self.assertEqual(loop.extract_code(reply, exclude=current), "import bpy\nx = 2\n")

    def test_exclude_without_other_block_returns_current(self):
        current = "import bpy\nx = 1\n"
        reply = "```python\nimport bpy\nx = 1\n```\n"
        self.assertEqual(loop.extract_code(reply, exclude=current), "import bpy\nx = 1\n")


class RuleFixTests(unittest.TestCase):
    def test_open_mesh_gets_solidify(self):
        script = "import bpy\n"
        report = {
            "error": None,
            "objects": ["Vase"],
            "dimensions": [1.0, 1.0, 1.0],
            "degenerate_faces": 0,
            "checks": {"has_mesh": True, "watertight": False, "no_loose_vertices": True},
        }
        new_script, desc = loop.rule_fix(script, report, 1.0)
        self.assertIn(loop.RULE_BEGIN, new_script)
        self.assertIn("SOLIDIFY", new_script)
        self.assertNotIn("_fix_target", new_script)
        self.assertIn("Solidify", desc)

    def test_wrong_size_gets_scaled(self):
        script = "import bpy\n"
        report = {
            "error": None,
            "objects": ["Box"],
            "dimensions": [4.0, 2.0, 1.0],
            "degenerate_faces": 0,
            "checks": {"has_mesh": True, "watertight": True, "no_loose_vertices": True},
        }
        new_script, desc = loop.rule_fix(script, report, 1.0)
        self.assertIn("_fix_target", new_script)
        self.assertNotIn("SOLIDIFY", new_script)
        self.assertIn("scale", desc)

    def test_clean_report_is_not_fixable_by_rules(self):
        report = {
            "error": None,
            "objects": ["Box"],
            "dimensions": [1.0, 1.0, 1.0],
            "degenerate_faces": 0,
            "checks": {"has_mesh": True, "watertight": True, "no_loose_vertices": True},
        }
        self.assertIsNone(loop.rule_fix("import bpy\n", report, 1.0)[0])

    def test_script_error_is_not_fixable_by_rules(self):
        new_script, reason = loop.rule_fix("import bpy\n", {"error": "ValueError: boom"}, 1.0)
        self.assertIsNone(new_script)
        self.assertIn("error", reason)

    def test_no_mesh_is_not_fixable_by_rules(self):
        new_script, reason = loop.rule_fix("import bpy\n", {"error": None, "objects": []}, 1.0)
        self.assertIsNone(new_script)
        self.assertIn("no mesh", reason)

    def test_second_fix_replaces_first_block(self):
        script = "import bpy\n"
        report = {
            "error": None,
            "objects": ["Vase"],
            "dimensions": [1.0, 1.0, 1.0],
            "degenerate_faces": 0,
            "checks": {"has_mesh": True, "watertight": False, "no_loose_vertices": True},
        }
        once, _ = loop.rule_fix(script, report, 1.0)
        twice, _ = loop.rule_fix(once, report, 1.0)
        self.assertEqual(twice.count(loop.RULE_BEGIN), 1)
        self.assertEqual(twice.count(loop.RULE_END), 1)


class JudgeTests(unittest.TestCase):
    def test_parse_verdict(self):
        reply = 'Sure, here is my answer: {"matches": true, "score": 8, "problems": ["a"], "fix": "do x"}'
        verdict = judge.parse_verdict(reply)
        self.assertTrue(verdict["matches"])
        self.assertEqual(verdict["score"], 8)
        self.assertEqual(verdict["problems"], ["a"])
        self.assertEqual(verdict["fix"], "do x")

    def test_parse_verdict_rejects_garbage(self):
        self.assertIsNone(judge.parse_verdict("no json here"))
        self.assertIsNone(judge.parse_verdict('{"something": 1}'))
        self.assertIsNone(judge.parse_verdict(""))

    def test_parse_verdict_with_braces_in_strings(self):
        reply = (
            '{"matches": false, "score": 3, "problems": ["the fix says } not valid"], '
            '"fix": "use {a: 1} and } signs, do not break"}'
        )
        verdict = judge.parse_verdict(reply)
        self.assertIsNotNone(verdict)
        self.assertFalse(verdict["matches"])
        self.assertEqual(verdict["problems"], ["the fix says } not valid"])
        self.assertEqual(verdict["fix"], "use {a: 1} and } signs, do not break")

    def test_parse_verdict_with_nested_json_field(self):
        reply = (
            '{"details": {"parts": {"legs": 4}}, "matches": true, "score": 9, '
            '"problems": [], "fix": ""}'
        )
        verdict = judge.parse_verdict(reply)
        self.assertIsNotNone(verdict)
        self.assertTrue(verdict["matches"])
        self.assertEqual(verdict["score"], 9)

    def test_parse_verdict_inside_markdown_code_fence(self):
        reply = (
            "Here is my verdict:\n\n```json\n"
            '{"matches": false, "score": 5, "problems": ["legs look thin"], "fix": "make legs wider"}\n'
            "```\nThanks."
        )
        verdict = judge.parse_verdict(reply)
        self.assertIsNotNone(verdict)
        self.assertFalse(verdict["matches"])
        self.assertEqual(verdict["score"], 5)
        self.assertEqual(verdict["fix"], "make legs wider")

    def test_parse_verdict_prefers_last_valid_and_skips_earlier_braces(self):
        reply = (
            "Note {not json} and {\"draft\": {\"x\": 1}}.\n"
            '{"matches": true, "score": 7, "problems": [], "fix": ""}'
        )
        verdict = judge.parse_verdict(reply)
        self.assertIsNotNone(verdict)
        self.assertTrue(verdict["matches"])
        self.assertEqual(verdict["score"], 7)

    def test_prompt_for_vessel_asks_for_hollow(self):
        prompt = judge.judge_prompt_for("a ceramic mug with a handle")
        self.assertIn("must be open at the top and hollow inside", prompt)

    def test_prompt_for_table_does_not_ask_for_hollow(self):
        prompt = judge.judge_prompt_for("a simple wooden table with four legs")
        self.assertIn("do NOT ask for a hollow interior", prompt)

    def test_prompt_without_layout_has_no_geometry_facts(self):
        prompt = judge.judge_prompt_for("a simple wooden table with four legs")
        self.assertNotIn("Measured geometry facts", prompt)
        self.assertNotIn("upright:", prompt)

    def test_prompt_with_inverted_and_floating_layout_facts(self):
        layout = {
            "on_ground": True,
            "z_min": 0.0,
            "z_max": 1.0,
            "support": {"inverted_support": True},
            "floating_parts": [
                {"name": "Top", "gap": 0.2, "toward": "Leg0",
                 "move": "move Top down by 0.200 m to touch Leg0"},
            ],
            "overlaps": [],
        }
        prompt = judge.judge_prompt_for("a simple wooden table with four legs", layout)
        self.assertIn("Measured geometry facts", prompt)
        self.assertIn("trust these numbers", prompt)
        self.assertIn("z_min = 0.0 m", prompt)
        self.assertIn("on_ground: yes", prompt)
        self.assertIn("upright: no", prompt)
        self.assertIn("connected: no", prompt)
        self.assertIn("Top (move Top down by 0.200 m to touch Leg0)", prompt)
        self.assertIn("no two parts overlap", prompt)
        self.assertIn("never claim the opposite", prompt)

    def test_prompt_with_clean_layout_says_all_yes(self):
        layout = {
            "on_ground": True, "upright": True, "connected": True,
            "floating_parts": [], "overlaps": [{"a": "A", "b": "B"}],
        }
        prompt = judge.judge_prompt_for("a ceramic mug with a handle", layout)
        self.assertIn("on_ground: yes", prompt)
        self.assertIn("upright: yes", prompt)
        self.assertIn("connected: yes", prompt)
        self.assertIn("1 part pair(s) overlap", prompt)
        self.assertNotIn("upright: no", prompt)

    def test_layout_facts_from_full_report_and_compact_dict(self):
        report = {
            "layout": {
                "z_min": 0.0, "z_max": 0.78, "on_ground": True,
                "support": {"inverted_support": False},
                "floating_parts": [], "overlaps": [],
            }
        }
        facts = judge.layout_facts(report)
        self.assertTrue(facts["on_ground"])
        self.assertTrue(facts["upright"])
        self.assertTrue(facts["connected"])
        compact = {"on_ground": False, "upright": True, "connected": True, "floating_parts": []}
        facts = judge.layout_facts(compact)
        self.assertFalse(facts["on_ground"])
        self.assertIsNone(facts["z_min"])
        self.assertIsNone(judge.layout_facts({}))
        self.assertIsNone(judge.layout_facts(None))

    def test_judge_renders_sends_layout_facts_to_model(self):
        captured = {}

        class _Resp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self, *args):
                reply = '{"matches": false, "score": 3, "problems": ["upside down"], "fix": "turn it"}'
                return json.dumps({"choices": [{"message": {"content": reply}}]}).encode("utf-8")

        def fake_urlopen(request, timeout=0):
            captured["payload"] = json.loads(request.data.decode("utf-8"))
            return _Resp()

        layout = {
            "on_ground": True, "support": {"inverted_support": True},
            "floating_parts": [], "overlaps": [],
        }
        with tempfile.TemporaryDirectory() as tmp, mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            render = os.path.join(tmp, "front.png")
            with open(render, "wb") as handle:
                handle.write(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + b"\x00" * 17
                             + b"\x00\x00\x00\x00IEND\xaeB`\x82")
            verdict = judge.judge_renders("a table", [render], "http://x/v1", "vision", layout=layout)
        self.assertIsNone(verdict["error"])
        self.assertFalse(verdict["matches"])
        system = captured["payload"]["messages"][0]["content"]
        self.assertIn("Measured geometry facts", system)
        self.assertIn("upright: no", system)
        self.assertIn("do NOT ask for a hollow interior", system)


class SignatureTests(unittest.TestCase):
    def test_same_report_same_signature(self):
        a = {"error": None, "checks": {"watertight": False}, "warnings": ["w"], "dimensions": [1, 1, 1]}
        b = {"error": None, "checks": {"watertight": False}, "warnings": ["w"], "dimensions": [1, 1, 1]}
        self.assertEqual(loop.signature(a), loop.signature(b))

    def test_different_warning_gives_different_signature(self):
        a = {"error": None, "checks": {"watertight": False}, "warnings": ["w1"], "dimensions": [1, 1, 1]}
        b = {"error": None, "checks": {"watertight": False}, "warnings": ["w2"], "dimensions": [1, 1, 1]}
        self.assertNotEqual(loop.signature(a), loop.signature(b))


class RunReportTests(unittest.TestCase):
    def test_parse_report_between_markers(self):
        report = {"ok": True, "checks": {"watertight": True}}
        output = "noise\n" + run.MARK_BEGIN + "\n" + json.dumps(report) + "\n" + run.MARK_END + "\nnoise"
        self.assertEqual(run.parse_report(output), report)

    def test_parse_report_missing_markers(self):
        self.assertIsNone(run.parse_report("just some log output"))


if __name__ == "__main__":
    unittest.main()

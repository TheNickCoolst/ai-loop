"""JSON contract tests for every CLI --json output, without Blender or network.

Each test runs a tool's main() with mocked streams/backends, parses stdout with
the strict cli_util JSON reader, and compares the exact key set with the table
in README.md. If a tool adds or removes a key, the README table and this test
must change together.
"""

import contextlib
import io
import json
import os
import re
import sys
import tempfile
import types
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import batch_preflight  # noqa: E402
import cli_util  # noqa: E402
import from_text  # noqa: E402
import judge  # noqa: E402
import loop  # noqa: E402
import run  # noqa: E402

VALID_PNG = (b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + b"\x00" * 17
             + b"\x00\x00\x00\x00IEND\xaeB`\x82")


def _report():
    return {
        "ok": True,
        "error": None,
        "error_stage": None,
        "error_type": None,
        "objects": ["Box"],
        "vertices": 8,
        "faces": 6,
        "triangles": 12,
        "dimensions": [1.0, 1.0, 1.0],
        "materials": 0,
        "loose_parts": 1,
        "non_manifold_edges": 0,
        "boundary_edges": 0,
        "checks": {
            "has_mesh": True,
            "watertight": True,
            "no_loose_vertices": True,
            "on_ground": True,
            "upright": True,
            "connected": True,
        },
        "layout": {
            "z_min": 0.0,
            "z_max": 1.0,
            "on_ground": True,
            "upright": True,
            "connected": True,
            "overlaps": [],
            "floating_parts": [],
            "support": {"inverted_support": False},
        },
        "warnings": [],
        "renders": [],
        "blend": "",
        "seconds": 0.1,
    }


def _run_output(report):
    return "noise\n" + run.MARK_BEGIN + "\n" + json.dumps(report) + "\n" + run.MARK_END + "\nnoise\n"


def _call(module, argv, patches=()):
    with contextlib.ExitStack() as stack:
        for patch in patches:
            stack.enter_context(patch)
        stack.enter_context(mock.patch.object(sys, "argv", argv))
        out = io.StringIO()
        err = io.StringIO()
        stack.enter_context(contextlib.redirect_stdout(out))
        stack.enter_context(contextlib.redirect_stderr(err))
        try:
            code = module.main()
        except SystemExit as exc:
            code = exc.code if isinstance(exc.code, int) else exc
    return code, out.getvalue(), err.getvalue()


def _read_contract():
    text = cli_util.read_utf8_text(os.path.join(ROOT, "README.md"))
    contract = {}
    in_contract = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped == "## JSON output contract":
            in_contract = True
            continue
        if in_contract and stripped.startswith("## "):
            break
        if not in_contract or not stripped.startswith("|"):
            continue
        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        if len(cells) != 4 or "`" not in cells[0] or "`" not in cells[1]:
            continue
        tool_match = re.search(r"`([^`]+)`", cells[0])
        output_match = re.search(r"`([^`]+)`", cells[1])
        if not tool_match or not output_match:
            continue
        keys = set(re.findall(r"`([^`]+)`", cells[3]))
        contract[(tool_match.group(1), output_match.group(1))] = keys
    return contract


def _read_error_contract():
    text = cli_util.read_utf8_text(os.path.join(ROOT, "README.md"))
    contract = {}
    in_contract = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped == "### JSON error cases":
            in_contract = True
            continue
        if in_contract and stripped.startswith("#"):
            break
        if not in_contract or not stripped.startswith("|"):
            continue
        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        if len(cells) != 5 or "`" not in cells[0] or "`" not in cells[2]:
            continue
        tool_match = re.search(r"`([^`]+)`", cells[0])
        exit_match = re.search(r"(\d+)", cells[2])
        output_match = re.search(r"`([^`]+)`", cells[3])
        if not tool_match or not exit_match or not output_match:
            continue
        required = set(re.findall(r"`([^`]+)`", cells[4]))
        contract[(tool_match.group(1), cells[1])] = {
            "exit_code": int(exit_match.group(1)),
            "output": output_match.group(1),
            "required": required,
        }
    return contract


class JsonContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.contract = _read_contract()
        cls.error_contract = _read_error_contract()

    def _assert_contract(self, key, parsed):
        self.assertIn(key, self.contract, f"README contract row missing: {key}")
        self.assertEqual(set(parsed), self.contract[key], f"keys differ for {key}")
        json.dumps(parsed, allow_nan=False)

    def _parse(self, text):
        self.assertTrue(text.strip(), "no JSON on stdout")
        try:
            data = cli_util.decode_json(text, require_object=True)
        except ValueError as exc:
            self.fail(f"stdout is not one strict JSON object: {exc}: {text!r}")
        return data

    def test_readme_table_lists_every_documented_output(self):
        expected = {
            ("run.py", "run"),
            ("run.py", "preflight (run.py)"),
            ("loop.py", "loop"),
            ("loop.py", "preflight (loop.py)"),
            ("from_text.py", "from_text"),
            ("judge.py", "judge (no verdict)"),
            ("judge.py", "judge (with verdict)"),
            ("batch_preflight.py", "batch_preflight"),
            ("batch_preflight.py", "batch_preflight (error)"),
        }
        self.assertEqual(set(self.contract), expected)
        for key, keys in self.contract.items():
            self.assertIn("stage", keys, key)
            self.assertGreaterEqual(len(keys), 7, key)

    def test_run_json_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = os.path.join(tmp, "model.py")
            with open(script, "w", encoding="utf-8") as handle:
                handle.write("import bpy\n")
            out = os.path.join(tmp, "out")
            patches = [
                mock.patch.object(run, "find_blender", return_value="/bin/blender"),
                mock.patch.object(run, "_run_blender_process", return_value=(0, _run_output(_report()), None, False)),
            ]
            code, stdout, _ = _call(run, ["run.py", script, "--out", out, "--json"], patches)
            self.assertEqual(code, 0)
            self._assert_contract(("run.py", "run"), self._parse(stdout))

            code, stdout, _ = _call(run, ["run.py", os.path.join(tmp, "missing.py"), "--out", out, "--json"])
            self.assertEqual(code, 1)
            self._assert_contract(("run.py", "run"), self._parse(stdout))

            code, stdout, _ = _call(
                run, ["run.py", script, "--out", out, "--diagnose-only", "--json"], patches
            )
            self.assertEqual(code, 0)
            self._assert_contract(("run.py", "preflight (run.py)"), self._parse(stdout))

            code, stdout, _ = _call(
                run, ["run.py", os.path.join(tmp, "missing.py"), "--out", out, "--diagnose-only", "--json"]
            )
            self.assertEqual(code, 1)
            self._assert_contract(("run.py", "preflight (run.py)"), self._parse(stdout))

    def test_loop_json_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = os.path.join(tmp, "model.py")
            with open(script, "w", encoding="utf-8") as handle:
                handle.write("import bpy\n")
            out = os.path.join(tmp, "loop-out")
            patches = [mock.patch.object(loop, "run_round", return_value=json.loads(json.dumps(_report())))]
            code, stdout, _ = _call(
                loop, ["loop.py", script, "--out", out, "--fixer", "rules", "--max-rounds", "2", "--json"], patches
            )
            self.assertEqual(code, 0)
            self._assert_contract(("loop.py", "loop"), self._parse(stdout))

            code, stdout, _ = _call(loop, ["loop.py", os.path.join(tmp, "missing.py"), "--json"])
            self.assertEqual(code, 1)
            self._assert_contract(("loop.py", "loop"), self._parse(stdout))

            preflight_out = os.path.join(tmp, "preflight-out")
            code, stdout, _ = _call(
                loop,
                ["loop.py", script, "--out", preflight_out, "--diagnose-only", "--json"],
                patches,
            )
            self.assertEqual(code, 0)
            self._assert_contract(("loop.py", "preflight (loop.py)"), self._parse(stdout))

            broken = _report()
            broken["checks"]["on_ground"] = False
            broken["layout"]["on_ground"] = False
            broken["layout"]["floating_parts"] = [{"name": "Box", "gap": 0.2, "move": "move Box down by 0.200 m"}]
            broken_patches = [mock.patch.object(loop, "run_round", return_value=broken)]
            code, stdout, _ = _call(
                loop,
                ["loop.py", script, "--out", os.path.join(tmp, "preflight-fail"), "--diagnose-only", "--json"],
                broken_patches,
            )
            self.assertEqual(code, 1)
            self._assert_contract(("loop.py", "preflight (loop.py)"), self._parse(stdout))

    def test_judge_json_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            renders = os.path.join(tmp, "renders")
            os.makedirs(renders)
            for name in ("front.png", "right.png", "back.png", "iso.png"):
                with open(os.path.join(renders, name), "wb") as handle:
                    handle.write(VALID_PNG)
            env = {"BLENDER_AI_VISION_URL": "", "BLENDER_AI_VISION_MODEL": ""}
            with mock.patch.dict(os.environ, env, clear=False):
                code, stdout, _ = _call(judge, ["judge.py", "a mug", renders, "--json"])
            self.assertEqual(code, 1)
            self._assert_contract(("judge.py", "judge (no verdict)"), self._parse(stdout))

            good = {"matches": True, "score": 9, "problems": [], "fix": "", "model": "vision", "error": None}
            patches = [mock.patch.object(judge, "judge_renders", return_value=good)]
            code, stdout, _ = _call(
                judge,
                ["judge.py", "a mug", renders, "--url", "http://x/v1", "--model", "vision", "--json"],
                patches,
            )
            self.assertEqual(code, 0)
            self._assert_contract(("judge.py", "judge (with verdict)"), self._parse(stdout))

            bad = {"error": "judge endpoint failed: boom"}
            patches = [mock.patch.object(judge, "judge_renders", return_value=bad)]
            code, stdout, _ = _call(
                judge,
                ["judge.py", "a mug", renders, "--url", "http://x/v1", "--model", "vision", "--json"],
                patches,
            )
            self.assertEqual(code, 1)
            self._assert_contract(("judge.py", "judge (with verdict)"), self._parse(stdout))

    def test_from_text_json_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "text-out")
            fake_proc = types.SimpleNamespace(returncode=0, stdout="", stderr="")
            patches = [
                mock.patch.object(from_text, "generate_script", return_value=("import bpy\n", None)),
                mock.patch.object(from_text.subprocess, "run", return_value=fake_proc),
            ]
            code, stdout, _ = _call(
                from_text,
                [
                    "from_text.py", "a mug", "--out", out,
                    "--llm-url", "http://x/v1", "--llm-model", "m", "--json",
                ],
                patches,
            )
            self.assertEqual(code, 0)
            self._assert_contract(("from_text.py", "from_text"), self._parse(stdout))

            code, stdout, _ = _call(
                from_text,
                [
                    "from_text.py", "a mug", "--out", out, "--timeout", "0",
                    "--llm-url", "http://x/v1", "--llm-model", "m", "--json",
                ],
            )
            self.assertEqual(code, 1)
            self._assert_contract(("from_text.py", "from_text"), self._parse(stdout))

    def test_batch_preflight_json_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = os.path.join(tmp, "model.py")
            with open(script, "w", encoding="utf-8") as handle:
                handle.write("import bpy\n")
            out = os.path.join(tmp, "preflight-out")

            def ok_script(script_path, out_dir, **kwargs):
                result = {"stage": "preflight", "ok": True, "failed": [], "checks": {},
                          "error": None, "warnings": [], "layout": {}, "dimensions": []}
                result["script"] = script_path
                return result

            patches = [mock.patch.object(batch_preflight, "preflight_script", side_effect=ok_script)]
            code, stdout, _ = _call(
                batch_preflight,
                ["batch_preflight.py", script, "--out", out, "--json"],
                patches,
            )
            self.assertEqual(code, 0)
            self._assert_contract(("batch_preflight.py", "batch_preflight"), self._parse(stdout))

            def bad_script(script_path, out_dir, **kwargs):
                result = ok_script(script_path, out_dir)
                result["ok"] = False
                result["failed"] = ["connected"]
                return result

            patches = [mock.patch.object(batch_preflight, "preflight_script", side_effect=bad_script)]
            code, stdout, _ = _call(
                batch_preflight,
                ["batch_preflight.py", script, "--out", out, "--json"],
                patches,
            )
            self.assertEqual(code, 1)
            self._assert_contract(("batch_preflight.py", "batch_preflight"), self._parse(stdout))

            code, stdout, _ = _call(
                batch_preflight,
                ["batch_preflight.py", os.path.join(tmp, "nope-*.py"), "--json"],
            )
            self.assertEqual(code, 1)
            self._assert_contract(("batch_preflight.py", "batch_preflight (error)"), self._parse(stdout))

            code, stdout, _ = _call(
                batch_preflight,
                ["batch_preflight.py", "--jobs", "0", "--json"],
            )
            self.assertEqual(code, 1)
            self._assert_contract(("batch_preflight.py", "batch_preflight (error)"), self._parse(stdout))

    def test_error_cases_match_documented_exit_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = os.path.join(tmp, "model.py")
            with open(script, "w", encoding="utf-8") as handle:
                handle.write("import bpy\n")
            missing = os.path.join(tmp, "missing.py")
            out = os.path.join(tmp, "out")
            renders = os.path.join(tmp, "renders")
            os.makedirs(renders)
            for name in ("front.png", "right.png", "back.png", "iso.png"):
                with open(os.path.join(renders, name), "wb") as handle:
                    handle.write(VALID_PNG)
            timeout_report = json.loads(json.dumps(_report()))
            timeout_report.update({
                "ok": False,
                "error": "Blender timed out after 1s, killed (exit code -15)",
                "checks": {},
                "warnings": [],
                "objects": [],
                "renders": [],
            })
            timeout_proc = (-15, "partial log", "Blender timed out after 1s, killed (exit code -15)", True)

            def run_timeout():
                patches = [
                    mock.patch.object(run, "find_blender", return_value="/bin/blender"),
                    mock.patch.object(run, "_run_blender_process", return_value=timeout_proc),
                ]
                return _call(run, ["run.py", script, "--out", out, "--timeout", "1", "--json"], patches)

            def loop_timeout():
                patches = [mock.patch.object(loop, "run_round", return_value=timeout_report)]
                return _call(
                    loop,
                    ["loop.py", script, "--out", os.path.join(tmp, "loop-out"),
                     "--fixer", "rules", "--max-rounds", "2", "--json"],
                    patches,
                )

            def judge_timeout():
                patches = [mock.patch.object(judge, "judge_renders", return_value={"error": "judge endpoint failed: timed out"})]
                return _call(
                    judge,
                    ["judge.py", "a mug", renders, "--url", "http://x/v1", "--model", "vision", "--json"],
                    patches,
                )

            def from_text_timeout():
                fake_proc = types.SimpleNamespace(
                    returncode=1, stdout='{"stage": "loop", "error": "Blender timed out after 1s"}', stderr=""
                )
                patches = [
                    mock.patch.object(from_text, "generate_script", return_value=("import bpy\n", None)),
                    mock.patch.object(from_text.subprocess, "run", return_value=fake_proc),
                ]
                return _call(
                    from_text,
                    ["from_text.py", "a mug", "--out", os.path.join(tmp, "text-out"),
                     "--llm-url", "http://x/v1", "--llm-model", "m", "--json"],
                    patches,
                )

            def batch_timeout():
                def timed_out(script_path, out_dir, **kwargs):
                    return {
                        "script": script_path, "ok": False, "failed": ["timeout"],
                        "checks": {}, "error": "timeout", "warnings": [], "layout": {},
                    }
                patches = [mock.patch.object(batch_preflight, "preflight_script", side_effect=timed_out)]
                return _call(
                    batch_preflight,
                    ["batch_preflight.py", script, "--out", os.path.join(tmp, "batch-out"), "--json"],
                    patches,
                )

            def from_text_config_error():
                return _call(
                    from_text,
                    ["from_text.py", "a mug", "--out", os.path.join(tmp, "text-config-out"), "--json"],
                    [mock.patch.dict(os.environ, {"BLENDER_AI_LLM_URL": "", "BLENDER_AI_LLM_MODEL": ""}, clear=False)],
                )

            cases = {
                ("run.py", "missing input file"): lambda: _call(
                    run, ["run.py", missing, "--out", out, "--json"]
                ),
                ("run.py", "broken arguments"): lambda: _call(
                    run, ["run.py", script, "--out", out, "--res", "abc", "--json"]
                ),
                ("run.py", "timeout"): run_timeout,
                ("loop.py", "missing input file"): lambda: _call(
                    loop, ["loop.py", missing, "--json"]
                ),
                ("loop.py", "broken arguments"): lambda: _call(
                    loop, ["loop.py", script, "--out", out, "--res", "abc", "--json"]
                ),
                ("loop.py", "timeout"): loop_timeout,
                ("loop.py", "invalid keep-rounds"): lambda: _call(
                    loop,
                    ["loop.py", script, "--out", out, "--keep-rounds", "0", "--json"],
                ),
                ("loop.py", "invalid max-rounds"): lambda: _call(
                    loop,
                    ["loop.py", script, "--out", out, "--max-rounds", "0", "--json"],
                ),
                ("judge.py", "missing input file"): lambda: _call(
                    judge,
                    ["judge.py", "a mug", os.path.join(tmp, "no-renders"),
                     "--url", "http://x/v1", "--model", "vision", "--json"],
                ),
                ("judge.py", "broken arguments"): lambda: _call(
                    judge, ["judge.py", "--json"],
                    [mock.patch.dict(os.environ, {"BLENDER_AI_VISION_MODEL": ""}, clear=False)],
                ),
                ("judge.py", "timeout"): judge_timeout,
                ("from_text.py", "missing input/config"): from_text_config_error,
                ("from_text.py", "broken arguments"): lambda: _call(
                    from_text,
                    ["from_text.py", "a mug", "--out", out, "--timeout", "0",
                     "--llm-url", "http://x/v1", "--llm-model", "m", "--json"],
                ),
                ("from_text.py", "invalid keep-rounds"): lambda: _call(
                    from_text,
                    ["from_text.py", "a mug", "--out", out, "--keep-rounds", "0", "--json"],
                ),
                ("from_text.py", "invalid max-rounds"): lambda: _call(
                    from_text,
                    ["from_text.py", "a mug", "--out", out, "--max-rounds", "0", "--json"],
                ),
                ("from_text.py", "timeout"): from_text_timeout,
                ("batch_preflight.py", "missing input file"): lambda: _call(
                    batch_preflight,
                    ["batch_preflight.py", os.path.join(tmp, "nope-*.py"), "--json"],
                ),
                ("batch_preflight.py", "broken arguments"): lambda: _call(
                    batch_preflight, ["batch_preflight.py", "--jobs", "abc", "--json"]
                ),
                ("batch_preflight.py", "timeout"): batch_timeout,
            }

            self.assertEqual(set(self.error_contract), set(cases))
            for key, spec in self.error_contract.items():
                with self.subTest(case=key):
                    code, stdout, _stderr = cases[key]()
                    self.assertIsInstance(code, int)
                    self.assertEqual(code, spec["exit_code"])
                    parsed = self._parse(stdout)
                    self._assert_contract((key[0], spec["output"]), parsed)
                    self.assertIn("error", parsed)
                    self.assertIsInstance(parsed["error"], str)
                    self.assertTrue(parsed["error"].strip())
                    if "blender_returncode" in spec["required"]:
                        self.assertIsNotNone(parsed["blender_returncode"])

    def test_loop_validation_broken_arguments_are_json_too(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = os.path.join(tmp, "model.py")
            with open(script, "w", encoding="utf-8") as handle:
                handle.write("import bpy\n")
            for extra in (["--timeout", "0"], ["--min-score", "11"]):
                with self.subTest(extra=extra):
                    code, stdout, _ = _call(
                        loop, ["loop.py", script, "--out", os.path.join(tmp, "out"), *extra, "--json"]
                    )
                    self.assertEqual(code, 1)
                    parsed = self._parse(stdout)
                    self._assert_contract(("loop.py", "loop"), parsed)
                    self.assertTrue(parsed["error"])


if __name__ == "__main__":
    unittest.main()

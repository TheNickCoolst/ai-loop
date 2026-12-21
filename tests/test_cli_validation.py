"""CLI boundary validation tests for loop.py, from_text.py and run.py (no Blender)."""

import importlib.util
import io
import os
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


loop = _load("ai_cli_loop", "loop.py")
from_text = _load("ai_cli_from_text", "from_text.py")
run = _load("ai_cli_run", "run.py")

SCRIPT = "import bpy\nbpy.ops.mesh.primitive_cube_add()\n"


class LoopValidateArgsTests(unittest.TestCase):
    def _valid(self, **overrides):
        values = {
            "max_rounds": 5, "timeout": 300, "res": 512, "samples": 16,
            "target_size": 1.0, "min_score": 7,
        }
        values.update(overrides)
        return types.SimpleNamespace(**values)

    def test_valid_boundaries_pass(self):
        loop.validate_args(self._valid())
        loop.validate_args(self._valid(max_rounds=1, timeout=1, res=1, samples=1,
                                      target_size=0.001, min_score=1))
        loop.validate_args(self._valid(min_score=10))

    def test_non_positive_values_are_rejected_with_flag_name(self):
        cases = [
            ("max_rounds", 0, "--max-rounds"),
            ("max_rounds", -2, "--max-rounds"),
            ("timeout", 0, "--timeout"),
            ("timeout", -5, "--timeout"),
            ("res", 0, "--res"),
            ("res", -64, "--res"),
            ("samples", 0, "--samples"),
            ("samples", -1, "--samples"),
            ("target_size", 0.0, "--target-size"),
            ("target_size", -1.5, "--target-size"),
        ]
        for name, value, flag in cases:
            with self.subTest(name=name, value=value):
                with self.assertRaises(SystemExit) as ctx:
                    loop.validate_args(self._valid(**{name: value}))
                message = str(ctx.exception)
                self.assertIn(flag, message)
                self.assertIn("greater than 0", message)

    def test_min_score_outside_one_to_ten_is_rejected(self):
        for value in (0, -1, 11, 99):
            with self.subTest(value=value):
                with self.assertRaises(SystemExit) as ctx:
                    loop.validate_args(self._valid(min_score=value))
                message = str(ctx.exception)
                self.assertIn("--min-score", message)
                self.assertIn("between 1 and 10", message)

    def test_loop_main_rejects_bad_values_before_blender(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = os.path.join(tmp, "model.py")
            with open(script, "w", encoding="utf-8") as handle:
                handle.write(SCRIPT)
            cases = [
                (["--max-rounds", "0"], "--max-rounds"),
                (["--timeout", "-3"], "--timeout"),
                (["--res", "0"], "--res"),
                (["--samples", "-2"], "--samples"),
                (["--target-size", "0"], "--target-size"),
                (["--min-score", "11"], "--min-score"),
            ]
            for extra, flag in cases:
                with self.subTest(flag=flag):
                    argv = ["loop.py", script, "--fixer", "rules", *extra]
                    with mock.patch.object(loop.sys, "argv", argv), \
                            mock.patch.object(loop, "run_round",
                                              side_effect=AssertionError("must not run Blender")), \
                            redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                        with self.assertRaises(SystemExit) as ctx:
                            loop.main()
                    self.assertIn(flag, str(ctx.exception))

    def test_diagnose_only_rejects_bad_res(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = os.path.join(tmp, "model.py")
            with open(script, "w", encoding="utf-8") as handle:
                handle.write(SCRIPT)
            argv = ["loop.py", script, "--diagnose-only", "--res", "0"]
            with mock.patch.object(loop.sys, "argv", argv), \
                    mock.patch.object(loop, "run_round",
                                      side_effect=AssertionError("must not run Blender")), \
                    redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    loop.main()
            self.assertIn("--res", str(ctx.exception))


class FromTextCliValidationTests(unittest.TestCase):
    def _main_with(self, extra):
        argv = ["from_text.py", "a mug", "--llm-url", "http://x/v1",
                "--llm-model", "m", *extra]
        env = {}
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch.object(from_text.sys, "argv", argv), \
                mock.patch.object(from_text, "generate_script",
                                  side_effect=AssertionError("must not call the model")), \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            from_text.main()

    def test_invalid_limits_are_rejected_before_model_calls(self):
        cases = [
            (["--max-rounds", "0"], "--max-rounds"),
            (["--timeout", "0"], "--timeout"),
            (["--res", "-1"], "--res"),
            (["--samples", "0"], "--samples"),
            (["--target-size", "0"], "--target-size"),
            (["--target-size", "-2"], "--target-size"),
            (["--min-score", "0"], "--min-score"),
            (["--min-score", "11"], "--min-score"),
        ]
        for extra, flag in cases:
            with self.subTest(flag=flag):
                with self.assertRaises(SystemExit) as ctx:
                    self._main_with(extra)
                self.assertIn(flag, str(ctx.exception))

    def test_valid_judge_score_bounds_are_accepted(self):
        # Validation passes; the run then stops because the fake generator returns no code.
        for score in ("1", "10"):
            with self.subTest(score=score), tempfile.TemporaryDirectory() as tmp:
                argv = [
                    "from_text.py", "a mug", "--out", os.path.join(tmp, "out"),
                    "--llm-url", "http://x/v1", "--llm-model", "m",
                    "--min-score", score,
                ]
                with mock.patch.dict(os.environ, {}, clear=True), \
                        mock.patch.object(from_text.sys, "argv", argv), \
                        mock.patch.object(from_text, "generate_script",
                                          return_value=(None, "no reply")), \
                        redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    rc = from_text.main()
                self.assertEqual(rc, 1)


class RunValidateArgsTests(unittest.TestCase):
    def _valid(self, **overrides):
        values = {"res": 512, "samples": 16, "timeout": 300}
        values.update(overrides)
        return types.SimpleNamespace(**values)

    def test_valid_boundaries_pass(self):
        run.validate_args(self._valid())
        run.validate_args(self._valid(res=1, samples=1, timeout=1))

    def test_non_positive_values_are_rejected_with_flag_name(self):
        cases = [
            ("res", 0, "--res"),
            ("res", -10, "--res"),
            ("samples", 0, "--samples"),
            ("samples", -1, "--samples"),
            ("timeout", 0, "--timeout"),
            ("timeout", -7, "--timeout"),
        ]
        for name, value, flag in cases:
            with self.subTest(name=name, value=value):
                with self.assertRaises(SystemExit) as ctx:
                    run.validate_args(self._valid(**{name: value}))
                message = str(ctx.exception)
                self.assertIn(flag, message)
                self.assertIn("greater than 0", message)

    def test_run_main_rejects_bad_values_before_finding_blender(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = os.path.join(tmp, "model.py")
            with open(script, "w", encoding="utf-8") as handle:
                handle.write(SCRIPT)
            cases = [
                (["--res", "0"], "--res"),
                (["--samples", "-1"], "--samples"),
                (["--timeout", "0"], "--timeout"),
            ]
            for extra, flag in cases:
                with self.subTest(flag=flag):
                    argv = ["run.py", script, *extra]
                    with mock.patch.object(run.sys, "argv", argv), \
                            mock.patch.object(run, "find_blender",
                                              side_effect=AssertionError("must not look up Blender")), \
                            redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                        with self.assertRaises(SystemExit) as ctx:
                            run.main()
                    self.assertIn(flag, str(ctx.exception))


if __name__ == "__main__":
    unittest.main()

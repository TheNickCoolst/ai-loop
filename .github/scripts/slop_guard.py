#!/usr/bin/env python3
"""Anti-AI-slop guard for pull requests.

Blocks common low-quality or unsafe patterns in changed lines and checks
GitHub Actions workflows for unsafe settings. Runs on a diff (default),
on explicit files, or on all tracked files. Exit code 1 = blocking finding.

Usage:
  python .github/scripts/slop_guard.py --base <git-ref>
  python .github/scripts/slop_guard.py --files path/to/file
  python .github/scripts/slop_guard.py --all
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path, PurePosixPath

IGNORE_MARK = "slop-ignore"
SKIP_DIRS = {
    "node_modules", ".git", "dist", "build", "out", "__pycache__", ".venv", "venv",
    ".dart_tool", ".pytest_cache", "Blender.app", "coverage", "htmlcov",
}
SKIP_NAMES = {"package-lock.json", "pubspec.lock", "pnpm-lock.yaml", "yarn.lock"}
SKIP_SUFFIXES = {
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".pdf", ".zip", ".gz", ".so",
    ".dylib", ".dll", ".db", ".sqlite", ".lock", ".gguf", ".blend", ".apk", ".jar",
    ".woff", ".woff2", ".ttf", ".mp3", ".mp4", ".wav", ".pyc",
}

PY_SUFFIXES = {".py"}
JS_SUFFIXES = {".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs"}
CODE_SUFFIXES = PY_SUFFIXES | JS_SUFFIXES | {
    ".dart", ".go", ".rs", ".java", ".kt", ".c", ".cc", ".cpp", ".h", ".hpp", ".cs",
    ".rb", ".php", ".sh",
}

# Neutral name on purpose: CodeQL's sensitive-data heuristic treats identifiers
# that contain "secret" as tainted sources, although only pattern names are reported.
HARDCODED_LITERAL_PATTERNS = [
    ("private key block", re.compile(r"-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----")),
    ("AWS access key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("GitHub token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("OpenAI/Anthropic-style key", re.compile(r"\bsk-(?:ant-)?[A-Za-z0-9_-]{20,}\b")),
    ("Slack token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
]

DEBUG_PATTERNS = [
    ("breakpoint()", re.compile(r"(?<![\w.])breakpoint\s*\(\s*\)")),  # slop-ignore: rule definition
    ("pdb.set_trace()", re.compile(r"\bpdb\.set_trace\s*\(")),  # slop-ignore: rule definition
    ("debugger statement", re.compile(r"^\s*debugger\s*;?\s*$")),
    ("debug print", re.compile(r"\bprint\s*\(\s*['\"](?:DEBUG|debug|XXX|HERE)\b")),  # slop-ignore: rule definition
]

WARNING_PATTERNS = [
    ("console.log/debug", re.compile(r"\bconsole\.(?:log|debug|trace)\s*\(")),
    ("unfinished marker", re.compile(r"\b(?:TODO|FIXME|XXX)\b")),  # slop-ignore: rule definition
]

CONFLICT_RE = re.compile(r"^(?:<<<<<<< |=======$|>>>>>>> )")
BARE_EXCEPT_RE = re.compile(r"^\s*except\s*:")
SILENT_EXCEPT_RE = re.compile(r"^\s*except\b[^#]*:\s*pass\s*(?:#.*)?$")
DYNAMIC_EXEC_RE = re.compile(r"(?<![\w.])(?:eval|exec|__import__)\s*\(")

WORKFLOW_SAFE_REF_RE = re.compile(r"^(?:[0-9a-f]{40}|v?\d+(?:\.\d+)*)$")
WORKFLOW_USES_RE = re.compile(r"\buses:\s*([^\s#]+)")
RUNS_ON_RE = re.compile(r"^\s*runs-on:\s*(.+?)\s*$")
CRON_RE = re.compile(r"cron:\s*['\"]?([^'\"\s]+(?:\s+[^'\"\s]+){4})")


def should_skip(path: str) -> bool:
    pure = PurePosixPath(path)
    if any(part in SKIP_DIRS for part in pure.parts):
        return True
    if pure.name in SKIP_NAMES:
        return True
    return pure.suffix.lower() in SKIP_SUFFIXES


def check_line(path: str, line: str) -> list[tuple[str, str, str]]:
    """Return findings (severity, rule, message) for one added line."""
    if IGNORE_MARK in line:
        return []
    findings: list[tuple[str, str, str]] = []
    if CONFLICT_RE.match(line):
        findings.append(("error", "conflict-marker", "merge conflict marker left in code"))
    for name, rx in HARDCODED_LITERAL_PATTERNS:
        if rx.search(line):
            findings.append(("error", "hardcoded-secret", f"possible hardcoded secret ({name})"))
    suffix = PurePosixPath(path).suffix.lower()
    if suffix in CODE_SUFFIXES:
        for name, rx in DEBUG_PATTERNS:
            if rx.search(line):
                findings.append(("error", "debug-leftover", f"debug code left in change ({name})"))
    if suffix in PY_SUFFIXES:
        if BARE_EXCEPT_RE.match(line):
            findings.append(("error", "bare-except", "bare `except:` hides real errors; catch a specific exception"))
        if SILENT_EXCEPT_RE.match(line):
            findings.append(("error", "silent-except", "exception is swallowed with `pass`; log or handle it"))
        if DYNAMIC_EXEC_RE.search(line):
            findings.append(("error", "dynamic-exec", "eval/exec/__import__ in new code; add `# slop-ignore` with a reason if needed"))
    if suffix in CODE_SUFFIXES:
        for name, rx in WARNING_PATTERNS:
            if rx.search(line):
                findings.append(("warning", "cleanup", f"{name} in added line"))
    return findings


def parse_added_lines(diff_text: str):
    """Yield (path, new_line_number, text) for added lines in a unified diff."""
    current: str | None = None
    new_line = 0
    for raw in diff_text.splitlines():
        if raw.startswith("+++ "):
            target = raw[4:].strip()
            current = target[2:] if target.startswith("b/") else None
            if target == "/dev/null":
                current = None
            continue
        if raw.startswith("--- "):
            continue
        if raw.startswith("@@"):
            match = re.search(r"\+(\d+)(?:,\d+)?", raw)
            if match:
                new_line = int(match.group(1))
            continue
        if current is None:
            continue
        if raw.startswith("+"):
            yield current, new_line, raw[1:]
            new_line += 1
        elif raw.startswith(" "):
            new_line += 1


def check_workflow_text(name: str, text: str) -> list[tuple[str, int, str, str]]:
    """Return (severity, line, rule, message) findings for a workflow file."""
    findings: list[tuple[str, int, str, str]] = []
    for number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if "pull_request_target" in stripped:
            findings.append(("error", number, "unsafe-trigger", "pull_request_target is forbidden; use pull_request"))
        if re.search(r"\bwrite-all\b", stripped):
            findings.append(("error", number, "broad-permissions", "write-all permissions are forbidden"))
        runner = RUNS_ON_RE.match(line)
        if runner:
            value = runner.group(1).split("#", 1)[0].strip()
            if "macos-" in value or "windows-" in value:
                findings.append(("warning", number, "costly-runner",
                                 f"{value} consumes more free Actions minutes than ubuntu-latest"))
            if "self-hosted" in value:
                findings.append(("warning", number, "self-hosted-runner",
                                 "needs an online self-hosted runner; use ubuntu-latest for automatic PR tests"))
        cron = CRON_RE.search(stripped)
        if cron:
            minute = cron.group(1).split()[0]
            if minute == "*" or minute.startswith("*/"):
                findings.append(("warning", number, "frequent-schedule",
                                 "cron runs more often than hourly and burns free Actions minutes"))
        match = WORKFLOW_USES_RE.search(stripped)
        if match:
            ref = match.group(1).strip("'\"")
            if ref.startswith("./"):
                continue
            if "@" not in ref:
                findings.append(("error", number, "unpinned-action", f"action {ref} has no @version"))
            else:
                version = ref.rsplit("@", 1)[1]
                if not WORKFLOW_SAFE_REF_RE.match(version):
                    findings.append(("error", number, "unpinned-action",
                                     f"action {ref} must use a version tag (v4) or commit SHA, not {version!r}"))
    return findings


def check_workflows(root: Path) -> list[dict]:
    wf_dir = root / ".github" / "workflows"
    problems: list[dict] = []
    if not wf_dir.is_dir():
        return problems
    for path in sorted(list(wf_dir.glob("*.yml")) + list(wf_dir.glob("*.yaml"))):
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            continue
        rel = path.relative_to(root).as_posix()
        for severity, line, rule, message in check_workflow_text(rel, text):
            problems.append({"file": rel, "line": line, "severity": severity, "rule": rule, "message": message})
    return problems


def _git(root: Path, *args: str) -> str:
    proc = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
    if proc.returncode != 0:
        raise SystemExit(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc.stdout


def scan_lines(root: Path, path: str, numbered_lines) -> list[dict]:
    problems: list[dict] = []
    if should_skip(path):
        return problems
    for number, line in numbered_lines:
        for severity, rule, message in check_line(path, line):
            problems.append({"file": path, "line": number, "severity": severity, "rule": rule, "message": message})
    return problems


def scan_diff(root: Path, base: str) -> list[dict]:
    diff = _git(root, "diff", "--unified=0", "--no-color", "--diff-filter=ACMR", base, "--")
    by_file: dict[str, list[tuple[int, str]]] = {}
    for path, number, text in parse_added_lines(diff):
        by_file.setdefault(path, []).append((number, text))
    problems: list[dict] = []
    for path, lines in by_file.items():
        problems.extend(scan_lines(root, path, lines))
    return problems


def scan_paths(root: Path, paths: list[str]) -> list[dict]:
    problems: list[dict] = []
    for rel in paths:
        if should_skip(rel):
            continue
        path = root / rel
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        numbered = list(enumerate(text.splitlines(), start=1))
        problems.extend(scan_lines(root, rel, numbered))
    return problems


def scan_all(root: Path) -> list[dict]:
    tracked = _git(root, "ls-files").splitlines()
    return scan_paths(root, tracked)


def collect(root: Path, base: str | None, files: list[str] | None, scan_everything: bool,
            check_flows: bool = True) -> list[dict]:
    problems: list[dict] = []
    if files:
        problems.extend(scan_paths(root, files))
    elif scan_everything:
        problems.extend(scan_all(root))
    else:
        problems.extend(scan_diff(root, base or "HEAD"))
    if check_flows:
        problems.extend(check_workflows(root))
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=".", help="repository root (default: current directory)")
    parser.add_argument("--base", default=None, help="git ref to diff against (default: HEAD working tree)")
    parser.add_argument("--files", nargs="*", default=None, help="check these files completely")
    parser.add_argument("--all", action="store_true", help="check all git-tracked files completely")
    parser.add_argument("--no-workflows", action="store_true", help="skip .github/workflows checks")
    parser.add_argument("--json", action="store_true", help="print findings as JSON")
    args = parser.parse_args(argv)

    root = Path(args.root).resolve()
    problems = collect(root, args.base, args.files, args.all, check_flows=not args.no_workflows)
    errors = [p for p in problems if p["severity"] == "error"]
    warnings = [p for p in problems if p["severity"] == "warning"]

    if args.json:
        print(json.dumps({"errors": len(errors), "warnings": len(warnings), "findings": problems}, indent=2))
    else:
        for item in problems:
            print(f"{item['file']}:{item['line']}: {item['severity']} [{item['rule']}] {item['message']}")
        print(f"slop guard: {len(errors)} error(s), {len(warnings)} warning(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())

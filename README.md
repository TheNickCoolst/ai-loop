# ai-loop — Blender build, check, render loop

A small prototype for AI-built Blender models:

1. A build script writes `bpy` code. It builds the model from primitives, bmesh and modifiers.
2. `run.py` starts Blender headless. It runs the build script in an empty scene.
3. `blender_harness.py` checks the mesh (watertight, loose parts, size, materials, world-space layout) and renders 4 views (front, right, back, iso).
4. You (or a vision model) look at the renders and the warnings, then change the build script. Repeat.

## Use

```sh
python3 ai-loop/run.py ai-loop/example_mug.py
python3 ai-loop/run.py path/to/model.py --out /tmp/mug --res 512 --samples 16
python3 ai-loop/run.py path/to/model.py --diagnose-only   # compact pre-flight JSON only
python3 ai-loop/run.py path/to/model.py --json            # one clean JSON summary
```

Options for `run.py`: `--out <dir>`, `--blender <path>`, `--res 512`, `--samples 16`, `--timeout 300`, `--diagnose-only`, `--json`.

Example scripts: `example_mug.py`, `example_open_plate.py`, `example_table.py`, `example_chair.py`, `example_lamp.py` and `example_bookshelf.py`. The table (tabletop + four legs), the chair (seat + four legs + backrest), the lamp (base + stem + shade) and the bookshelf (bottom plate + two side walls + back wall + three shelves) are clean multi-part reference models: grounded, upright and connected, with no overlaps. All six examples pass the batch pre-flight check.

Output in `ai-loop/out/<script name>/`:

- `renders/front.png`, `right.png`, `back.png`, `iso.png`
- `scene.blend`
- `report.json`

Exit code 0 means: the build script ran, the report is valid and all checks passed, and Blender exited with 0. Exit code 1 means: script error, crash, timeout, a failed check, a broken or missing report, a report that could not be written, or a non-zero Blender exit code. `run.py` removes an old `report.json` before the run, checks that the report JSON is an object, rejects non-finite numbers (`NaN`/`Infinity`), decodes Blender output with replacement for invalid UTF-8, and passes `--python-exit-code 1` to Blender. Blender runs in its own process group: after `--timeout` seconds `run.py` sends SIGTERM to the group, waits up to 1 s, then sends SIGKILL if needed, removes incomplete PNG files from the run's `renders` folder, and prints a clear error with the killed process exit code (`Blender timed out after Xs, killed (exit code ...)`) and exit code 1; no old or partial `report.json` is kept. `--res`, `--samples` and `--timeout` must be positive integers; invalid values stop before Blender is started. `--json` prints one clean JSON summary on stdout (with `failed`, `checks`, `error`, `layout`, `blender_returncode`); failures and broken reports stay valid JSON. In `--json` mode, invalid arguments, a missing script, missing Blender, an output-folder or report write error, subprocess/OS errors and decode errors also return valid JSON with exit 1 instead of a traceback or raw `SystemExit` text. `--diagnose-only` also prints JSON on failures and invalid arguments. `report.json` is written as strict JSON; non-finite values return a clear write error instead of invalid JSON.

## Build script contract

- The script runs in an empty scene. It can call `bpy.ops.wm.read_factory_settings(use_empty=True)` to be safe when run on its own.
- It creates mesh objects. Do not add cameras or lights; the harness adds its own.
- Keep model size realistic (meters). A mug is about 1 unit tall, a chair about 1 unit tall.

## Checks in `report.json`

- `checks.watertight` — no non-manifold edges (no holes, no edges with more than 2 faces).
- `checks.no_loose_vertices` — no vertices without edges.
- `checks.has_mesh` — at least one mesh object exists.
- `checks.on_ground` — the lowest point of the model touches the ground plane Z = 0 (tolerance: the larger of 1 cm and 2% of the model height). The model may not stand below the ground and may not float.
- `checks.upright` — the model does not stand upside down (support-base heuristic, see `layout.support`). True for models with fewer than 3 parts (a mug with a handle is not judged).
- `checks.connected` — no part floats: every connected group of parts (bounding-box contact with a small tolerance, same tolerance as for the ground) touches the ground or a grounded part. A tabletop hovering 20 cm above the legs or a handle hovering beside the mug fails here, even when the global `z_min` is 0.
- `loose_parts` — number of separate closed shells. A mug with a separate handle has 2. This is a warning, not a failure.
- `dimensions` — bounding box size in meters.
- `layout` — world-space numbers measured after the run (see below).
- `warnings` — plain text hints for the AI or the human.

### World-space layout (`layout` in `report.json`)

The harness measures the world-space bounding box of the whole model and of each separate part (shell), with object locations, rotations and scale included. `geometry_diag.py` turns this into numbers:

- `z_min`, `z_max`, `height` — lowest point, highest point and height in meters (Z is up, ground is Z = 0).
- `on_ground`, `below_ground`, `floating`, `ground_gap`, `ground_tolerance` — ground contact.
- `overlaps` — pairs of parts whose bounding boxes intersect: names, overlap volume in m³, the share of the smaller part (`ratio`) and its size relative to the larger part (`size_ratio`). Parts that only touch do not count. A warning is added only for a part that is mostly buried: `ratio` ≥ 60% and `size_ratio` ≤ 0.5, so a handle pushed into a mug wall (about 26% in the example mug) gives no alarm. Overlaps are always listed in `layout.overlaps` for the AI.
- `support` — support-base heuristic for models with 3 or more parts (table, chair, shelf): compares the summed footprint area of parts in the lowest 15% of the height (`bottom_area`, `bottom_parts`) with the highest 15% (`top_area`, `top_parts`). `inverted_support` is true when the bottom band is a big slab covering at least half the footprint and has at least 4x the area of the top band. A table has small legs at the bottom and a big top at the top; if the top slab is at the bottom and the legs point up, the model stands upside down and gets the warning `inverted_support`.
- `connectivity` — connected-components check between parts: `tolerance`, number of `components`, `grounded_components`.
- `floating_parts` — list of part groups that touch neither the ground nor a grounded part: `parts` / `name`, `toward` (nearest grounded part), `gap` in m, `gap_vector`, `axis`, `direction` and a ready-made hint `move` such as `move Top down by 0.200 m to touch Leg0` or `move Handle in -X by 0.150 m to touch MugBody`. When the whole model floats, the list stays empty and `checks.on_ground` reports it.
- `shells` — the bounding box (min / max) of up to 16 parts.

`loop.py` gives these numbers to the LLM fixer in the repair prompt (as text and inside the report JSON), so the model moves parts with real coordinates instead of guessing. When `inverted_support` is set, the prompt says `BAD (inverted_support): the model stands UPSIDE DOWN` and tells the model to turn it the right way up. When a part floats, the prompt says `BAD (floating_part)` and gives the gap and the exact move (`move Part X down by Y m` or the sideways direction) for every floating part. The `rules` fixer moves the model so its lowest point is at Z = 0 when `on_ground` fails; it cannot turn a model over or move single parts, so `upright` and `connected` stay open for the LLM fixer.

## Automatic repair loop

`loop.py` runs the build script, reads the report, changes the script and runs Blender again. It stops when all checks pass.

```sh
python3 ai-loop/loop.py ai-loop/example_open_plate.py
```

Fixers (`--fixer auto|rules|llm`):

- `rules` — offline and free. It repairs four problems:
  - open mesh → adds a Solidify modifier.
  - loose vertices or zero-area faces → cleans the mesh with bmesh.
  - wrong size → scales the model to `--target-size` (default 1.0 m).
  - model below or above the ground → moves all objects so the lowest point is at Z = 0.
  - floating parts → moves whole objects by the measured gap vector (`floating_parts[].gap_vector`), e.g. the tabletop down by 0.20 m onto the legs. It only does this when every shell of the moved object belongs to the floating part; a part of a multi-shell object (a floating handle of a mug) is left for the LLM fixer.
  The fix block saves its rules in `# auto-fix-state: {...}`, so a later round keeps fixes that already worked (for example Solidify or the ground shift) and adds new moves to earlier move vectors.
  It cannot repair a script error, a scene without a mesh, or a wrong shape. Then the loop stops with a message.
- `llm` — any OpenAI-compatible endpoint. The model gets the current script, the report JSON and the mesh rules, and returns a complete new script.

  ```sh
  BLENDER_AI_LLM_URL=http://localhost:11434/v1 BLENDER_AI_LLM_MODEL=qwen2.5-coder \
      python3 ai-loop/loop.py my_model.py --fixer llm
  ```

  Key (optional): `BLENDER_AI_LLM_KEY`. Works with a local Ollama server or any hosted OpenAI-compatible API. Without URL and model, `auto` falls back to `rules`.

Options: `--max-rounds 5`, `--keep-rounds 10` (alias `--keep`), `--target-size 1.0`, `--task "<text>"`, `--res 512`, `--samples 16`, `--timeout 300`, `--out <dir>`, `--fixer auto|rules|llm`, `--llm-url`, `--llm-model`, `--llm-key`, `--judge-url`, `--judge-model`, `--judge-key`, `--min-score 7`, `--diagnose-only`, `--json`.

Stop conditions: all checks pass, `--max-rounds` is reached, a round gives the same result as the round before, or the fixer has no fix.

Output in `ai-loop/out/<script name>-loop/`:

- `round_N/build.py`, `report.json`, `renders/`, `scene.blend` — one folder per round.
- `final.py` — the last script (the passing one if the loop succeeded).
- `history.json` — what failed, what the fixer did, and why the loop stopped.

Exit code 0: a round passed all checks and the artifacts were written. Exit code 1: stopped without success, or a report/history/final write failed.

`loop.py` removes old `history.json` and `final.py` before a run, reads the start script strictly as UTF-8 and reports unreadable start scripts with a clear error, checks that the `report.json` from `run.py` is a JSON object, handles non-dict `checks`, `layout`, `warnings` and non-dict judge verdicts in the failure path without crashing, and reports write errors for `current.py`, round `build.py`, `judge.json`, `final.py` and `history.json` cleanly. `rules_fixer.read_rule_state` sanitizes corrupt or mistyped `# auto-fix-state` JSON (bad booleans, target size, moves); `merge_floating_moves` and `floating_obj_moves` ignore malformed entries and non-finite vectors. `--json` prints one clean JSON summary on stdout (`stage: loop`, `ok`, `passed`, `fixer`, `judge_model`, `stop_reason`, `rounds`, `failed`, `checks`, `warnings`, `final_script`, `history`, `error`, `message`); round output and progress lines go to stderr, and config/input/output errors stay valid JSON with exit 1.

The original script is never changed.

### Output size and rotation

`run.py` and `batch_preflight.py` overwrite fixed file names (`report.json`, `scene.blend`, four renders per run) in their output folder, so repeated runs stay bounded. `judge.py` writes no files. `loop.py` and `from_text.py` keep one folder per round (`round_1`, `round_2`, ...); to cap disk use, `--keep-rounds N` (alias `--keep`; default 10) keeps at most N round folders in the output folder. Before each round and after the run, the oldest round folders by modification time (including stale `round_*` folders from earlier runs) are removed together with their renders, reports and files. The round that is currently running is protected, and the last round of the run is kept; `current.py`, `final.py`, `history.json` and the start script are never deleted. `from_text.py` accepts the same option and passes it to `loop.py`. `--keep-rounds`/`--keep` must be a positive integer; invalid values stop with a clear error before Blender runs.

### Pre-flight check: `--diagnose-only`

Both `run.py` and `loop.py` have a fast `--diagnose-only` mode. It runs Blender once and stops; no fixer, no LLM, no vision judge. It prints one compact JSON with the pre-flight checks and exits 0 (pass) or 1 (fail):

```json
{"stage": "preflight", "ok": true, "checks": {"build": true, "on_ground": true, "upright": true, "connected": true, "overlaps": true}, "failed": [], "layout": {"z_min": 0.0, "z_max": 0.98, "on_ground": true, "upright": true, "connected": true, "floating_parts": [], "overlap_pairs": 0, "deep_overlaps": []}, "warnings": [], "error": null, "dimensions": [1.0, 1.0, 0.98]}
```

- `build` — the script ran and created a mesh.
- `on_ground` — the lowest point touches Z = 0.
- `upright` — the model does not stand upside down (`inverted_support`).
- `connected` — no part floats (`floating_part`); floating parts are listed with their `move` hint.
- `overlaps` — no part is deeply buried in another part (same threshold as the overlap warning; the example mug handle passes). All overlapping pairs are counted in `overlap_pairs`.

`loop.py --diagnose-only` copies the script to `ai-loop/out/<script name>-preflight/preflight/build.py`, writes `report.json` and the renders next to it, and prints the same JSON. `loop.py --diagnose-only --json` prints one clean JSON document on stdout (no progress lines) with `stage: preflight`, `ok`, `checks`, `failed`, `layout`, `warnings`, `error`, `dimensions`, `script` and `out_dir`. A fast mocked integration test covers this path in `tests/test_e2e.py` (`LoopDiagnoseOnlyJsonTests`), and a real Blender check is in `tests/test_e2e_blender.py` (skipped when no Blender binary is found).

### Batch pre-flight over all examples

```sh
python3 ai-loop/batch_preflight.py                          # all ai-loop/example_*.py
python3 ai-loop/batch_preflight.py "my_models/*.py" --jobs 4 --json --out ai-loop/out/preflight
```

Options for `batch_preflight.py`: `--out <dir>`, `--res 128`, `--samples 4`, `--timeout 300`, `--jobs N`, `--blender <path>`, `--json`. `--diagnose-only` is passed through to `run.py`.

`batch_preflight.py` runs every matched script through `run.py --diagnose-only` (one Blender run each, no LLM, no vision call), prints one line per script (`OK` or `FAIL (connected)`) plus the warnings, or the full JSON with `--json`. `--jobs N` checks up to N scripts at the same time (default 1) and keeps the input order in the summary. Each script writes to its own output folder `<out>/<stem>`; scripts with the same file name would use the same folder, so the batch runs them one after another and never starts two Blender processes on the same output folder. Invalid glob patterns, directory targets, null bytes and invalid UTF-8 or non-finite JSON output from `run.py` are skipped or become failed results without crashing the batch. The JSON summary has `stage`, `ok`, `count`, `passed`, `jobs`, `failed` (script, failed checks, error when present), `scripts` (one full result object per script) and `error` (`null` when all passed, otherwise a short message). A timeout, broken/non-UTF-8/non-finite JSON, missing interpreter (`OSError`/`ValueError`) or an unexpected worker exception becomes a failed result for that script and does not stop the batch. `--jobs`, `--res`, `--samples` and `--timeout` must be positive integers; with `--json`, invalid values return one clean JSON error with exit 1 instead of raw argparse text. Exit code 0 when every script passes, 1 when one fails or nothing matched. `run.py` finds Blender via `--blender`, `BLENDER_BIN`, `Blender.app` next to `ai-loop/`, `/Applications/Blender.app` or `blender` in `PATH`.

`tests/test_batch_preflight.py` covers globs, invalid glob patterns, directory targets, timeouts, broken/non-UTF-8/non-finite JSON, missing interpreters, `ValueError`/subprocess start errors, worker exceptions, parallel `--jobs` (barrier test, mixed pass/fail/timeout, order preservation), CLI validation with clean `--json` errors, empty matches and exit codes with a mocked subprocess, plus real Blender smoke tests on `example_table.py` and all six examples with `--jobs 4`; they are skipped when no Blender binary is found. A parallel batch test with two `model.py` scripts in different folders checks that scripts with the same output folder run one after another.

CLI limits are validated in a shared `cli_util.py` (`require_positive`, `require_range`, `finite_number`) used by `loop.py`, `from_text.py`, `run.py` and `batch_preflight.py`. The same module holds the strict JSON/UTF-8 helpers (`_as_text`, `_reject_constant`, `_has_nonfinite`, `_json_safe`, `print_json`, `decode_json`, `read_utf8_text`, `write_utf8_text`, `read_utf8_json`, `write_utf8_json`), `png_problem` for complete PNG checks, and `retry_after_seconds` for HTTP `Retry-After` headers (seconds or date, capped at 60 s), shared by `run.py`, `loop.py`, `from_text.py`, `judge.py`, `batch_preflight.py` and `autopr.py` (also used by `geometry_diag.py`, `repair_prompts.py` and `blender_harness.py`). Existing error messages and API names stay unchanged; strict JSON reads reject non-finite values and UTF-8 reads/writes are strict, while `write_utf8_json(..., sanitize=True)` replaces non-finite floats with `null` for summaries and histories (`tests/test_cli_util.py`). The repair loop is split into small modules that `loop.py` re-exports for existing callers: `rules_fixer.py` (rules fixer and state block), `repair_prompts.py` (system prompt, `format_layout_prompt`, `build_user_prompt`), `llm_client.py` (`chat_completion`, `extract_code`) and `report_utils.py` (`passed`, `signature`, `print_round`). `tests/test_modules.py` covers those modules directly and checks the re-exports.

In `blender_harness.py`, world/engine/sample setup catches specific Blender exceptions and records a warning in the report instead of hiding it; a failure in build, analyze, render or save records a structured `error_stage` and `error_type` next to the traceback. `analyze_scene()` ignores non-finite vertex coordinates (and reports a warning), treats non-finite face areas as degenerate, and keeps bounding boxes and dimensions finite. `render_views()` guards the camera distance and field of view against zero, NaN and infinite values. `parse_args()` validates the build script path, output directory, resolution and samples with clear `SystemExit` messages (booleans, non-integers and values <= 0 are rejected; missing values use the defaults 512 and 16). `render_views()` normalizes resolution and samples strictly, adds a warning when a render writes no file or an empty file, and validates every render PNG (signature, `IHDR`, `IEND`): a partial, truncated or non-PNG render is not added to `report.renders`, gets a warning and is removed from disk. The report is written via `cli_util.write_utf8_json` as strict JSON with non-finite values replaced by `null`, and local float helpers are replaced by `cli_util._finite_number` and `cli_util.finite_number`. `tests/test_harness_units.py` covers these paths offline with fake bpy modules (including NaN/Infinity vertices, invalid CLI args and camera division-by-zero protection), and the real Blender tests check the error stages.

Edge cases in the judge and helpers: `judge.parse_verdict` accepts fenced or raw JSON with trailing commas, normalizes `matches` strings and clamps scores to 0..10 (invalid scores become 0); `judge_renders` returns an `error` field for unreadable render paths, empty or non-PNG render files and damaged or truncated PNG files, non-finite layout coordinates in the prompt, timeouts, HTTP errors, `http.client` protocol errors and broken reply bodies (`tests/test_judge.py`, `tests/test_errors.py`). `judge_renders` retries transient failures up to 5 attempts: retryable HTTP codes (including 429 with `Retry-After`), timeouts and network errors, empty or non-text judge replies and broken JSON replies; it stops at once on non-retryable HTTP errors such as 400. `llm_client.chat_completion` retries timeouts, protocol errors and retryable HTTP codes, and honors the `Retry-After` header on 429/5xx responses instead of the fixed backoff. `judge.parse_verdict` rejects non-text input, and the judge request payload is serialized with `allow_nan=False`. `judge.py --report` reads the report strictly as UTF-8 JSON and requires a JSON object; a broken or non-UTF-8 report, a non-object `layout` field, missing `--url`/`--model`, a missing render folder or missing render files become clean JSON errors with exit 1 instead of tracebacks or plain `SystemExit` text. `judge.py --json` prints one clean JSON summary on stdout (`stage: judge`, `ok`, `description`, `renders_dir`, `render_count`, `model`, `failed`, `error`, `message`, `matches`, `score`, `problems`, `fix`, plus the full `verdict`); without `--json` the CLI prints the verdict JSON or `{"error": ...}` with exit 1. `llm_client.chat_completion` checks that config has a text URL and model, only accepts http/https URLs, validates `temperature` with `cli_util.finite_number` and `max_tokens` as a positive integer, serializes the request with `allow_nan=False`, rejects empty or non-text prompts with a clear `RuntimeError`, retries timeouts and `http.client` protocol errors, rejects replies over 2 MB and empty/whitespace-only content, includes a truncated HTTP error body in its error message, and turns malformed JSON or malformed reply shapes into clear errors (`tests/test_modules.py`, `tests/test_errors.py`). `report_utils.passed` rejects non-dict reports, missing or non-dict `checks` and empty `checks={}`; `report_utils.signature` sanitizes non-finite and non-serializable values into strict JSON with `cli_util._json_safe` and `allow_nan=False`; `report_utils._safe_number` uses `cli_util.finite_number`. `rules_fixer.read_rule_state` parses the saved state strictly via `cli_util.decode_json`, and its float helpers use `cli_util.finite_number` (`tests/test_modules.py`). `repair_prompts.format_layout_prompt` and `build_user_prompt` accept malformed or non-dict reports, layouts, histories, verdicts and render lists without crashing, replace `NaN`/`Infinity` coordinates with `unknown` or `null`, and never emit non-finite JSON into the prompt (`tests/test_errors.py`). `repair_prompts` uses `cli_util.finite_number` instead of a local float check; extremely long build scripts (over 20,000 characters) and error blocks (over 4,000 characters) are cut with a clear marker (`... [build script truncated: N characters omitted] ...` and `... [error truncated: N characters omitted] ...`) while layout facts and normal scripts stay unchanged (`tests/test_modules.py`). `from_text.py` exits with a clear message when the output folder cannot be created and reports write failures cleanly. `geometry_diag.py` skips malformed or non-iterable shells, sanitizes non-finite or inverted bounding boxes, tolerances and layout options, and keeps `diagnose()`, `layout_warnings()` and `preflight_report()` safe for malformed/non-dict/non-finite inputs so every result stays strict JSON (`tests/test_edges.py`, `tests/test_geometry_properties.py`); its long helpers are split into small functions (`_normalize_bounds`, `_overlap_entry`, `_support_band_metrics`, `_connected_groups`, `_component_bounds`, `_closest_grounded`, `_floating_part`, `_safe_bbox`, `_listed_shells`, `_ground_warning`, `_support_warning`, `_floating_warnings`, `_overlap_warnings`, `_preflight_checks`, `_preflight_layout_facts`). `tests/test_geometry_properties.py` adds deterministic property tests: random overlap volumes match the analytic value and are symmetric, disjoint/touching boxes do not overlap, `find_overlaps` is order-independent, sorted and respects `limit`, floating boxes get sorted move hints, translation and mirroring preserve overlap/floating results, connectivity is monotone in tolerance, and random scenes always stay strict JSON with consistent summary fields.

`tests/test_consistency.py` checks that every long flag in this README exists in a script help output and that every help flag is documented here (external tool flags such as `llama-server --host` and `gh pr merge --squash` are excluded). It also checks that all six CLI scripts (`run.py`, `loop.py`, `from_text.py`, `batch_preflight.py`, `autopr.py`, `judge.py`) support `--json`, use the shared `cli_util.py` JSON/UTF-8 helpers without local duplicates, and document the strict judge `--report` behavior and the `loop.py --diagnose-only --json` integration test, and that this README documents strict JSON error handling for invalid CLI values, non-finite values, invalid UTF-8 and decode/OS errors. All `example_*.py` files must compile, carry a docstring and `import bpy`, avoid TODO/FIXME markers and bare `except:`, and be listed in this README.

`tests/test_run.py` covers `run.py` itself: `find_blender` lookup order, `parse_report` (including bytes, invalid UTF-8 and non-finite JSON rejection), strict `write_report`, `print_summary`, `--diagnose-only`, timeout and error handling, clean `--json` errors for invalid numeric args, missing script/Blender/output folder, subprocess decode/OS errors, and exit codes. A hanging fake Blender script writes a partial PNG and starts a child process; `run.py --timeout 1` kills the whole process group, reports the killed exit code in clean JSON, and removes the partial PNG. A real Blender test uses a script with `time.sleep(30)` and `--timeout 1` to check the same timeout path with the real binary. Its real Blender test runs `loop.py --fixer rules` on an open, floating plane script and checks that round 2 passes and `final.py` also passes `run.py`; it is skipped when no Blender binary is found.

`tests/test_loop.py` covers the loop, rule fixer edge cases, `--json` summaries (success, failed checks, build error, config/input/output errors, clean stdout/stderr split), corrupt existing `history.json`/stale artifacts, directory/write errors for `history.json`/`final.py`/`current.py`, unreadable start scripts, malformed rule state and malformed floating moves, `print_round` stream/malformed fields, and round-folder rotation with real files (oldest group deleted, current round protected, stale old `round_*` folders removed, `--keep-rounds`/`--keep` validation).

`tests/test_from_text.py` covers `from_text.py` offline: `slugify`, `generate_script` retries on HTTP/runtime errors and replies without code (including a custom log callback), the error exit when the model gives no script, `write_text_file` errors (including Unicode errors), the `request.txt` and `start.py` output files, the default `out/text-<slug>` folder, the judge key/URL fallback (`--judge-key`, `BLENDER_AI_VISION_KEY`, then the text LLM key), and `--json` summaries for success, loop/generation/config/output/loop-start failures, invalid CLI arguments, decode errors, non-UTF-8 loop output and `ValueError`/`OSError` start errors with clean stdout JSON and progress on stderr.

`tests/test_edges.py` covers geometry edge cases: flat models (zero height) and line models (zero footprint), zero-volume shells, shells without names, diagonal floating moves with one step per axis, multiple floating parts sorted by gap, malformed layout fields, and `preflight_report` with `None` / whitespace errors / non-dict entries.

`tests/test_harness.py` runs real Blender (skipped without a Blender binary) on harness edge cases: an empty scene, an empty mesh object (not watertight), two mesh objects plus a camera and a light, a loose vertex and a zero-area face, a build script that raises, and an output folder where `renders` cannot be created.

`tests/test_errors.py` covers error branches: non-UTF-8 process output from git/gh/git-less tools and child scripts (decoded with `errors="replace"`, no crash), `autopr.py` main exits (not a GitHub remote, no changes, missing patch, branch exists), HTTP failures in `loop.chat_completion` and `llm_client.chat_completion` (400 no retry, 500/429 retried with `Retry-After`, invalid JSON not retried, malformed JSON shapes, null content, empty choices, connection errors, read timeouts and `http.client` protocol errors), rejected empty/non-text prompts and non-text URL/model config, non-text `extract_code` inputs, `repair_prompts` malformed/NaN/Infinity layout and report edge cases, `from_text.py` non-UTF-8 loop output and `decode loop.py output` failures, `geometry_diag` malformed/non-finite `diagnose`/`layout_warnings`/`preflight_report` inputs, and `judge.judge_renders` with no renders, non-list render paths, missing URL/model, a missing render file, HTTP errors, protocol errors and non-JSON replies.

`tests/test_e2e_blender.py` is a hybrid end-to-end test (skipped without a Blender binary): a fake OpenAI HTTP server plays text LLM and vision judge, while real Blender runs the whole `from_text.py` -> `loop.py --fixer llm` path. It also runs `loop.py --fixer rules --json` directly on a floating cube (round 1 fails `on_ground` at `z_min = 1.75`, the rules fixer adds the ground shift, round 2 passes; `final.py`, `history.json` and the JSON summary are verified), runs a real LLM repair loop (`loop.py --fixer llm --json`) against a local `ThreadingHTTPServer` mock LLM on an open mesh (round 1 fails `watertight`, a real HTTP POST with a valid `chat_completion` payload returns the fixed script, round 2 passes; real render PNGs, `final.py`, `history.json`, the JSON summary and the Authorization header are verified), and runs `batch_preflight.py --json` over all six `example_*.py` files. A separate real-Blender pipeline test runs `from_text.py --json` with the judge enabled against the mock server, checks clean JSON on stdout, and then runs `judge.py --json` on the real round-2 renders with `--report`; the rendering path and both judge requests carry 4 real base64 PNGs as `image/png` data URLs. The mock-LLM path also covers the retry failures seen in live operation: a 429 response with `Retry-After`, a 503 response, an empty answer, broken JSON and a simulated timeout; the loop recovers and passes. The judge path has its own retry test against the same mock server: the vision judge first returns 503, an empty reply, broken JSON and a 429 with `Retry-After`, then a green verdict; the loop recovers in round 1 and the judge requests carry 4 real PNGs each. Case 1: round 1 builds a floating cube; real Blender and `geometry_diag` report `on_ground=false` with `z_min = 1.75 m`. The fake text model returns a fixed cube. Real Blender renders 4 real PNGs, the fake vision judge receives those 4 base64 PNGs plus the measured layout facts and returns a green verdict. Case 2: an upside-down table with one floating leg is measured by real Blender (`inverted_support`, floating part with move hint); the fake text model repairs it, the fake judge first rejects the fixed table with score 4, the rejection reaches the next repair prompt, the model returns thicker legs, and round 3 passes checks with judge score 9. `history.json` / `judge.json` / `final.py` record the passes.

`tests/test_cli_validation.py` covers CLI bounds: `--max-rounds`, `--timeout`, `--res`, `--samples` and `--target-size` must be greater than 0, and `--min-score` must be between 1 and 10 in `loop.py` and `from_text.py`; `run.py` checks `--res`, `--samples` and `--timeout`. Invalid values stop with a clear message before Blender, the model or the network is used.

## JSON output contract

Every CLI tool has a `--json` mode. Stdout contains exactly one strict JSON object (no `NaN`/`Infinity`, no extra text); progress lines go to stderr. The tables below are the contract and are checked by `tests/test_json_contract.py` against real CLI output without Blender. Values may be `null` when a field has no value; the listed keys are always present for that output.

The first table lists the keys and the normal exit codes (`0` on success, `1` on failure or error). The second table lists the error cases: missing input file, broken arguments (`--json` with invalid, missing or unknown options) and timeout abort. In every error case stdout is one strict JSON object with the listed keys, `error` is a non-empty string and the exit code is the listed number.

### JSON output keys

| Tool | Output | Exit code | Keys |
| --- | --- | --- | --- |
| `run.py` | `run` | `0` / `1` | `stage`, `script`, `out_dir`, `ok`, `failed`, `checks`, `error`, `error_stage`, `error_type`, `warnings`, `layout`, `renders`, `blender_returncode`, `seconds` |
| `run.py` | `preflight (run.py)` | `0` / `1` | `stage`, `script`, `out_dir`, `ok`, `checks`, `failed`, `layout`, `warnings`, `error`, `dimensions`, `blender_returncode` |
| `loop.py` | `loop` | `0` / `1` | `stage`, `script`, `out_dir`, `fixer`, `judge_model`, `ok`, `passed`, `stop_reason`, `rounds`, `failed`, `checks`, `warnings`, `final_script`, `history`, `error`, `message` |
| `loop.py` | `preflight (loop.py)` | `0` / `1` | `stage`, `script`, `out_dir`, `ok`, `checks`, `failed`, `layout`, `warnings`, `error`, `dimensions`, `blender_returncode` |
| `from_text.py` | `from_text` | `0` / `1` | `stage`, `description`, `out_dir`, `model`, `judge_model`, `start_script`, `loop_returncode`, `ok`, `failed`, `error`, `message` |
| `judge.py` | `judge (no verdict)` | `1` | `stage`, `ok`, `description`, `renders_dir`, `render_count`, `model`, `failed`, `error`, `message`, `matches`, `score`, `problems`, `fix` |
| `judge.py` | `judge (with verdict)` | `0` / `1` | `stage`, `ok`, `description`, `renders_dir`, `render_count`, `model`, `failed`, `error`, `message`, `matches`, `score`, `problems`, `fix`, `verdict` |
| `batch_preflight.py` | `batch_preflight` | `0` / `1` | `stage`, `ok`, `count`, `passed`, `jobs`, `failed`, `scripts`, `error` |
| `batch_preflight.py` | `batch_preflight (error)` | `1` | `stage`, `ok`, `count`, `passed`, `jobs`, `failed`, `scripts`, `error` |

### JSON error cases

| Tool | Error case | Exit code | Output | Required |
| --- | --- | --- | --- | --- |
| `run.py` | missing input file | `1` | `run` | `error` non-null |
| `run.py` | broken arguments | `1` | `run` | `error` non-null |
| `run.py` | timeout | `1` | `run` | `error` non-null, `blender_returncode` non-null |
| `loop.py` | missing input file | `1` | `loop` | `error` non-null |
| `loop.py` | broken arguments | `1` | `loop` | `error` non-null |
| `loop.py` | timeout | `1` | `loop` | `error` non-null |
| `loop.py` | invalid keep-rounds | `1` | `loop` | `error` non-null |
| `loop.py` | invalid max-rounds | `1` | `loop` | `error` non-null |
| `judge.py` | missing input file | `1` | `judge (no verdict)` | `error` non-null |
| `judge.py` | broken arguments | `1` | `judge (no verdict)` | `error` non-null |
| `judge.py` | timeout | `1` | `judge (with verdict)` | `error` non-null |
| `from_text.py` | missing input/config | `1` | `from_text` | `error` non-null |
| `from_text.py` | broken arguments | `1` | `from_text` | `error` non-null |
| `from_text.py` | invalid keep-rounds | `1` | `from_text` | `error` non-null |
| `from_text.py` | invalid max-rounds | `1` | `from_text` | `error` non-null |
| `from_text.py` | timeout | `1` | `from_text` | `error` non-null |
| `batch_preflight.py` | missing input file | `1` | `batch_preflight (error)` | `error` non-null |
| `batch_preflight.py` | broken arguments | `1` | `batch_preflight (error)` | `error` non-null |
| `batch_preflight.py` | timeout | `1` | `batch_preflight` | `error` non-null |

## Build from a text description

`from_text.py` builds a model from a text description. It needs a language model. The first prompt asks for a correct layout (stands on Z = 0, right way up, no floating part). The repair loop passes the measured layout facts and the vision judge to every round: `tests/test_e2e.py` runs this full cycle against a local fake OpenAI server (text LLM + vision judge, Blender mocked) from a broken layout in round 1 to a passing model in round 2.

The vision judge (`judge.py`, used by `loop.py --judge-model` and `from_text.py`) gets the measured layout facts with the prompt when a report is available: `on_ground`, `upright`, `connected`, the floating parts with their move hint and the number of overlapping part pairs. The prompt says to trust these numbers over a guess from the image, so the judge does not claim a floating or upside-down model looks fine. `judge.py --report report.json` passes the layout facts on the command line; the report must be a strict UTF-8 JSON object (`report is not valid JSON`, `report is not valid UTF-8`, `report must be a JSON object`). Missing `--url`/`--model`, a missing render folder or missing render files (`missing render files: ...`) print clean JSON errors with exit 1. Options: `--url`, `--model`, `--key`, `--report`, `--json`. `--json` prints one clean JSON summary (`stage: judge`, `ok`, `failed`, `error`, `message`, `model`, `description`, `renders_dir`, `render_count`, `matches`, `score`, `problems`, `fix`, `verdict`) on stdout; without `--json` the CLI prints the verdict JSON or `{"error": ...}` JSON with exit 1.


```sh
BLENDER_AI_LLM_URL=http://localhost:11434/v1 BLENDER_AI_LLM_MODEL=qwen2.5-coder \
    python3 ai-loop/from_text.py "a red mug with a handle"
python3 ai-loop/from_text.py "a simple wooden chair" --out ai-loop/out/chair
python3 ai-loop/from_text.py "a simple wooden chair" --out ai-loop/out/chair --json
```

Steps:

1. The model gets the description and the mesh rules, and writes a build script (`start.py`). A reply without Python code is retried (3 tries).
2. `loop.py` runs the script, checks the mesh, renders 4 views and repairs the script with the LLM until all checks pass or the loop stops. Every repair prompt contains the description, so fixes keep the goal.

Options: `--out`, `--max-rounds 5`, `--keep-rounds 10` (alias `--keep`), `--target-size 1.0`, `--res 512`, `--samples 16`, `--timeout 300`, `--llm-url`, `--llm-model`, `--llm-key`, `--judge-url`, `--judge-model`, `--judge-key`, `--min-score 7`, `--json`.

`--json` prints one clean JSON summary on stdout (`stage: from_text`, `ok`, `failed`, `error`, `message`, `description`, `out_dir`, `model`, `judge_model`, `start_script`, `loop_returncode`); progress lines and the `loop.py` output go to stderr. Missing model config, invalid CLI values, output-folder or write errors (including Unicode write errors), generation failures, failed loop starts (`OSError`/`ValueError`), decode errors, non-UTF-8 `loop.py` output (decoded with replacement on stderr) and non-zero loop exits become clean JSON errors with exit 1 in `--json` mode; without `--json`, argparse errors keep exit code 2, write and start failures print `FAIL: ...` and config/folder errors still exit with the clear message.

Output: `start.py`, `request.txt`, `round_N/`, `final.py`, `history.json`.

Exit code 0: a round passed all checks. Exit code 1: failed or stopped without success.

### Local model with llama.cpp

```sh
llama-server -m ~/.cache/llm-models/qwen2.5-coder-14b/qwen2.5-coder-14b-instruct-q4_k_m.gguf \
    --host 127.0.0.1 --port 8090 -c 8192 --alias qwen2.5-coder-14b &
python3 ai-loop/from_text.py "a ceramic mug with a handle" \
    --llm-url http://127.0.0.1:8090/v1 --llm-model qwen2.5-coder-14b
```

Test results with real models (December 2026, Apple M5 Pro):

- Qwen2.5-Coder 7B (Q4_K_M): did not converge. It used Edit Mode operators and invented `bmesh.ops` names (`create_cylinder`, `create_torus`, `create_plane`).
- Qwen2.5-Coder 14B (Q4_K_M): passed the checks for a mug and a table. The mug was hollow with an upright handle after one repair round. The table passed the checks but looked like a plain block (legs inside the tabletop): the checks see topology and size, not the look. A vision compare is needed for that.
- Repair with the 14B model on `example_open_plate.py`: round 1 failed, the model closed the mesh, round 2 passed.

Output: `start.py`, `request.txt`, `round_N/`, `final.py`, `history.json`.

Exit code 0: a round passed all checks. Exit code 1: failed or stopped without success.

## Automatic PRs: test, then merge on green

`autopr.py` takes a change in a GitHub repo clone and runs the whole PR flow: new branch, local tests, commit, push, `gh pr create`, wait for the CI checks, and squash-merge only when every check is green.

```sh
# in a clone of the repo, with uncommitted changes:
python3 autopr.py --repo /path/to/clone --title "Add rule fixer test" --body "Covers the rules fixer."

# or with a patch file:
python3 autopr.py --repo /path/to/clone --patch change.patch --title "Fix typo"
```

- Local tests run before the push. A red local test stops the pipeline; nothing is pushed.
- The PR waits for the repo's CI checks (`gh pr checks`). Green → `gh pr merge --squash --delete-branch`. Red → the PR gets a comment and stays open (or closes with `--close-on-fail`).
- `--no-merge` leaves a green PR open. `--dry-run` checks the plan without touching the remote. `--allow-no-checks` merges a repo without CI. `--timeout 900`, `--poll 10`, `--no-checks-wait 120` (seconds to wait before it gives up when no check appears; Actions can queue on busy runners).
- `--json` prints one clean JSON summary on stdout; progress lines go to stderr. A failed local test, a failed patch or `--dry-run` discards the temporary local branch. Missing binaries (`git`, `gh`), commands with invalid arguments (including embedded null bytes), malformed `gh pr checks` output, a CI poll error, a local-test start error (`OSError`/`ValueError`) and invalid `--timeout`/`--poll`/`--no-checks-wait`/`--title`/`--test`/`--base`/`--branch`/`--repo` values end with a clear message or JSON failure. With `--json`, invalid CLI values return one clean JSON summary with exit 1; without `--json` argparse errors keep exit code 2.

`tests/test_autopr.py` covers `slugify`, PR URL parsing, `run` start errors (missing command, embedded null byte), `poll_checks` edge cases, invalid CLI values (including clean `--json` errors), local-test failures/start errors with branch cleanup, poll errors and dry runs.

Options: `--repo <path>`, `--title "<text>"`, `--body "<text>"`, `--base main`, `--branch <name>`, `--patch <file>`, `--test "<cmd>"`, `--skip-local-test`, `--no-merge`, `--close-on-fail`, `--timeout 900`, `--poll 10`, `--no-checks-wait 120`, `--allow-no-checks`, `--dry-run`, `--json`.
- Needs: `git`, `gh` logged in, and a workflow in the target repo that runs on `pull_request` (this repo has `.github/workflows/tests.yml`).
- Exit code 0: merged, or green with `--no-merge`.

## What is not in the prototype yet

- The LLM fixer does not see the renders. A vision model that compares renders with a reference is the next step.
- No image compare against a reference (VLM judge). Add it by sending the renders plus a prompt to a vision model.

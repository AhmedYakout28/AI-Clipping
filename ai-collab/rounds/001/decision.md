# Round 001 Decision — `upload-job-settings-contract`

## Reviewer Feedback
No `rounds/001/claude-review.md` or `rounds/001/chatgpt-review.md` files were provided, so there are no reviewer points to accept or reject, and no reviewer conflicts to resolve.

The plan in `rounds/001/plan.md` is self-contained and well-specified:
- Goal: make `POST /api/jobs/upload` parse, validate, and forward the optional `settings` form field.
- Steps: accept `settings: str | None = Form(None)`, parse/validate before writing to disk, resolve via `resolve_settings()`, pass resolved settings to `_run_file()`.
- Acceptance tests are concrete and offline-runnable (no `httpx`/`pytest` needed).

## Decision
**ACCEPT the plan as written.** Implement on branch `ai/round-001` exactly per `rounds/001/plan.md` steps 1–4.

## Changes Implemented
1. `app/main.py`:
   - Added `import json`, `ValidationError` to pydantic import, and `resolve_settings` import from `.core.settings`.
   - `upload_job()` now accepts `settings: str | None = Form(None)`.
   - Settings are parsed and validated **before** creating `downloads/<job_id>/` or writing the uploaded file:
     - `None` or blank whitespace → `parsed_settings = None`.
     - Otherwise `json.loads(settings)`; malformed JSON → `HTTPException(400)`.
     - Must be a `dict`; non-object → `HTTPException(400)`.
     - Validated via `resolve_settings()`; Pydantic `ValidationError` → `HTTPException(400)`.
   - `parsed_settings` is passed to `_run_file(job_id, source, parsed_settings, query)`.
2. `tests/test_fixes.py`: added 5 offline tests:
   - `test_upload_job_valid_settings` — valid JSON schedules `_run_file` with resolved settings (`caption_template == "karaoke_gold"`, `highlight_color == "#FFD400"`), writes source file.
   - `test_upload_job_omitted_settings` — `settings=None` succeeds, passes `None`.
   - `test_upload_job_blank_whitespace_settings` — whitespace-only treated as `None`.
   - `test_upload_job_malformed_json` — `{not-json` → HTTP 400, no files under `DOWNLOADS`, `_run_file` not scheduled.
   - `test_upload_job_non_object_json` — `["list"]` → HTTP 400, no files under `DOWNLOADS`, `_run_file` not scheduled.

## Verification
- `$env:PYTHONPATH='.'; .\.venv\Scripts\python.exe tests/test_fixes.py` → exit 0
- `$env:PYTHONPATH='.'; .\.venv\Scripts\python.exe tests/test_core.py` → exit 0

## Next Action
Commit on `ai/round-001`, push to `origin`, and update PR #1.

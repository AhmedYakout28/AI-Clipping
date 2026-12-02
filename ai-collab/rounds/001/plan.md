# Round 001 Plan — `upload-job-settings-contract`

## Goal
Make `POST /api/jobs/upload` in `app/main.py` parse, validate, and forward the optional `settings` form field already sent by `app/static/index.html`, achieving parity with `POST /api/jobs`.

## Why Now (Smallest Useful Improvement)
- `app/static/index.html` already sends `fd.append('settings', JSON.stringify({caption_template: ...}))` on local file uploads.
- Currently, `upload_job()` in `app/main.py` omits `settings` from its signature and passes `None` to `_run_file()`, silently dropping user caption templates and settings on every local-file upload.

## Steps
1. Update `upload_job()` in `app/main.py` to accept `settings: str | None = Form(None)`.
2. Parse and validate `settings` **before** creating `downloads/<job_id>/` or writing the uploaded file to disk:
   - If `settings` is `None` or blank whitespace, keep `parsed_settings = None`.
   - Otherwise parse with `json.loads(settings)` and require `isinstance(parsed_settings, dict)`; raise `HTTPException(400, ...)` on malformed JSON or non-object payloads.
   - Validate the dictionary with `resolve_settings(parsed_settings)` (mapping any Pydantic `ValidationError` to `HTTPException(400, ...)`).
3. Pass `parsed_settings` to `_run_file(job_id, source, parsed_settings, query)`.
4. Add offline unit tests in `tests/test_fixes.py` covering valid `settings` JSON, omitted `settings`, malformed JSON (`400`), and non-object JSON (`400`), ensuring no file is written to `downloads/` on `400`.

## Acceptance Tests
- Calling `upload_job` with `settings='{"caption_template": "karaoke_gold"}'` returns `{job_id, status: "queued", ...}` and schedules `_run_file` with `parsed_settings["caption_template"] == "karaoke_gold"` (and resolved `highlight_color == "#FFD400"`).
- Calling `upload_job` with `settings=None` succeeds and passes `None` (default settings).
- Calling `upload_job` with `settings='{not-json'` or `settings='["list"]'` raises `HTTPException` with `status_code == 400` and creates no files under `DOWNLOADS`.
- `.\.venv\Scripts\python.exe tests/test_fixes.py` and `.\.venv\Scripts\python.exe tests/test_core.py` exit `0`.

## Risks & Notes
- **Test runner dependencies**: Verified via `pip list` that `httpx` and `pytest` are not installed in `.venv`, so FastAPI `TestClient` would fail without adding packages. Tests will call `upload_job` directly via `asyncio.run` with `fastapi.UploadFile` + `BackgroundTasks` (and monkeypatched `_run_file` + temp `DOWNLOADS` path) so no new dependencies are needed.
- **No app code changes in this setup step**: Implementation waits for reviewer feedback on `rounds/001/plan.md`.

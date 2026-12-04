# Round 001 Decision — `upload-job-settings-contract`

## Round / Feature
- **Round**: `001`
- **Feature**: `upload-job-settings-contract`
- **Branch**: `ai/round-001` (branched from `master` @ `d5489c7`)
- **Plan**: `ai-collab/rounds/001/plan.md`

## Reviewer Feedback
No external reviewer review files (`claude-review.md`, `chatgpt-review.md`) were available in this session, so Protocol Step 3 (Decide from reviewer points) could not be exercised with reviewer input. Per the human directive to continue the existing task, the `rounds/001/plan.md` specification was treated as the accepted contract and implemented as-specified.

## Decision
**ACCEPTED** — implement `POST /api/jobs/upload` settings parity with `POST /api/jobs`, exactly as specified in `rounds/001/plan.md`:
1. `upload_job()` accepts `settings: str | None = Form(None)`.
2. `settings` is parsed and validated **before** creating `downloads/<job_id>/` or writing the uploaded file to disk:
   - `None` / blank whitespace → `parsed_settings = None`.
   - Otherwise `json.loads(settings)`, requiring `isinstance(parsed, dict)`; `HTTPException(400)` on malformed JSON or non-object payloads.
   - Validated via `resolve_settings(parsed)`; Pydantic `ValidationError` → `HTTPException(400)`.
3. `parsed_settings` is forwarded to `_run_file(job_id, source, parsed_settings, query)`.
4. Offline unit tests added to `tests/test_fixes.py` (valid settings, omitted settings, blank whitespace, malformed JSON `400`, non-object JSON `400`; no files written to `downloads/` on `400`).

## Implementation Fix (not in original plan)
During verification, direct (non-FastAPI) invocation of `upload_job` revealed that omitting `settings` passes FastAPI's `Form(None)` default object rather than `None`, which broke `settings.strip()`. Changed the guard from `if settings is not None and settings.strip():` to `if isinstance(settings, str) and settings.strip():` so `None`, the `Form(None)` default, and real strings are all handled correctly for both direct test invocation and real FastAPI requests.

## Verification Results
- `.\.venv\Scripts\python.exe tests/test_fixes.py` → `ALL SPECIFIC FIXES TESTS PASSED SUCCESSFULLY!` (includes 5 new `test_upload_job_*` tests).
- `.\.venv\Scripts\python.exe tests/test_core.py` → `ALL CORE TESTS PASSED`.
- No new dependencies required (tests use `fastapi.UploadFile`/`BackgroundTasks`/`asyncio.run` with monkeypatched `_run_file` + temp `DOWNLOADS`).

## Files Changed
- `app/main.py` — `upload_job()` settings parsing/validation/forwarding.
- `tests/test_fixes.py` — 5 new `test_upload_job_*` tests + `__main__` registrations.
- `ai-collab/rounds/001/decision.md` — this file.
- `ai-collab/STATE.md` — updated to reflect completion.

## Next Action
Commit `app/main.py`, `tests/test_fixes.py`, `ai-collab/rounds/001/decision.md`, and `ai-collab/STATE.md` on `ai/round-001`, then push the branch and update PR #1 (protocol Step 5). Await human decision before starting Round 2 (round cap: 3 rounds max on this feature).

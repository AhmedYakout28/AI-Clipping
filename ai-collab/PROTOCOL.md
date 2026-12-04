# Collaboration Protocol

## Directory Layout
```text
ai-collab/
  ROLES.md
  PROTOCOL.md
  STATE.md
  project/
    CONTEXT.md
  rounds/
    NNN/
      plan.md
      claude-review.md     (optional/when provided)
      chatgpt-review.md    (optional/when provided)
      decision.md
```

## Round Loop
1. **Plan (`rounds/NNN/plan.md`)**: Builder defines **one** small, useful goal, concrete steps, acceptance tests, and risks on branch `ai/round-NNN`.
2. **Review**: Human sends `CONTEXT.md` + `rounds/NNN/plan.md` (and relevant diffs) to Claude and ChatGPT, then pastes their review outputs back. Builder saves them as `rounds/NNN/claude-review.md` and `rounds/NNN/chatgpt-review.md` (or reads existing `rounds/NNN/*-review.md` files).
3. **Decide (`rounds/NNN/decision.md`)**:
   - Read `STATE.md` and all `rounds/NNN/*-review.md` files.
   - List every reviewer point and mark each `ACCEPTED` or `REJECTED` with a one-line reason.
   - If Claude and ChatGPT disagree, present both positions, recommend one, and stop for the human to decide before coding.
4. **Implement & Verify**:
   - Work only on `ai/round-NNN`. Never push to `master`/`main` and never rewrite git history.
   - Implement accepted changes in small commits.
   - Run all relevant tests/lints and paste exact command outputs into `rounds/NNN/decision.md`.
5. **Update State & Publish**:
   - Update `ai-collab/STATE.md` (current round, status, next action).
   - Commit, push `ai/round-NNN`, and open/update a PR (if a git remote is configured).

## Hard Rules
- **No secrets or API keys** in any file. Runtime secrets/config belong in `.env`, and `.env` must remain in `.gitignore`.
- **Facts only**: Do not invent tool outputs, paths, or behavior; mark guesses as `UNVERIFIED`.
- **Small diffs** and clean commit history (no rebase/amend/force-push).
- **Clarify instead of guessing**: Ask the human whenever requirements or conflicts are unclear.
- **Round cap**: After **Round 3** on any single feature, stop and ask the human before continuing.

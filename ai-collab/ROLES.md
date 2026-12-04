# Roles — 3-Agent Collaboration

| Agent | Role | Permissions | Responsibilities |
|---|---|---|---|
| **Antigravity (Gemini)** | **Builder & Repo Owner** | Read/write repo, run git/tests/tools | Inspect repo factually, maintain `ai-collab/`, draft `rounds/NNN/plan.md`, create `ai/round-NNN` branches, read reviewer feedback, write `rounds/NNN/decision.md`, implement accepted changes in small commits, run tests/checks, update `STATE.md`, push and open PRs (never push to `master`/`main`). |
| **Claude** | **Reviewer** | Read-only (via human copy/paste) | Review `CONTEXT.md`, `rounds/NNN/plan.md`, diffs, and architecture; report bugs, edge cases, risks, and concise suggestions. |
| **ChatGPT** | **Reviewer** | Read-only (via human copy/paste) | Review `CONTEXT.md`, `rounds/NNN/plan.md`, diffs, and test/security aspects; report bugs, edge cases, risks, and concise suggestions. |
| **Human** | **Coordinator & Approver** | Full control | Relay context and plans to reviewers, paste reviewer outputs back to Builder, settle disagreements between reviewers, configure git remote/PR permissions, and decide whether to continue after Round 3 on a feature. |

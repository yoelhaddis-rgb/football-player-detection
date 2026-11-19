# Model log

Update each ticket’s row after independent review and CI. A pending review records an implementation handoff.

| Ticket | Type | Builder model | Escalations | Review passed first time | Note |
| --- | --- | --- | --- | --- | --- |
| [FBB-87](https://orbit.noveum.ai/issue/FBB-87) | Chore | OpenAI `gpt-6.2-astra`, Codex harness in T3 Code, high reasoning | User approved Codex fallback because Claude Sonnet was rate-limited | No (final review passed after two fix rounds) | Python 3.13.9 local checks: 16 offline tests, Ruff 0.12.0, mypy 1.17.1, wheel build, installed CLI outside checkout, and tracked-artifact guard passed. Independent review by Anthropic Claude Opus 5.5, high reasoning, passed after requested hardening was applied. Hosted CI on the PR passed with Python 3.11 and 3.13; see the PR for the latest head status. |
| [FBB-88](https://orbit.noveum.ai/issue/FBB-88) | Feature | Anthropic Claude Sonnet (subagent via Claude Code), default reasoning | None | Yes (APPROVE; 2 should-fix + 1 nit applied by orchestrator) | Reviewer: Anthropic Claude Opus 5.5 (code-reviewer subagent). Fixes: role must match category_id, unknown box categories counted, label errors reported cleanly; 3 tests added (image_id join, role conflict, unknown category). 34 offline tests, Ruff, strict mypy pass locally. Real run: 58 clips, 580 frames, 8254 player / 344 goalkeeper / 827 referee boxes, 547 ball + 5 other excluded, 343 MB first run (6m48s), rerun byte-identical manifest, 0 frames re-downloaded. |

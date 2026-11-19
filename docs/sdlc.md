# Working on a Forward Football ticket

1. Read the Orbit ticket, its acceptance criteria and the approved data plan. Each ticket has a measurable completion condition, a type and a requested builder label. Use its Orbit branch name and set it to In Progress.
2. Record who actually builds the change. Small documentation tickets may use Haiku and implementation tickets typically use Sonnet. Follow the ticket owner’s model choice. If a model is unavailable, record the approved fallback, provider, reasoning effort and reason in Orbit and the model log.
3. The builder writes a small synthetic test, runs it to see the missing behavior, implements the change and runs the suite again. The builder hands the edits, test results, decisions and limitations to the orchestrator.
4. The orchestrator opens the PR with the repository template and moves the ticket to In Review. Assign an independent reviewer using a different model. Record findings, resolve blockers and re-run the checks on the latest revision.
5. Once authorized, merge to main after review and green CI on the latest commit. Record the PR, outcome, actual models and deviations in Orbit. Complete the model-log row and then mark the ticket Done.

## Definition of done

- The CLI meets the ticket’s acceptance criteria. A reader can repeat the inventory with the documented command and pinned source.
- Ruff passes lint and formatting checks, mypy checks the inventory code, and the wheel builds. The installed CLI starts from outside the checkout.
- The test suite passes without network access or real data. It exercises the command end to end with a synthetic ZIP and checks which byte ranges the remote reader touches.
- `python -m football_audit.artifact_guard` passes. CI blocks tracked media/label/weight formats, local-only output folders and files larger than 100 MiB.
- The diff contains code, documentation and synthetic tests only. Protected media, labels, frames, weights, predictions and overlays stay local. Check the staged paths before committing.
- Independent review is recorded, the latest commit passes CI, and the orchestrator records the authorized merge and ticket outcome.

This project exposes a Python CLI. A subprocess test checks its arguments, exit status and output. Browser end-to-end tests and Lighthouse measure web pages and have no interface to exercise here.

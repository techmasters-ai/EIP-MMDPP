# Verification baseline: plan

The swe-framework was adopted without `scripts/verify.sh` and CI. This records
what stands between the code and those checks. Status: not started.

## Measured 2026-12-28 (commit 892a7e5)

Ruff was the machine's own install, not a version pinned by this project.

- `ruff check .`: 4,115 errors, 3,372 of them auto-fixable.
- `ruff format --check .`: 655 files would change, 77 already formatted.
- Pyright is not a dependency (the project configures mypy, also not run).
- Frontend: no `lint`, `typecheck`, or `test` scripts and no tests.
- Development tools are an optional extra; `verify.sh` runs
  `uv run --locked` without `--extra dev`, so they belong in a dependency group.
- `scripts/run_tests.sh` can report success when tests fail.
- `pytest tests/unit -m unit`: 1,076 passed, 61 failed, 17 errors on `main`.
  A worktree without `.env` has one more failure
  (`test_extraction_index_mode_env_file_default_is_merged`). Causes not
  investigated. Integration and e2e tests were not run.

## Order

1. Fix the `run_tests.sh` exit status.
2. Triage the unit failures and errors.
3. Move development tools to a dependency group and pin Ruff.
4. Reformat and apply safe lint fixes in one commit, when no feature branch is
   open; add it to `.git-blame-ignore-revs`; add the Ruff pre-commit hooks.
5. Choose Pyright or keep mypy, then clear the errors.
6. Add frontend lint, typecheck, and tests.
7. Add `verify.sh` and CI by rerunning `adopt-project.sh`, then require CI and
   the Review Gate in branch protection and fill in CODEOWNERS.

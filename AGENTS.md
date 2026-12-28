# EIP-MMDPP — Engineering Instructions

## Project Overview

Multi-modal document ingestion, knowledge-graph extraction, and retrieval for
defense and military use. `docs/SYSTEM-DESCRIPTION.md` describes every
workflow; `README.md` covers setup, configuration, and the API. Specs, plans,
and notes are in `docs/superpowers/`.

## Technology Stack

Python 3.11, FastAPI, Celery and Redis, PostgreSQL (Alembic), ArcadeDB (graph
and vectors), MinIO, Docling and Docling Graph, models served by Ollama,
React and TypeScript with Vite, Docker Compose.

## Repository Structure

- `app/` — API, services, Celery workers
- `docker/docling`, `docker/docling-graph` — separate services with their own
  `app/` and requirements
- `ontology_bundles/` — extraction schemas and passes (`air_defense_v3` is the
  default)
- `frontend/` — web UI; `tests/`; `alembic/`; `scripts/`; `benchmarks/`

## Commands

```bash
uv sync --extra dev                  # development tools are an extra
./manage.sh --start                  # build and start the stack
./scripts/run_tests.sh unit          # also integration, e2e (test compose stack)
pytest tests/unit -m unit            # direct run; trust this exit status
(cd frontend && npm ci && npm run build)
```

- `run_tests.sh` can report success when tests fail: its `|| FAILED=1` calls
  switch off `set -e` inside each runner. Run `pytest` directly and read its
  result until that is fixed.
- Under `docker/docling-graph/tests`, only the files `run_tests.sh` names run
  on the host; the rest need the container.
- `docker/*/repo/` are upstream clones made by `manage.sh`. They are ignored by
  Git, so a new worktree does not have them, or `.env`.
- `main` already has failing unit tests (see Baseline): compare with it before
  blaming your change.

## Baseline

The code does not yet pass Ruff, has no Pyright setup, and the frontend has no
lint or test scripts, so `scripts/verify.sh` and CI are not in place
(`docs/superpowers/plans/2026-12-28-verification-baseline.md`). Lint and format
the lines you change; leave the rest of each file as it is.

## Coding Standards

- The target deployment has no internet access: add no runtime cloud
  dependency. The Docling image still downloads some models on first use
  unless `/opt/huggingface` is filled at build time (see its Dockerfile).
- All model calls go to a configurable provider and model; keep Ollama working.
- Configuration comes from environment variables, documented in
  `.env.example` and `env.example`.
- Change database schemas through Alembic migrations.
- Curator patches can require two approvals for graph changes
  (`GOVERNANCE_DUAL_APPROVAL_REQUIRED`, off by default). The graph ingest
  routes and document deletion write to the graph without approval.

## Hard Rules

- Never print or commit `.env` values, and never overwrite the user's `.env`.
- `./manage.sh --blow-away` and `docker compose down -v` destroy ingested data.
  Run them only when the user asks.
- `run_tests.sh`, in every mode including `unit`, ends with `down -v` on the
  `eip-mmdpp-test` project, which all worktrees share. Run one at a time, and
  never name a worktree `test`: its stack would get that project name.
- Leave running stacks you did not start.

## Worktrees

Use one worktree per independent task. `scripts/worktree.sh env` provides
`COMPOSE_PROJECT_NAME`; `docker-compose.yml` takes ports from per-service
variables (`API_PORT`, `POSTGRES_PORT`, ...), so set those too before starting
a second stack.

## Git Workflow

- Feature branches and focused commits; ask before pushing.
- Pull requests check one category in the template; the Review Gate workflow
  checks the matching Codex review record.

## Definition of Done

1. Acceptance criteria are met.
2. Relevant tests pass, run through `pytest` directly.
3. Changed lines are lint- and format-clean.
4. Documentation is updated and remaining risks are reported.

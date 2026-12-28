---
paths:
  - "alembic/**"
  - "app/db/**"
  - "app/models/**"
  - "app/services/arcadedb_*.py"
  - "**/*.sql"
---

# Database Standards

- Change schemas only through versioned migrations; never edit an applied migration.
- Every migration must have a tested downgrade path or a documented reason it cannot.
- Use parameterized queries or the ORM; never build SQL from string concatenation.
- Keep queries in the data-access layer, not in route handlers.
- Add indexes deliberately and note the query they support.
- Consider locking and runtime impact of migrations on large tables.
- Wrap multi-step writes in transactions and define behavior on partial failure.
- Test migrations against a disposable database before merging.

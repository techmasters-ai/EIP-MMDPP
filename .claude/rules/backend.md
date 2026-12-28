---
paths:
  - "app/**/*.py"
  - "docker/*/app/**/*.py"
  - "scripts/**/*.py"
  - "tests/**/*.py"
---

# Backend Standards

- Use explicit type annotations.
- Validate API inputs with Pydantic.
- Keep business logic separate from HTTP handlers.
- Do not place database queries directly in route handlers.
- Handle external service failures explicitly.
- Use structured logging.
- Add tests for new business logic.

---
paths:
  - "**/auth/**"
  - "**/*auth*.py"
  - "**/*auth*.ts"
  - "**/Dockerfile*"
  - "**/docker-compose*.yml"
  - "**/compose*.yml"
  - ".github/workflows/**"
---

# Security Standards

- Enforce authorization on the server for every protected operation; check object ownership, not only authentication.
- Validate and bound all untrusted input at trust boundaries.
- Never log credentials, tokens, or sensitive payloads.
- Load secrets from the environment or a secret store; never commit them or bake them into images.
- Containers run as non-root, expose only required ports, and drop unneeded capabilities.
- Pin base images and CI actions to specific versions or digests.
- Add a regression test for every security fix.
- Report sensitive findings through the project's controlled channel, not in public issues.

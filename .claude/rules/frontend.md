---
paths:
  - "frontend/**/*.{ts,tsx}"
  - "frontend/**/*.css"
---

# Frontend Standards

- Use TypeScript in strict mode; do not introduce `any` without a documented reason.
- Keep components focused; move data fetching and state logic out of presentational components.
- Validate form input on the client for usability and rely on the server for enforcement.
- Never store tokens or secrets in `localStorage` or source code.
- Handle loading, empty, and error states explicitly.
- Meet basic accessibility: labelled controls, keyboard navigation, sufficient contrast.
- Add Vitest tests for new logic and components; add Playwright tests for critical user workflows.
- Use the Frontend Design plugin for new UI direction.

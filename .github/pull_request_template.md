## Summary

<!-- What changed and why. Link the issue or requirement. -->

## Change category

<!--
Check exactly one. The Review Gate workflow enforces the matching review and
checks the category against the changed files: `docs` only for
documentation-only changes; workflows, CODEOWNERS, gate and verification
scripts, .claude/, AGENTS.md/CLAUDE.md, containers, auth code, and pre-commit
config, and verification-defining manifests/runner/lint/type/coverage configs
require `security` or `production-critical`, including nested components.
-->

- [ ] `docs`: documentation only (automated checks)
- [ ] `low-risk`: small, low-risk change (automated checks + code review)
- [ ] `feature`: significant feature or bug fix (Codex review + CI)
- [ ] `architecture`: major architectural change (Codex review + adversarial review + CI)
- [ ] `security`: security-sensitive change (Codex review + security checks + human review)
- [ ] `production-critical`: production-critical change (all of the above + release approval)

## Independent review

<!--
Required for feature, architecture, security, and production-critical.
Record the review of the exact commit being merged, with its full SHA
(git rev-parse HEAD).
A new push invalidates the record, so re-review and update it.
Result: no-findings | findings-resolved
-->

Codex-Review: <full-commit-sha> <result>
Codex-Adversarial-Review: <full-commit-sha> <result>

Findings and their disposition:

## Verification

<!-- Commands and actual results. Production: required suites executed, no skips.
Explain changes to test selection, assertions, or verification configuration.
Before merging, required checks must cover the current target branch (strict checks). -->

## Risks and follow-ups

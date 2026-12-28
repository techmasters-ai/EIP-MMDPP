#!/usr/bin/env bash
#
# Enforce the review policy for a pull request.
#
#   PR_BODY=... HEAD_SHA=... scripts/check-review-gate.sh
#
# Requires exactly one checked change category in the PR body. For categories
# that need independent review, requires a review record bound to the exact
# head commit:
#
#   Codex-Review: <full 40-character sha> <no-findings|findings-resolved>
#   Codex-Adversarial-Review: <full sha> <no-findings|findings-resolved>   (architecture, production-critical)
#
# When CHANGED_FILES (one path per line, including the old name of every
# renamed file) is provided, the category must fit the changed paths: `docs` only for documentation-only changes, and changes to
# security-sensitive paths (workflows, CODEOWNERS, gate/verification scripts,
# agent configuration and instructions, containers, auth code, pre-commit)
# require `security` or `production-critical`.
#
# The record is an attestation by the PR author, not proof that a review ran.
# Human approval for security and production-critical changes is enforced by
# branch protection (required reviewers / CODEOWNERS), not by this script.

set -euo pipefail

: "${PR_BODY?PR_BODY is required}"
: "${HEAD_SHA:?HEAD_SHA is required}"

FAILS=0
pass() { echo "PASS  $*"; }
fail() { FAILS=$((FAILS + 1)); echo "FAIL  $*"; }
note() { echo "NOTE  $*"; }

CATEGORIES="docs low-risk feature architecture security production-critical"

body="${PR_BODY//$'\r'/}"

# Checked categories: lines like "- [x] `feature`: ...".
# shellcheck disable=SC2016  # the backticks are literal Markdown, not expansions
mapfile -t checked < <(printf '%s\n' "$body" \
    | sed -n 's/^[[:space:]]*[-*][[:space:]]*\[[xX]\][[:space:]]*`\([a-z-]*\)`.*/\1/p')
valid=()
for c in "${checked[@]}"; do
    [[ " $CATEGORIES " == *" $c "* ]] && valid+=("$c")
done

if (( ${#valid[@]} != 1 )); then
    fail "check exactly one change category (found ${#valid[@]}): $CATEGORIES"
    echo
    echo "Review gate: FAILED"
    exit 1
fi
category="${valid[0]}"
pass "change category: $category"

is_security_path() {
    # These files define what "passing" means. Classify by basename so root
    # projects and arbitrarily nested components receive the same protection.
    case "${1##*/}" in
        package.json | pyproject.toml | setup.cfg | setup.py | tox.ini | pytest.ini | .pytest.ini) return 0 ;;
        conftest.py | pytest.toml | .pytest.toml) return 0 ;;
        .coveragerc | .nycrc* | nyc.config.* | coverage.config.*) return 0 ;;
        tsconfig*.json | jsconfig*.json | pyrightconfig.json | mypy.ini | .mypy.ini) return 0 ;;
        vitest.config.* | vitest.workspace.* | vite.config.* | jest.config.* | playwright.config.*) return 0 ;;
        .mocharc* | karma.conf.* | cypress.config.* | babel.config.*) return 0 ;;
        eslint.config.* | .eslintrc* | .eslintignore | biome.json | biome.jsonc) return 0 ;;
        ruff.toml | .ruff.toml | .flake8 | .pylintrc | .prettier* | prettier.config.*) return 0 ;;
    esac
    case "$1" in
        .github/* | CODEOWNERS | docs/CODEOWNERS) return 0 ;;
        scripts/check-review-gate.sh | scripts/verify.sh | scripts/verify.components | scripts/verify.profile) return 0 ;;
        scripts/smoke-check.sh | scripts/worktree.sh) return 0 ;;
        .claude/* | AGENTS.md | CLAUDE.md | */AGENTS.md | */CLAUDE.md) return 0 ;;
        .pre-commit-config.yaml | .devcontainer/*) return 0 ;;
        Dockerfile* | */Dockerfile* | *.Dockerfile) return 0 ;;
        docker-compose*.y*ml | */docker-compose*.y*ml | compose*.y*ml | */compose*.y*ml) return 0 ;;
        auth/* | */auth/* | *auth*.py | *auth*.ts | *auth*.tsx) return 0 ;;
    esac
    return 1
}
is_doc_path() {
    is_security_path "$1" && return 1
    # Documentation by extension. Plain text is excluded because manifests
    # use it (requirements.txt, docs/requirements.txt for Read the Docs).
    # License files match by exact root name ("*" in case patterns crosses "/").
    case "$1" in
        *.md | *.rst) return 0 ;;
        LICENSE | LICENSE.txt | NOTICE | NOTICE.txt) return 0 ;;
        docs/*.png | docs/*.jpg | docs/*.jpeg | docs/*.gif | docs/*.svg) return 0 ;;
    esac
    return 1
}
# File names come from the PR author: print only a safe subset of characters,
# so a name can't inject workflow commands (lines starting with "::").
show() { printf '%s' "$*" | tr -c '[:alnum:]._/@+ -' '?' | cut -c1-200; }

if [[ -z "${CHANGED_FILES+x}" ]]; then
    note "changed-file list not provided; path-based category checks skipped"
else
    mapfile -t files < <(printf '%s\n' "${CHANGED_FILES//$'\r'/}" | sed '/^$/d')
    nondoc=() sensitive=()
    for f in "${files[@]}"; do
        is_doc_path "$f" || nondoc+=("$f")
        if is_security_path "$f"; then sensitive+=("$f"); fi
    done
    if [[ "$category" == docs ]] && (( ${#nondoc[@]} > 0 )); then
        fail "category docs, but non-documentation files changed: $(show "${nondoc[@]:0:5}")"
    fi
    if (( ${#sensitive[@]} > 0 )) && [[ "$category" != security && "$category" != production-critical ]]; then
        fail "security-sensitive files changed ($(show "${sensitive[@]:0:5}")); check security or production-critical"
    elif (( ${#files[@]} > 0 )); then
        pass "category fits the ${#files[@]} changed file(s)"
    fi
fi

# Validate a review record line. $1 label (e.g. Codex-Review).
check_record() {
    local label="$1" line sha result
    line="$(printf '%s\n' "$body" | grep -E "^[[:space:]]*$label:" | tail -n 1 || true)"
    if [[ -z "$line" ]]; then
        fail "$label record is missing"
        return
    fi
    read -r _ sha result _ <<<"$line"
    if [[ ! "$sha" =~ ^[0-9a-f]{40}$ ]]; then
        fail "$label record needs the full 40-character commit SHA (git rev-parse HEAD)"
        return
    fi
    if [[ "$sha" != "$HEAD_SHA" ]]; then
        fail "$label record is for $sha, not the head commit ${HEAD_SHA:0:12}; re-review the current commit"
        return
    fi
    case "$result" in
        no-findings|findings-resolved) pass "$label recorded for ${HEAD_SHA:0:12} ($result)" ;;
        *) fail "$label result must be no-findings or findings-resolved (got '${result:-none}')" ;;
    esac
}

case "$category" in
    docs|low-risk)
        note "independent review optional for $category" ;;
    feature|security)
        check_record "Codex-Review" ;;
    architecture|production-critical)
        check_record "Codex-Review"
        check_record "Codex-Adversarial-Review" ;;
esac

case "$category" in
    security|production-critical)
        note "human approval required: enforce with branch protection required reviews or CODEOWNERS" ;;
esac
[[ "$category" == "production-critical" ]] && note "authorized release approval required: enforce with a protected deployment environment"

echo
if (( FAILS > 0 )); then
    echo "Review gate: FAILED"
    exit 1
fi
echo "Review gate: PASSED"

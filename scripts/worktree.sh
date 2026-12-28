#!/usr/bin/env bash
#
# Worktree isolation helpers. Never deletes anything.
#
#   scripts/worktree.sh env [<worktree-path>]
#       Print export statements for a worktree (default: the current one):
#       WORKTREE_SLUG, COMPOSE_PROJECT_NAME, PORT_OFFSET, TEST_DATABASE_NAME
#       (at most 63 bytes, Postgres's identifier limit; always ends in _test).
#       Use with: eval "$(scripts/worktree.sh env)"
#       The main checkout gets PORT_OFFSET=0. Each other worktree gets a
#       deterministic offset (10-890), so parallel worktrees can run their own
#       containers, ports, and test databases. If two slugs collide,
#       set PORT_OFFSET by hand.
#
#   scripts/worktree.sh stale [--base <branch>] [--days <n>]
#       Report worktrees that look stale: directory missing, branch merged
#       into <base> (default main), or no commits for <n> days (default 30).
#       Prints the removal command for review; removing is your decision.

set -euo pipefail

die() { echo "worktree: $*" >&2; exit 1; }

usage() {
    sed -n '3,18p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2
    exit 2
}

git rev-parse --git-dir >/dev/null 2>&1 || die "not inside a git repository"

sanitize() {  # lowercase, keep [a-z0-9-], collapse others to '-'
    printf '%s' "$1" | tr '[:upper:]' '[:lower:]' | tr -c 'a-z0-9-' '-' | sed -e 's/--*/-/g' -e 's/^-//' -e 's/-$//'
}

main_worktree() {
    git worktree list --porcelain | sed -n '1s/^worktree //p'
}

cmd_env() {
    local path="${1:-}"
    if [[ -z "$path" ]]; then
        path="$(git rev-parse --show-toplevel)"
    else
        path="$(cd "$path" && git rev-parse --show-toplevel)" || die "not a worktree: $1"
    fi
    local main repo slug offset
    main="$(main_worktree)"
    repo="$(sanitize "$(basename "$main")")"
    if [[ "$path" == "$main" ]]; then
        slug="main"
        offset=0
    else
        slug="$(sanitize "$(basename "$path")")"
        [[ -n "$slug" ]] || slug="worktree"
        offset=$(( ( $(printf '%s' "$slug" | cksum | cut -d' ' -f1) % 89 + 1 ) * 10 ))
    fi
    echo "export WORKTREE_SLUG=$slug"
    echo "export COMPOSE_PROJECT_NAME=$repo-$slug"
    echo "export PORT_OFFSET=$offset"
    # Postgres truncates identifiers past 63 bytes; shorten long names to a
    # prefix plus a checksum of the full name (at most 47 + 1 + 10 + 5 bytes).
    local db="${repo//-/_}_${slug//-/_}_test"
    if (( ${#db} > 63 )); then
        db="${db:0:47}_$(printf '%s' "$db" | cksum | cut -d' ' -f1)_test"
    fi
    echo "export TEST_DATABASE_NAME=$db"
}

cmd_stale() {
    local base="" days=30
    while (( $# > 0 )); do
        case "$1" in
            --base) base="${2:-}"; shift 2 ;;
            --days) days="${2:-}"; shift 2 ;;
            *) usage ;;
        esac
    done
    [[ "$days" =~ ^[0-9]+$ ]] || die "--days must be a number"
    if [[ -z "$base" ]]; then
        if git show-ref --verify --quiet refs/heads/main; then base=main
        elif git show-ref --verify --quiet refs/heads/master; then base=master
        else die "no main or master branch; pass --base"
        fi
    fi
    git rev-parse --verify --quiet "$base^{commit}" >/dev/null || die "unknown base branch: $base"

    local now cutoff main found=0
    now="$(date +%s)"
    cutoff=$(( now - days * 86400 ))
    main="$(main_worktree)"

    local path="" head="" branch="" prunable="" line
    report() {
        [[ -n "$path" && "$path" != "$main" ]] || return 0
        local reasons=()
        if [[ -n "$prunable" || ! -d "$path" ]]; then
            reasons+=("directory missing")
        else
            if [[ -n "$head" ]] && git merge-base --is-ancestor "$head" "$base" 2>/dev/null; then
                reasons+=("merged into $base")
            fi
            local ts
            ts="$(git log -1 --format=%ct "$head" 2>/dev/null || echo "$now")"
            if (( ts < cutoff )); then
                reasons+=("no commits for over $days days")
            fi
        fi
        (( ${#reasons[@]} > 0 )) || return 0
        found=$((found + 1))
        local joined
        joined="$(printf '%s; ' "${reasons[@]}")"
        echo "STALE  $path [${branch:-detached}]: ${joined%; }"
        if [[ ! -d "$path" ]]; then
            echo "       to clean up: git worktree prune"
        elif [[ -n "$(git -C "$path" status --porcelain 2>/dev/null)" ]]; then
            echo "       has uncommitted changes; review before removing"
        else
            echo "       to remove: git worktree remove '$path'"
        fi
    }
    while IFS= read -r line; do
        case "$line" in
            "worktree "*) report; path="${line#worktree }"; head=""; branch=""; prunable="" ;;
            "HEAD "*)     head="${line#HEAD }" ;;
            "branch "*)   branch="${line#branch refs/heads/}" ;;
            prunable*)    prunable=yes ;;
        esac
    done < <(git worktree list --porcelain)
    report
    (( found > 0 )) || echo "No stale worktrees."
}

case "${1:-}" in
    env)   shift; cmd_env "$@" ;;
    stale) shift; cmd_stale "$@" ;;
    *)     usage ;;
esac

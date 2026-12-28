#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat >&2 <<'EOF'
Usage:
  scripts/backend_hash_diff.sh <base_ref> <head_ref> [--filter <pattern>] [--release] [--no-default-features]
  scripts/backend_hash_diff.sh --self-check [--filter <pattern>] [--release] [--no-default-features]

Runs the multi-backend deterministic hash probe (`backend_hash_probe`) on two
git revisions (or twice on the current tree in `--self-check` mode) and fails
with a diff table if any `(case, backend)` hash differs.
EOF
}

SELF_CHECK=0
BASE_REF=""
HEAD_REF=""
FILTER=""
RELEASE_FLAG=""
NO_DEFAULT_FEATURES=0

while (($# > 0)); do
    case "$1" in
        --self-check)
            SELF_CHECK=1
            shift
            ;;
        --filter)
            if (($# < 2)); then
                echo "error: --filter requires a pattern argument" >&2
                exit 2
            fi
            FILTER="$2"
            shift 2
            ;;
        --release)
            RELEASE_FLAG="--release"
            shift
            ;;
        --no-default-features)
            NO_DEFAULT_FEATURES=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        -*)
            echo "error: unknown option '$1'" >&2
            usage
            exit 2
            ;;
        *)
            if [[ -z "$BASE_REF" ]]; then
                BASE_REF="$1"
            elif [[ -z "$HEAD_REF" ]]; then
                HEAD_REF="$1"
            else
                echo "error: unexpected positional argument '$1'" >&2
                usage
                exit 2
            fi
            shift
            ;;
    esac
done

if ((SELF_CHECK == 0)); then
    if [[ -z "$BASE_REF" || -z "$HEAD_REF" ]]; then
        echo "error: expected <base_ref> <head_ref> or --self-check" >&2
        usage
        exit 2
    fi
elif [[ -n "$BASE_REF" || -n "$HEAD_REF" ]]; then
    echo "error: --self-check does not take <base_ref> or <head_ref>" >&2
    usage
    exit 2
fi

REPO_ROOT="$(git rev-parse --show-toplevel)"
resolve_abs_dir() {
    local p="$1"
    if [[ "$p" = /* ]]; then
        printf '%s\n' "$p"
    else
        printf '%s/%s\n' "$(pwd)" "$p"
    fi
}

if [[ -z "${CARGO_TARGET_DIR:-}" ]]; then
    TARGET_DIR="$REPO_ROOT/target"
else
    TARGET_DIR="$(resolve_abs_dir "$CARGO_TARGET_DIR")"
fi

# Isolate base and head Cargo target directories so Cargo mtime fingerprinting
# across temporary git worktrees can never skip rebuilding crates on HEAD.
BASE_TARGET_DIR="$(resolve_abs_dir "${BASE_TARGET_DIR:-$TARGET_DIR/hash-diff-base}")"
HEAD_TARGET_DIR="$(resolve_abs_dir "${HEAD_TARGET_DIR:-$TARGET_DIR/hash-diff-head}")"

TMP_DIR="$(mktemp -d)"
WORKTREES=()

cleanup() {
    local wt
    for wt in "${WORKTREES[@]}"; do
        if [[ -d "$wt" ]]; then
            git -C "$REPO_ROOT" worktree remove --force "$wt" >/dev/null 2>&1 || rm -rf "$wt"
        fi
    done
    rm -rf "$TMP_DIR"
}
trap cleanup EXIT

run_probe() {
    local dir="$1"
    local out_file="$2"
    local label="$3"
    local probe_target_dir="$4"

    if [[ ! -f "$dir/crates/plotato/examples/backend_hash_probe.rs" ]]; then
        echo "error: $label ($dir) does not contain crates/plotato/examples/backend_hash_probe.rs" >&2
        exit 1
    fi

    local cargo_args=(run -p plotato --example backend_hash_probe)
    if [[ -n "$RELEASE_FLAG" ]]; then
        cargo_args+=("$RELEASE_FLAG")
    fi
    if ((NO_DEFAULT_FEATURES == 1)); then
        cargo_args+=(--no-default-features)
    fi

    local probe_args=()
    if [[ -n "$FILTER" ]]; then
        probe_args+=(--filter "$FILTER")
    fi

    echo "==> Running backend_hash_probe for $label (CARGO_TARGET_DIR=$probe_target_dir)..." >&2
    if ((${#probe_args[@]} > 0)); then
        (cd "$dir" && CARGO_TARGET_DIR="$probe_target_dir" cargo "${cargo_args[@]}" -- "${probe_args[@]}") >"$out_file"
    else
        (cd "$dir" && CARGO_TARGET_DIR="$probe_target_dir" cargo "${cargo_args[@]}") >"$out_file"
    fi
}

compare_hashes() {
    local base_file="$1"
    local head_file="$2"
    local base_label="$3"
    local head_label="$4"

    awk -v base_label="$base_label" -v head_label="$head_label" '
    function parse_line(line, map_case, map_vals,    n, i, parts, kv, c) {
        n = split(line, parts, /[[:space:]]+/)
        if (n < 2) return
        c = parts[1]
        map_case[c] = 1
        for (i = 2; i <= n; i++) {
            if (split(parts[i], kv, "=") == 2) {
                map_vals[c SUBSEP kv[1]] = kv[2]
                backends[kv[1]] = 1
                if (!(kv[1] in backend_seen)) {
                    backend_seen[kv[1]] = 1
                    backend_order[++n_backends] = kv[1]
                }
            }
        }
    }
    FNR == NR {
        parse_line($0, base_cases, base_vals)
        if (NF >= 2 && !($1 in order_seen)) {
            order_seen[$1] = 1
            case_order[++n_cases] = $1
        }
        next
    }
    {
        parse_line($0, head_cases, head_vals)
        if (NF >= 2 && !($1 in order_seen)) {
            order_seen[$1] = 1
            case_order[++n_cases] = $1
        }
    }
    END {
        if (n_cases == 0) {
            printf("error: 0 probe cases were hashed\n") > "/dev/stderr"
            exit 1
        }
        diffs = 0
        total_pairs = 0
        for (i = 1; i <= n_cases; i++) {
            c = case_order[i]
            if (!(c in base_cases)) {
                if (diffs == 0) {
                    printf("%-36s %-10s %-18s %-18s\n", "CASE", "BACKEND", base_label, head_label)
                    printf("%-36s %-10s %-18s %-18s\n", "----", "-------", "----", "----")
                }
                printf("%-36s %-10s %-18s %-18s\n", c, "*", "<missing>", "<added>")
                diffs++
                continue
            }
            if (!(c in head_cases)) {
                if (diffs == 0) {
                    printf("%-36s %-10s %-18s %-18s\n", "CASE", "BACKEND", base_label, head_label)
                    printf("%-36s %-10s %-18s %-18s\n", "----", "-------", "----", "----")
                }
                printf("%-36s %-10s %-18s %-18s\n", c, "*", "<present>", "<removed>")
                diffs++
                continue
            }
            for (j = 1; j <= n_backends; j++) {
                b = backend_order[j]
                bv = (c SUBSEP b in base_vals) ? base_vals[c SUBSEP b] : "<missing>"
                hv = (c SUBSEP b in head_vals) ? head_vals[c SUBSEP b] : "<missing>"
                total_pairs++
                if (bv != hv) {
                    if (diffs == 0) {
                        printf("%-36s %-10s %-18s %-18s\n", "CASE", "BACKEND", base_label, head_label)
                        printf("%-36s %-10s %-18s %-18s\n", "----", "-------", "----", "----")
                    }
                    printf("%-36s %-10s %-18s %-18s\n", c, b, bv, hv)
                    diffs++
                }
            }
        }
        if (diffs > 0) {
            printf("\nFAIL: %d mismatch(es) across %d cases (%d case-backend pairs) between %s and %s.\n",
                   diffs, n_cases, total_pairs, base_label, head_label) > "/dev/stderr"
            exit 1
        }
        printf("PASS: 100%% identical across %d cases (%d case-backend pairs; %d backends) between %s and %s.\n",
               n_cases, total_pairs, n_backends, base_label, head_label)
        exit 0
    }
    ' "$base_file" "$head_file"
}

BASE_OUT="$TMP_DIR/base.hashes"
HEAD_OUT="$TMP_DIR/head.hashes"

if ((SELF_CHECK == 1)); then
    run_probe "$REPO_ROOT" "$BASE_OUT" "run1" "$TARGET_DIR"
    run_probe "$REPO_ROOT" "$HEAD_OUT" "run2" "$TARGET_DIR"
    compare_hashes "$BASE_OUT" "$HEAD_OUT" "run1" "run2"
else
    BASE_WT="$TMP_DIR/base_wt"
    git -C "$REPO_ROOT" worktree add --detach --quiet "$BASE_WT" "$BASE_REF"
    WORKTREES+=("$BASE_WT")

    if [[ "$HEAD_REF" == "HEAD" ]]; then
        HEAD_DIR="$REPO_ROOT"
    else
        HEAD_WT="$TMP_DIR/head_wt"
        git -C "$REPO_ROOT" worktree add --detach --quiet "$HEAD_WT" "$HEAD_REF"
        WORKTREES+=("$HEAD_WT")
        HEAD_DIR="$HEAD_WT"
    fi

    run_probe "$BASE_WT" "$BASE_OUT" "$BASE_REF" "$BASE_TARGET_DIR"
    run_probe "$HEAD_DIR" "$HEAD_OUT" "$HEAD_REF" "$HEAD_TARGET_DIR"
    compare_hashes "$BASE_OUT" "$HEAD_OUT" "$BASE_REF" "$HEAD_REF"
fi

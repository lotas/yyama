#!/bin/sh
# Snapshot test for `yyama connect pi` (the only connect target built so far).
# Pure-string output, deterministic given --url/--model, per the connect spec's
# testing section. Run: ./tests/connect_test.sh
set -eu

YYAMA="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)/yyama"
# Ignore any user config so output is deterministic regardless of the host.
export YYAMA_CONFIG=/dev/null
unset YYAMA_API_URL YYAMA_API_PORT 2>/dev/null || true

fail() { echo "FAIL: $1" >&2; exit 1; }

# 1. Default url + model.
got=$("$YYAMA" connect pi)
expected='Add this provider to ~/.pi/agent/models.json:

{
  "providers": {
    "yyama": {
      "baseUrl": "http://host.docker.internal:8081/v1",
      "api": "openai-completions",
      "apiKey": "local",
      "models": [{ "id": "local" }]
    }
  }
}

Run:  pi --model yyama/local'
[ "$got" = "$expected" ] || { printf '%s\n' "$got" >&2; fail "default output mismatch"; }

# 2. --url and --model overrides flow into the block and the run line.
got=$("$YYAMA" connect pi --url http://host.docker.internal:8081/v1 --model mlx-reasoning)
case "$got" in *'"baseUrl": "http://host.docker.internal:8081/v1"'*) ;; *) fail "--url not honored" ;; esac
case "$got" in *'"id": "mlx-reasoning"'*) ;; *) fail "--model not honored in models[]" ;; esac
case "$got" in *'pi --model yyama/mlx-reasoning'*) ;; *) fail "--model not honored in run line" ;; esac

# 3. Unknown tool, not-yet-built tools, and missing tool all exit non-zero.
if "$YYAMA" connect bogus    >/dev/null 2>&1; then fail "unknown tool should exit non-zero"; fi
if "$YYAMA" connect claude   >/dev/null 2>&1; then fail "unbuilt tool should exit non-zero"; fi
if "$YYAMA" connect          >/dev/null 2>&1; then fail "missing tool should exit non-zero"; fi

echo "PASS: connect pi"

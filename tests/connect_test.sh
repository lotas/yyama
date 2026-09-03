#!/bin/sh
# Tests for `yyama connect pi`. Uses --print for output assertions and a temp
# HOME for the write/merge path, so the real ~/.pi/agent/models.json is never
# touched. Needs jq (as the command itself does). Run: ./tests/connect_test.sh
set -eu

YYAMA="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)/yyama"
export YYAMA_CONFIG=/dev/null      # ignore host config so output is deterministic
unset YYAMA_API_URL 2>/dev/null || true

command -v jq >/dev/null 2>&1 || { echo "SKIP: jq not installed"; exit 0; }
fail() { echo "FAIL: $1" >&2; exit 1; }

CATALOG_N=$("$YYAMA" connect pi --print | jq '.providers.yyama.models | length')

# 1. --print emits the full catalog as valid JSON with the expected shape.
# The default baseUrl is platform-specific: host.docker.internal on macOS, this
# machine's LAN IP (or localhost) on Linux -- so pin YYAMA_OS for each case.
js=$(YYAMA_API_PORT=8081 YYAMA_OS=Darwin "$YYAMA" connect pi --print)
printf '%s' "$js" | jq -e '.providers.yyama.baseUrl == "http://host.docker.internal:8081/v1"' >/dev/null || fail "default macOS baseUrl wrong"
YYAMA_API_PORT=8081 YYAMA_OS=Linux "$YYAMA" connect pi --print | jq -e '.providers.yyama.baseUrl | test("^http://[0-9.]+:8081/v1$") or . == "http://localhost:8081/v1"' >/dev/null || fail "default Linux baseUrl wrong"
printf '%s' "$js" | jq -e '.providers.yyama.api == "openai-completions"' >/dev/null || fail "api wrong"
printf '%s' "$js" | jq -e '.providers.yyama.apiKey == "local"' >/dev/null || fail "apiKey wrong"
[ "$CATALOG_N" -ge 21 ] || fail "expected the full catalog (>=21 models), got $CATALOG_N"
# id = repo path, name = yyama alias, for a known model.
printf '%s' "$js" | jq -e '.providers.yyama.models[] | select(.name=="mlx-reasoning") | .id == "mlx-community/Qwen3.6-35B-A3B-4bit"' >/dev/null || fail "mlx-reasoning id/name wrong"
# mtp/mtp-max are intentionally excluded.
printf '%s' "$js" | jq -e 'any(.providers.yyama.models[]; .name=="mtp") | not' >/dev/null || fail "mtp should be excluded"
# the Qwen3.8 / Gemma-31B additions are registered too.
printf '%s' "$js" | jq -e '.providers.yyama.models[] | select(.name=="qwen38") | .id == "unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL"' >/dev/null || fail "qwen38 id/name wrong"
printf '%s' "$js" | jq -e 'any(.providers.yyama.models[]; .name=="gemma-xl")' >/dev/null || fail "gemma-xl missing"

# 2. --model limits output to a single entry, named from the catalog.
js=$("$YYAMA" connect pi --print --model mlx-community/Qwen3.6-35B-A3B-4bit)
printf '%s' "$js" | jq -e '.providers.yyama.models | length == 1' >/dev/null || fail "--model should yield one entry"
printf '%s' "$js" | jq -e '.providers.yyama.models[0].name == "mlx-reasoning"' >/dev/null || fail "--model name not from catalog"

# 3. --url overrides the baseUrl.
"$YYAMA" connect pi --print --url http://localhost:9999/v1 | jq -e '.providers.yyama.baseUrl == "http://localhost:9999/v1"' >/dev/null || fail "--url not honored"

# 4. Write path: fresh HOME -> file created with the full catalog.
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
HOME="$tmp" "$YYAMA" connect pi >/dev/null
cfg="$tmp/.pi/agent/models.json"
[ -f "$cfg" ] || fail "models.json not created"
[ "$(jq '.providers.yyama.models | length' "$cfg")" = "$CATALOG_N" ] || fail "written catalog incomplete"

# 5. Merge preserves an existing unrelated provider and writes a .bak.
mkdir -p "$tmp/.pi/agent"
printf '{ "providers": { "openai": { "apiKey": "sk-x" } } }\n' > "$cfg"
HOME="$tmp" "$YYAMA" connect pi >/dev/null
jq -e '.providers.openai.apiKey == "sk-x"' "$cfg" >/dev/null || fail "merge dropped existing provider"
jq -e '.providers.yyama.models | length >= 21' "$cfg" >/dev/null || fail "merge did not add yyama"
[ -f "$cfg.bak" ] || fail "no .bak backup written"

# 6. Unknown tool, not-yet-built tools, and missing tool all exit non-zero.
if "$YYAMA" connect bogus --print >/dev/null 2>&1; then fail "unknown tool should exit non-zero"; fi
if "$YYAMA" connect codex --print >/dev/null 2>&1; then fail "unbuilt tool should exit non-zero"; fi
if "$YYAMA" connect                >/dev/null 2>&1; then fail "missing tool should exit non-zero"; fi

echo "PASS: connect pi ($CATALOG_N models in catalog)"

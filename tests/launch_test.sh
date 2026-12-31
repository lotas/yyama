#!/bin/sh
# Tests for the llama.cpp launch path: which binary is picked and which flags
# reach it, per platform. Puts stub llama-server / llama-cli / llama binaries on
# PATH that just print their argv (no llama.cpp needed), runs yyama with
# YYAMA_WEBUI=0 (no uvx) and YYAMA_OS overridden, and asserts on the command
# line. Run: ./tests/launch_test.sh
set -eu

YYAMA="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)/yyama"
export YYAMA_CONFIG=/dev/null YYAMA_WEBUI=0 YYAMA_HOST=127.0.0.1
unset YYAMA_CTX YYAMA_KV YYAMA_KV_K YYAMA_NOMM YYAMA_DRAFT YYAMA_NGL YYAMA_CPU_MOE YYAMA_MOE_CACHE YYAMA_MTP YYAMA_EFFORT YYAMA_CUDA_GRAPHS GGML_CUDA_DISABLE_GRAPHS 2>/dev/null || true

fail() { echo "FAIL: $1" >&2; exit 1; }

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/split" "$tmp/unified"
# Stubs: print "<name> <args>" on one line so assertions can grep for flags.
for b in llama-server llama-cli; do
  printf '#!/bin/sh\nprintf "%%s" "%s"; printf " %%s" "$@"; printf " [graphs=%%s]\\n" "${GGML_CUDA_DISABLE_GRAPHS:-on}"\n' "$b" >"$tmp/split/$b"
  chmod +x "$tmp/split/$b"
done
printf '#!/bin/sh\nprintf "%%s" "llama"; printf " %%s" "$@"; echo\n' >"$tmp/unified/llama"
chmod +x "$tmp/unified/llama"

# run <os> <bindir> <yyama args...> -> the stub's argv line (stderr: set -x noise dropped)
run() {
  _os="$1"; _bin="$2"; shift 2
  PATH="$_bin:$PATH" YYAMA_OS="$_os" "$YYAMA" "$@" 2>/dev/null | grep -E '^(llama-server|llama-cli|llama) '
}
has() { printf '%s' "$1" | grep -q -- "$2" || fail "$3: expected '$2' in: $1"; }
hasnt() { printf '%s' "$1" | grep -q -- "$2" && fail "$3: unexpected '$2' in: $1" || true; }

# 1. macOS: full Metal offload + mlock, split binaries.
out=$(run Darwin "$tmp/split" gemma)
has "$out" '^llama-server ' mac
has "$out" '-hf unsloth/gemma-4-12b-it-GGUF:UD-Q4_K_XL' mac
has "$out" '-ngl 99' mac
has "$out" '--mlock' mac
has "$out" '--flash-attn on' mac
has "$out" '--jinja' mac
has "$out" '--port 8080' mac
hasnt "$out" '--no-webui' mac

# 2. Linux: no -ngl / --mlock (llama.cpp's -ngl auto + --fit split the model itself).
out=$(run Linux "$tmp/split" gemma)
hasnt "$out" '-ngl' linux
hasnt "$out" '--mlock' linux
has "$out" '--flash-attn on' linux
has "$out" '--cache-reuse 256' linux

# 3. Linux with only the unified 'llama' binary -> 'llama serve' / 'llama cli'.
out=$(run Linux "$tmp/unified" gemma)
has "$out" '^llama serve ' unified-server
out=$(run Linux "$tmp/unified" gemma cli)
has "$out" '^llama cli ' unified-cli
hasnt "$out" '-cnv' unified-cli
# split binaries win when both are present
out=$(run Linux "$tmp/split:$tmp/unified" gemma)
has "$out" '^llama-server ' prefer-split

# 4. Offload knobs on both platforms.
out=$(YYAMA_NGL=20 run Linux "$tmp/split" coder)
has "$out" '-ngl 20' ngl-linux
out=$(YYAMA_NGL=40 run Darwin "$tmp/split" coder)
has "$out" '-ngl 40' ngl-mac
hasnt "$out" '-ngl 99' ngl-mac
out=$(YYAMA_CPU_MOE=all run Linux "$tmp/split" reasoning-max)
has "$out" '--cpu-moe' cpu-moe-all
out=$(YYAMA_CPU_MOE=12 run Linux "$tmp/split" gemma-pro)
has "$out" '--n-cpu-moe 12' cpu-moe-n

# 4b. CUDA graphs: off on Linux by default (crash workaround), YYAMA_CUDA_GRAPHS=1 re-enables; untouched on macOS.
out=$(run Linux "$tmp/split" gemma)
has "$out" '[graphs=1]' graphs-linux-off
out=$(YYAMA_CUDA_GRAPHS=1 run Linux "$tmp/split" gemma)
has "$out" '[graphs=on]' graphs-linux-on
out=$(run Darwin "$tmp/split" gemma)
has "$out" '[graphs=on]' graphs-mac

# 5. Qwen3.8 aliases: repo, 16K ctx, preserve_thinking, reasoning_effort via YYAMA_EFFORT.
out=$(run Linux "$tmp/split" qwen38)
has "$out" '-hf unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL' qwen38
has "$out" '--ctx-size 16384' qwen38
has "$out" '--chat-template-kwargs {"preserve_thinking":true}' qwen38
out=$(YYAMA_EFFORT=medium run Linux "$tmp/split" qwen38-lite)
has "$out" '-hf unsloth/Qwen3.8-27B-GGUF:UD-Q3_K_XL' qwen38-lite
has "$out" '--chat-template-kwargs {"preserve_thinking":true,"reasoning_effort":"medium"}' effort
out=$(run Darwin "$tmp/split" qwen38-max)
has "$out" '-hf unsloth/Qwen3.8-27B-GGUF:UD-Q6_K_XL' qwen38-max
out=$(run Darwin "$tmp/split" qwen38-q5)
has "$out" '-hf unsloth/Qwen3.8-27B-GGUF:UD-Q5_K_XL' qwen38-q5
has "$out" '--chat-template-kwargs {"preserve_thinking":true}' qwen38-q5

# 5b. Ornith: bartowski repo, 16K ctx, and no preserve_thinking (its template lacks it).
out=$(run Darwin "$tmp/split" ornith)
has "$out" '-hf bartowski/Ornith-1.5-35B-A3B-GGUF:Q4_K_M' ornith
has "$out" '--ctx-size 16384' ornith
hasnt "$out" preserve_thinking ornith
# 5c. Bonsai: file pinned with --hf-file (the ':Q2_0' tag resolves to the fork-only
# PQ2_0), Qwen3.8 template kwargs, 16K ctx; old llama.cpp builds are refused.
out=$(run Linux "$tmp/split" bonsai)
has "$out" '-hf prism-ml/Ternary-Bonsai-2.5-27B-GGUF ' bonsai
has "$out" '--hf-file Ternary-Bonsai-2.5-27B-Q2_0.gguf' bonsai
has "$out" '--chat-template-kwargs {"preserve_thinking":true}' bonsai
has "$out" '--ctx-size 16384' bonsai
for d in "old:11000 (deadbeef)" "new:11556 (deadbeef)" "semver:1.0.0 (build 12726, commit deadbeef)" "semverold:1.0.0 (build 11000, commit deadbeef)"; do
  mkdir -p "$tmp/${d%%:*}"
  printf '#!/bin/sh\n[ "$1" = --version ] && { echo "version: %s"; exit 0; }\n[ "$1" = --help ] && { echo "-lm, --load-mode MODE"; exit 0; }\nprintf "llama-server"; printf " %%s" "$@"; echo\n' "${d#*:}" >"$tmp/${d%%:*}/llama-server"
  chmod +x "$tmp/${d%%:*}/llama-server"
done
PATH="$tmp/old:$PATH" YYAMA_OS=Linux "$YYAMA" bonsai >/dev/null 2>"$tmp/err" && fail "bonsai should refuse llama.cpp b11000"
grep -q 'b11556' "$tmp/err" || fail "bonsai old-build error should name b11556"
out=$(run Linux "$tmp/new" bonsai)
has "$out" '--hf-file Ternary-Bonsai-2.5-27B-Q2_0.gguf' bonsai-new-build
out=$(run Linux "$tmp/semver" bonsai)
has "$out" '--hf-file Ternary-Bonsai-2.5-27B-Q2_0.gguf' bonsai-semver-build
PATH="$tmp/semverold:$PATH" YYAMA_OS=Linux "$YYAMA" bonsai >/dev/null 2>&1 && fail "bonsai should refuse 1.0.0 (build 11000)"
# Builds that know --load-mode get it instead of the removed --mlock (macOS only).
out=$(run Darwin "$tmp/semver" gemma)
has "$out" '--load-mode mmap+mlock' load-mode
hasnt "$out" '--mlock' load-mode
out=$(PATH="$tmp/old:$PATH" YYAMA_OS=Linux "$YYAMA" gemma 2>/dev/null | grep '^llama-server ')
has "$out" '-hf unsloth/gemma-4-12b-it' old-build-other-models-ok
# 5d. Qwen4-35B-A3B: Engram (per_layer_token_embd, the 11.5GB shard 2) pinned to
# CPU memory, Qwen3.8-style kwargs, 16K ctx, b12969+ required. On macOS --mlock
# is dropped so the Engram can page from SSD instead of being wired into RAM.
out=$(run Linux "$tmp/split" qwen4)
has "$out" '-hf unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M' qwen4
has "$out" '-ot per_layer_token_embd=CPU' qwen4
has "$out" '--chat-template-kwargs {"preserve_thinking":true}' qwen4
has "$out" '--ctx-size 16384' qwen4
out=$(YYAMA_EFFORT=low run Darwin "$tmp/split" qwen4-lite)
has "$out" '-hf unsloth/Qwen4-35B-A3B-GGUF:UD-Q2_K_XL' qwen4-lite
has "$out" '-ot per_layer_token_embd=CPU' qwen4-lite
has "$out" '"reasoning_effort":"low"' qwen4-lite
hasnt "$out" mlock qwen4-lite-mac
out=$(run Darwin "$tmp/split" qwen38)
has "$out" '--mlock' qwen38-mac-keeps-mlock
mkdir -p "$tmp/q4old" "$tmp/q4new"
for d in q4old:12968 q4new:12969; do
  printf '#!/bin/sh\n[ "$1" = --version ] && { echo "version: 1.1.1 (build %s, commit deadbeef)"; exit 0; }\nprintf "llama-server"; printf " %%s" "$@"; echo\n' "${d#*:}" >"$tmp/${d%%:*}/llama-server"
  chmod +x "$tmp/${d%%:*}/llama-server"
done
PATH="$tmp/q4old:$PATH" YYAMA_OS=Linux "$YYAMA" qwen4 >/dev/null 2>"$tmp/err" && fail "qwen4 should refuse llama.cpp b12968"
grep -q 'b12969' "$tmp/err" || fail "qwen4 old-build error should name b12969"
grep -q 'garbage' "$tmp/err" && fail "qwen4 old-build error shouldn't claim garbage output"
out=$(run Linux "$tmp/q4new" qwen4)
has "$out" '-hf unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M' qwen4-new-build
# 5e. Qwen4 speed flags (jeena.net/qwen4-35b-a3b). A build whose --help knows
# --moe-cache-mib gets all experts in RAM + a 2800 MiB GPU expert cache + -ub 1024
# (Linux only); b13005+ gets built-in MTP drafting, 1 token, without '-fit off'.
mkdir -p "$tmp/q4mtp"
printf '#!/bin/sh\n[ "$1" = --version ] && { echo "version: 1.1.1 (build 13005, commit deadbeef)"; exit 0; }\n[ "$1" = --help ] && { echo "--moe-cache-mib N"; echo "-lm, --load-mode MODE"; exit 0; }\nprintf "llama-server"; printf " %%s" "$@"; echo\n' >"$tmp/q4mtp/llama-server"
chmod +x "$tmp/q4mtp/llama-server"
out=$(run Linux "$tmp/q4mtp" qwen4)
has "$out" '--cpu-moe --moe-cache-mib 2800 -ub 1024' moe-cache
has "$out" '--spec-type draft-mtp --spec-draft-n-max 1' qwen4-mtp
hasnt "$out" '-fit off' qwen4-mtp-keeps-fit
has "$out" '--no-mmproj-offload' qwen4-mmproj-cpu
out=$(YYAMA_MOE_CACHE=4096 YYAMA_CPU_MOE=30 run Linux "$tmp/q4mtp" qwen4)
has "$out" '--n-cpu-moe 30' moe-cache-own-split
has "$out" '--moe-cache-mib 4096' moe-cache-size
hasnt "$out" '--cpu-moe' moe-cache-own-split
out=$(YYAMA_MOE_CACHE=0 YYAMA_MTP=0 run Linux "$tmp/q4mtp" qwen4)
hasnt "$out" 'moe-cache' moe-cache-off
hasnt "$out" 'spec-type' mtp-off
out=$(YYAMA_MOE_CACHE=3000 run Linux "$tmp/q4mtp" reasoning-max)
has "$out" '--cpu-moe --moe-cache-mib 3000' moe-cache-any-moe
out=$(run Linux "$tmp/q4mtp" reasoning-max)
hasnt "$out" 'moe-cache' moe-cache-opt-in-elsewhere
out=$(run Darwin "$tmp/q4mtp" qwen4)
hasnt "$out" 'moe-cache' moe-cache-not-on-mac
hasnt "$out" 'no-mmproj-offload' mmproj-gpu-on-mac
has "$out" '--spec-draft-n-max 1' qwen4-mtp-mac
# b12969..b13004: model runs, but no MTP (with a note); no --moe-cache-mib in --help -> --fit.
PATH="$tmp/q4new:$PATH" YYAMA_OS=Linux "$YYAMA" qwen4 2>"$tmp/err" >"$tmp/out" || true
out=$(grep '^llama-server ' "$tmp/out")
hasnt "$out" 'spec-type' qwen4-old-mtp
hasnt "$out" 'moe-cache' qwen4-old-moe-cache
grep -q 'b13005' "$tmp/err" || fail "qwen4 should say MTP needs b13005"
grep -q 'moe-cache-mib' "$tmp/err" || fail "qwen4 should say the expert cache was skipped"
out=$(run Linux "$tmp/split" gemma-xl)
has "$out" '-hf unsloth/gemma-4-31B-it-GGUF:UD-Q4_K_XL' gemma-xl

# 6. Existing knobs still ride through.
out=$(YYAMA_CTX=max YYAMA_KV=q8_0 run Linux "$tmp/split" gemma)
has "$out" '--ctx-size 0' ctx-max
has "$out" '--cache-type-k f16 --cache-type-v q8_0' kv
out=$(YYAMA_NOMM=1 run Linux "$tmp/split" gemma server --top-n-sigma 1)
has "$out" '--no-mmproj' nomm
has "$out" '--top-n-sigma 1' passthrough

# 7. MLX aliases refuse to run off macOS; unknown aliases fail on both.
if PATH="$tmp/split:$PATH" YYAMA_OS=Linux "$YYAMA" mlx-coder >/dev/null 2>&1; then fail "mlx alias should fail on Linux"; fi
if PATH="$tmp/split:$PATH" YYAMA_OS=Linux "$YYAMA" bogus >/dev/null 2>&1; then fail "unknown alias should fail"; fi

# 8. No llama.cpp at all -> exit 127 with a platform-specific hint.
set +e
msg=$(PATH="$tmp:/usr/bin:/bin" YYAMA_OS=Linux "$YYAMA" gemma 2>&1); rc=$?
set -e
[ "$rc" = 127 ] || fail "missing llama.cpp should exit 127 (got $rc)"
printf '%s' "$msg" | grep -q 'llama.app/install.sh' || fail "Linux install hint missing"
set +e
msg=$(PATH="$tmp:/usr/bin:/bin" YYAMA_OS=Darwin "$YYAMA" gemma 2>&1); rc=$?
set -e
printf '%s' "$msg" | grep -q 'brew install llama.cpp' || fail "macOS install hint missing"

# 9. list: every catalog alias appears; the MLX header flags the platform.
list=$(YYAMA_OS=Linux "$YYAMA" list)
for a in nano fast coder qwen38-lite qwen38 qwen38-q5 qwen38-max qwen4-lite qwen4 bonsai reasoning-max ornith reasoning-xl gemma gemma-pro gemma-xl vision mtp mlx-ornith mlx-qwen38; do
  printf '%s' "$list" | grep -q " $a " || fail "list missing $a"
done
printf '%s' "$list" | grep -q 'Apple Silicon only' || fail "list should flag MLX as macOS-only on Linux"
YYAMA_OS=Darwin "$YYAMA" list | grep -q 'Apple Silicon only' && fail "list should not flag MLX on macOS" || true

echo "PASS: launch (platform offload, unified binary, qwen38/gemma-xl, knobs)"

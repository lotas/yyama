# Linux / NVIDIA support + Qwen3.8 / Gemma-4-31B aliases

**Date:** 2026-09-03
**Status:** Built

## Goal

Run the same `yyama` on a third box — Ryzen 7 7800X3D, 64 GB DDR5, RTX 4070 Super
12 GB (Nobara Linux) — next to the 16 GB M4 mini and the 48 GB M4 Pro, and add the
models worth having on a 12 GB card + lots of RAM. No change to macOS behavior.

## What differs on Linux

Detected once as `YYAMA_OS=$(uname -s)` (overridable for tests). Only four things key
off it:

| concern | macOS | Linux |
|---|---|---|
| GPU offload | `-ngl 99 --mlock` (unified memory) | nothing: llama.cpp's `-ngl auto` + `--fit on` split VRAM+RAM, experts-to-RAM first for MoE |
| LAN IP | `route -n get` / `ipconfig getifaddr` | `ip -4 route get` src, then `hostname -I` |
| MLX aliases | run | refuse with a clear error (MLX is Apple-Silicon-only) |
| `connect pi` default URL | `host.docker.internal` | the LAN IP (Linux Docker doesn't resolve the former without `--add-host`) |

`--mlock` is dropped on Linux (needs a raised memlock ulimit; the weights that matter
sit in VRAM). Everything else — flash attention, `--jinja`, `--cache-reuse`,
`--no-context-shift`, KV knobs, projector handling, Open WebUI — is shared.

## llama.cpp packaging

Official releases have no Linux CUDA tarball; the official installer
(`curl -LsSf https://llama.app/install.sh | sh`) probes the GPU and installs the unified
`llama` binary, where `llama serve` == `llama-server` and `llama cli` == `llama-cli`.
`llama_cmd server|cli` resolves the split binary first, then `llama <sub>`, and exits 127
with a per-platform install hint otherwise.

## Why "let --fit do it" instead of hand-tuned `-ngl` / `--n-cpu-moe`

The right split depends on the quant, the context size, the KV quant and what else is
using the card. `--fit` (default on, 1 GiB margin) measures free VRAM at launch and
adjusts only the arguments the user left unset, so a blank default is both correct and
self-updating. `YYAMA_NGL` and `YYAMA_CPU_MOE` (`all` | N) exist for pinning when the
guess is wrong — e.g. forcing `--cpu-moe` for a MoE to keep the whole context in VRAM.

## New aliases

| alias | repo | why |
|---|---|---|
| `qwen38-lite` | `unsloth/Qwen3.8-27B-GGUF:UD-Q3_K_XL` (13.1 GB) | the 12–16 GB cut; mostly in VRAM on the 4070 |
| `qwen38` | `unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL` (17.6 GB) | successor to `coder`: same 27B dense, plus vision and `reasoning_effort` |
| `qwen38-max` | `unsloth/Qwen3.8-27B-GGUF:UD-Q6_K_XL` (25.3 GB) | ≥Q6 coding floor, 48 GB |
| `gemma-xl` | `unsloth/gemma-4-31B-it-GGUF:UD-Q4_K_XL` (18.8 GB) | the one Gemma 4 the catalog lacked (max quality, dense) |

Qwen3.8-27B's chat template takes `preserve_thinking` (kept, as on Qwen3.6) and
`reasoning_effort` (`xhigh` default; `YYAMA_EFFORT` sets it via the same
`--chat-template-kwargs`). Qwen's thinking-mode sampling for 3.8 is `temp 1.0 / top_p 0.95 /
top_k 20`, so it gets its own preset. Not added: `Qwen3.8-Flash-Next` (125B-A6B, 111 GB
at Q4 — over 64 GB RAM even at Q2) and the 2.4T flagship.

Existing aliases are untouched; `list` and the README gain a second fit column
(`12 GB GPU`) next to the `16 GB` one.

## Tests

`tests/launch_test.sh` puts stub `llama-server` / `llama-cli` / `llama` binaries on
`PATH`, runs `yyama` with `YYAMA_OS` pinned to each platform and `YYAMA_WEBUI=0`, and
asserts on the argv that reaches the stub (offload flags, binary choice, new aliases,
knobs, error paths). `tests/connect_test.sh` pins `YYAMA_OS` for the platform-specific
default URL. `make test` runs both; neither needs llama.cpp or `uvx`.

## Found on the first real run (2026-09-03, build 10679)

- `llama cli` rejects `-cnv` (chat is the default now) — flag dropped.
- Open WebUI never started: distro `uv` has `python-downloads = manual`, so
  `uvx --python 3.11` failed silently in the log. `UV_PYTHON_DOWNLOADS=automatic` is now
  set for that launch, and a watcher prints "Open WebUI is up" or the log tail.
- Second chat turn and exit crashed with `cublasCreate_v2: the resource allocation
  failed` with 6.5 GB VRAM free: the build's multi-stream graph optimization creates a
  cuBLAS handle on a non-zero stream during capture. `GGML_CUDA_GRAPH_OPT=0` fixed the
  turn only; `GGML_CUDA_DISABLE_GRAPHS=1` fixed both and is now the Linux default
  (`YYAMA_CUDA_GRAPHS=1` re-enables).
- `nano` at 104 tok/s decode / 305 tok/s prompt with graphs on, before the crash.
- Not a yyama issue but hit during downloads: the box's MT7921 Wi-Fi firmware hangs under
  sustained throughput (driver-level ASPM / powersave fixes, or Ethernet).

## Not verified here

The launch tests exercise flag construction only. The CUDA build, the `--fit` split
and the tok/s claims in the README come from llama.cpp's docs and the model cards; the
first real run on the 4070 (`yyama reasoning-max`, then `yyama qwen38-lite`) is the
integration check.

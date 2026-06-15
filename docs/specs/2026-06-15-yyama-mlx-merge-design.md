# Merge `yyama-mlx` into a single `yyama` command

**Date:** 2026-06-15
**Status:** Approved (design)

## Goal

Users shouldn't have to know whether a model runs on llama.cpp or MLX. Collapse
the two launchers (`yyama`, `yyama-mlx`) into a single self-contained `yyama`
command. MLX models are exposed under an `mlx-` alias prefix; the script routes
to the correct backend internally.

This is a consolidation refactor — no new functionality. Each backend keeps its
current behavior exactly.

## Dispatch rule

The model argument's `mlx-` prefix is the only routing signal:

- `yyama mlx-coder` / `mlx-fast` / `mlx-reasoning` / `mlx-xl` → **MLX backend**
  (`uvx mlx_lm`).
- Any other alias (`coder`, `nano`, `gemma`, …) → **llama.cpp backend**
  (existing logic, unchanged).

Free-form `org/name` HuggingFace repos are **dropped** — only baked-in aliases
are supported. New models worth keeping get hardcoded into the catalog.

Errors:
- Unknown `mlx-*` alias → error, then print the MLX catalog.
- Unknown plain alias → error, then print the llama.cpp catalog.

## Model catalog

### llama.cpp (GGUF) — unchanged

`nano`, `nano-max`, `fast`, `coder`, `coder-max`, `reasoning`, `reasoning-max`,
`reasoning-xl`, `gemma`, `gemma-max`, `vision`, `mtp`, `mtp-max`.

### MLX — re-aliased with `mlx-` prefix

| alias | repo |
|---|---|
| `mlx-fast`      | `mlx-community/Qwen3-4B-Instruct-2507-4bit` |
| `mlx-coder`     | `mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit` |
| `mlx-reasoning` | `mlx-community/Qwen3.6-35B-A3B-4bit` |
| `mlx-xl`        | `mlx-community/Qwen3-Next-80B-A3B-Instruct-4bit` |

## Single-file structure

`yyama-mlx` is deleted. The merged `yyama` is laid out as:

1. **Shared prologue** — load `~/.config/yyama.conf`; set all defaults from both
   scripts: llama's `YYAMA_CTX` / `YYAMA_KV` / `YYAMA_NOMM` / `YYAMA_DRAFT` plus
   MLX's `MLX_PORT` / `WEBUI_PORT` / `MLX_WEBUI` / `MLX_API_URL` /
   `MLX_MAX_TOKENS` / `MLX_LM`, and the shared `YYAMA_CACHE` / `YYAMA_HOST` /
   `YYAMA_PORT` / `THREADS` / `HF_TOKEN`. Export both `LLAMA_CACHE` and
   `HF_HUB_CACHE` (both derive from `YYAMA_CACHE`).
2. **`usage()`** — merged help covering both backends and the `mlx-` convention.
3. **`edit_config()`** — starter template includes the MLX vars; the
   active-settings dump shows both groups.
4. **`list_models()`** — one catalog with two labeled sections:
   *llama.cpp (GGUF)* then *MLX*. MLX rows are shown with their `mlx-` aliases.
   Cache `*` marks use a GGUF-glob check (`mark_gguf`) for llama rows and a
   `*.safetensors` check (`mark_mlx`) for MLX rows.
5. **Arg handling** — `list` / `config` / `-h` subcommands as today; then parse
   `MODEL`, then an optional `server` | `cli` `MODE`.
6. **Two backend runners** — `run_llama` (current llama.cpp body) and `run_mlx`
   (current MLX body, including the Open WebUI launch and its `EXIT`/`INT`/`TERM`
   trap-based cleanup). Dispatch selects one by the `mlx-` prefix.

## Behavior preserved per backend

- **llama.cpp**: built-in web UI on `:8080`; `cli` mode uses `llama-cli`; all
  `YYAMA_CTX` / `YYAMA_KV` / `YYAMA_NOMM` / `YYAMA_DRAFT` and MTP handling intact.
- **MLX**: OpenAI-compatible API on `:8081`, Open WebUI on `:8080` (with its
  trap-based cleanup); `cli` mode uses `mlx_lm.chat`; all `MLX_*` knobs intact.

The two backends never run simultaneously, so sharing `:8080` for the UI is fine
and unchanged. Backend-specific env vars simply don't apply to the other backend.

## Other files

- **Makefile**: `SCRIPTS := yyama` (drop `yyama-mlx`); `make list` runs only
  `./yyama list`.
- **README**: collapse the two-command story into one; document the `mlx-`
  prefix, the merged catalog, and updated usage examples.

## Out of scope

- Free-form / literal HuggingFace repo support (intentionally removed).
- Running both backends at once / separate UI ports.
- Any change to model flags, quants, or defaults.

# `yyama connect` — wire up coding CLIs to local models

**Date:** 2026-06-15
**Status:** Approved (design)

## Problem

yyama and yyama-mlx run local models behind an OpenAI-compatible HTTP API
(yyama on `:8080/v1`, yyama-mlx on `:8081/v1`). Today, pointing a coding CLI
(Claude Code, Codex, OpenCode) at one of these servers requires the user to
hand-author each tool's provider config and know the per-tool quirks. Ollama
ships a turnkey path for this; yyama has none.

## Goal

Add a `connect` subcommand to both `yyama` and `yyama-mlx` that, given a target
tool, prints ready-to-paste config pointing that tool at the running local
server. For Claude Code it also launches the Anthropic→OpenAI translation proxy
the tool requires. A one-line startup hint advertises the command.

## Key constraint that shapes the design

| Tool | Native wire format | What it needs |
|------|--------------------|---------------|
| Codex | OpenAI (chat completions) | provider config only |
| OpenCode | OpenAI-compatible | provider config only |
| Claude Code | Anthropic Messages API (`/v1/messages`) | a translating proxy in front of yyama |

So `connect` is **print-only** for Codex/OpenCode and **print-plus-run-proxy**
for Claude Code.

## Command surface

```
yyama connect <claude|codex|opencode> [--url <base>] [--model <id>]
yyama-mlx connect <claude|codex|opencode> [--url <base>] [--model <id>]
```

- Default backend URL = the invoking script's own server:
  `http://$YYAMA_HOST:$YYAMA_PORT/v1` (`:8080`) for `yyama`,
  `$MLX_API_URL` (`:8081`) for `yyama-mlx`.
- `--url` overrides, so either script can target either backend (or a remote one).
- Default model id = `local` for yyama; the loaded MLX repo id for yyama-mlx.
  `--model` overrides.
- Unknown tool name → usage error listing the three supported tools.

## Components

### 1. Shared helper `lib/connect.sh`

The three printers and the proxy launcher are identical across `yyama` and
`yyama-mlx` except for the default URL/model. Factor them into a single
POSIX-sh file sourced by both scripts, rather than duplicating ~30 lines twice.
This is the repo's first shared lib; keep it focused on `connect` only.

Each script computes its own default `URL`/`MODEL`, parses `--url`/`--model`,
then calls the shared `connect_<tool>` function.

### 2. `connect codex` (print only, exits)

Prints a `~/.codex/config.toml` snippet and the launch command. Critical
detail: llama.cpp and mlx_lm serve **chat completions, not** OpenAI's Responses
API, so the provider must pin `wire_api = "chat"`.

```toml
[model_providers.yyama]
name = "yyama (local)"
base_url = "http://localhost:8080/v1"
wire_api = "chat"
```

Run line: `OPENAI_API_KEY=local codex -c model_provider=yyama -m local`
(dummy key; the server ignores it but the CLIs require one to be set).

### 3. `connect opencode` (print only, exits)

Prints an `opencode.json` provider block using the OpenAI-compatible adapter,
plus the run command:

```json
{
  "provider": {
    "yyama": {
      "npm": "@ai-sdk/openai-compatible",
      "options": { "baseURL": "http://localhost:8080/v1" },
      "models": { "local": {} }
    }
  }
}
```

### 4. `connect claude` (prints env, then runs the proxy in the foreground)

1. Verify the backend is reachable at `--url` (fail fast with a clear message
   if the server isn't running).
2. Launch LiteLLM via `uvx` (mirrors yyama-mlx's Open WebUI launch pattern),
   generating a small LiteLLM config that maps `<model>` to the OpenAI backend
   and exposes the Anthropic `/v1/messages` endpoint on `$YYAMA_PROXY_PORT`
   (default `4000`).
3. Print the exports to paste into **another** terminal, then block running the
   proxy until Ctrl-C:

```
export ANTHROPIC_BASE_URL=http://localhost:4000
export ANTHROPIC_AUTH_TOKEN=local
export ANTHROPIC_MODEL=local
export ANTHROPIC_SMALL_FAST_MODEL=local   # background/haiku calls also hit local
```

`ANTHROPIC_SMALL_FAST_MODEL` is set so Claude Code's background/small-model
calls route to the local model instead of a nonexistent Haiku.

### 5. Startup hint

After the existing server-start banner in both scripts, emit one line:

```
Tip: connect a coding CLI →  yyama connect claude | codex | opencode
```

## New config variables

| Var | Default | Purpose |
|-----|---------|---------|
| `YYAMA_PROXY_PORT` | `4000` | Anthropic-proxy port for `connect claude` |
| `YYAMA_LITELLM` | `litellm[proxy]` | Pinnable uvx target, mirroring `MLX_LM` |

## Out of scope (YAGNI)

- No writing/patching of other tools' config files (`connect` is print-only;
  the Claude path additionally runs a process but does not edit Claude config).
- No proxy for Codex/OpenCode — they speak OpenAI directly.
- No daemonizing/backgrounding the Claude proxy; it runs in the foreground.

## Testing

- `connect codex` / `connect opencode`: assert exact expected stdout against a
  snapshot (pure string output, fully deterministic given `--url`/`--model`).
- `connect claude`: a non-spawning path (guard such as `YYAMA_NO_PROXY=1` or
  `--print-only`) asserts the printed env block without launching uvx.
- Unknown tool / missing args: assert usage error and non-zero exit.
- Live proxy path (uvx → LiteLLM → backend → Claude Code): documented manual
  integration check in the README; not automated.

## Implementation notes / to verify at build time

- Re-verify each tool's current config schema against installed versions:
  Codex `config.toml` `model_providers` + `wire_api`; OpenCode `provider`
  block / adapter package name; Claude Code env var names.
- Confirm the LiteLLM invocation that exposes the Anthropic `/v1/messages`
  adapter and the exact `uvx --from '<YYAMA_LITELLM>' litellm ...` form.
- Confirm mlx_lm's `/v1/models` model id so `connect` prints a model name the
  MLX server will accept.

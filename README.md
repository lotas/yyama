# yyama

A tiny POSIX-`sh` wrapper for running a curated set of local models on Apple
Silicon **and Linux + NVIDIA**, across two backends behind **one command**:
[`llama.cpp`](https://github.com/ggml-org/llama.cpp) (GGUF; Metal on macOS, CUDA on
Linux) for the plain aliases, and [MLX](https://github.com/ml-explore/mlx) (`mlx-lm`
via `uvx`, Apple Silicon only) for aliases prefixed `mlx-`. One command picks the
model, quant, backend, and sane flags; a per-machine config file tunes it for the box
you're on (here: a 32 GB M6 Mac for daily use, a 48 GB M4 Pro for the heavy quants,
and a Ryzen 7800X3D / 64 GB / RTX 4070 Super 12 GB Linux desktop — see
[Linux / NVIDIA](#linux--nvidia-cuda)).

The `mlx-` prefix is the only routing signal: `yyama coder` runs the llama.cpp
coder, `yyama mlx-coder` runs the MLX one. Every llama.cpp launch gets flash attention
and native chat-template parsing (`--jinja`); on macOS also full Metal offload
(`-ngl 99`) and `--mlock` (weights pinned in RAM), while on Linux the offload is left
to llama.cpp's `--fit`, which splits a model larger than VRAM between the GPU and
RAM by itself. Server mode also enables `--cache-reuse` (a repeated
system-prompt prefix is reused from the KV cache across requests), `--no-context-shift`
(a hard stop when the window fills, instead of a silent quality cliff), and
`preserve_thinking` on the Qwen3.6 thinking models (so the cache actually hits across
agent turns) — all tuned for agent loops. See [Coding agents](#coding-agents).

## Requirements

- `llama.cpp` on `PATH` for the plain aliases — either the split binaries (`llama-server`, `llama-cli`; e.g. `brew install llama.cpp`) or the unified `llama` binary from the official installer (`curl -LsSf https://llama.app/install.sh | sh`, which auto-detects CUDA / ROCm / Vulkan / Metal). `yyama` uses whichever it finds (`llama serve` *is* `llama-server`).
- For the MLX models (`mlx-*` aliases, macOS only): [`uv`](https://docs.astral.sh/uv/) on `PATH` — e.g. `brew install uv`
- Models download from Hugging Face on first run into the shared `YYAMA_CACHE` (default `~/.cache/yyama`). For faster, un-rate-limited pulls of the big quants, authenticate once with `huggingface-cli login` (or set `HF_TOKEN` in env / `~/.config/yyama.conf`). Downloads resume if interrupted.

## Usage

```sh
yyama <model> [mode] [extra backend args...]
yyama list      # catalog (both backends) + which models are cached
yyama config    # create / show ~/.config/yyama.conf
yyama           # help
```

- `<model>` — an alias from the tables below. Plain aliases run on llama.cpp (append `-max` for the higher-quality quant); `mlx-*` aliases run on MLX (Apple Silicon only — they refuse to start elsewhere).
- `[mode]` — `server` (default) or `cli` (terminal chat). In `server` mode, **Open WebUI** opens at <http://localhost:8080> in front of the backend's OpenAI API on `:8081` (see [Web UI](#web-ui)); `YYAMA_WEBUI=0` opts out to the native path.
- Anything after that is passed straight through to the selected backend (`llama.cpp` or `mlx_lm`).

```sh
yyama coder                                # Qwen3.6-27B dense coder + web UI (32 GB)
yyama reasoning-max cli                    # full-quality 35B MoE, terminal chat (32 GB / 12 GB GPU + RAM)
yyama qwen38                               # Qwen3.8-27B: vision + reasoning_effort dial
yyama qwen4                                # Qwen4-35B-A3B MoE: 1M native context, Engram off-GPU
yyama mlx-coder                            # 30B MoE coder via MLX + Open WebUI
YYAMA_CTX=max YYAMA_KV=q8_0 yyama gemma     # full native context, KV-quantized
YYAMA_EFFORT=medium yyama qwen38           # dial Qwen3.8's thinking down for agent loops
```

## Models

Two fit columns. **32 GB** (M6 Mac): `+` fits · `~` tight — over macOS's default GPU cap
(~⅔ of RAM, ≈21 GB), so raise the wired limit (see [Tuning notes](#tuning-notes-apple-silicon)) · `x` needs the 48 GB Mac.
**12 GB GPU** (RTX 4070 Super + 64 GB RAM, Linux): `+` whole model in VRAM · `~` split
VRAM+RAM by `--fit` — a **MoE** stays fast that way (experts in RAM, attention on the
GPU), a **dense** model drops to single-digit tok/s.

| alias | model | quant | size | 32 GB | 12 GB GPU | native context |
|---|---|---|---|:---:|:---:|---|
| `nano`          | Qwen3.5-4B            | UD-Q5_K_XL | 3.25 GB | `+` | `+` | 256K (1M YaRN) |
| `nano-max`      | Qwen3.5-4B            | Q8_0       | 4.48 GB | `+` | `+` | 256K (1M YaRN) |
| `fast`          | Qwen3-8B              | UD-Q5_K_XL | 5.9 GB  | `+` | `+` | 32K (128K YaRN) |
| `coder`         | Qwen3.6-27B **dense**| UD-Q4_K_XL | ~16.5 GB| `+` | `~` | 256K (1M YaRN) |
| `coder-max`     | Qwen3.6-27B **dense**| Q6_K       | ~22 GB  | `~` | `~` | 256K (1M YaRN) |
| `qwen38-lite`   | Qwen3.8-27B **dense**| UD-Q3_K_XL | 13.1 GB | `+` | `~` | 256K (1M YaRN) |
| `qwen38`        | Qwen3.8-27B **dense**| UD-Q4_K_XL | 17.6 GB | `+` | `~` | 256K (1M YaRN) |
| `qwen38-q5`     | Qwen3.8-27B **dense**| UD-Q5_K_XL | 20.9 GB | `+` | `~` | 256K (1M YaRN) |
| `qwen38-max`    | Qwen3.8-27B **dense**| UD-Q6_K_XL | 25.3 GB | `x` | `~` | 256K (1M YaRN) |
| `bonsai`        | Ternary Bonsai 2.5 27B **dense** | Q2_0 (ternary) | 7.67 GB | `+` | `+` | 256K |
| `qwen4-lite`    | Qwen4-35B-A3B MoE    | UD-Q2_K_XL | 27.7 GB¹ | `+` | `~` | 1M |
| `qwen4`         | Qwen4-35B-A3B MoE    | UD-Q4_K_M  | 35.2 GB¹ | `~` | `~` | 1M |
| `reasoning`     | Qwen3.6-35B-A3B MoE  | UD-Q2_K_XL | 12.3 GB | `+` | `~` | 256K (1M YaRN) |
| `reasoning-max` | Qwen3.6-35B-A3B MoE  | UD-Q4_K_M  | 22.1 GB | `~` | `~` | 256K (1M YaRN) |
| `ornith`        | Ornith-1.5-35B-A3B MoE | Q4_K_M   | 21.9 GB | `~` | `~` | 256K (1M YaRN) |
| `reasoning-xl`  | Qwen3-Next-80B-A3B   | UD-Q3_K_XL | 35.6 GB | `x` | `~` | 256K |
| `gemma`         | gemma-4-12b-it       | UD-Q4_K_XL | 7.4 GB  | `+` | `+` | 256K |
| `gemma-max`     | gemma-4-12b-it       | UD-Q8_K_XL | 13.6 GB | `+` | `~` | 256K |
| `gemma-pro`     | gemma-4-26B-A4B QAT  | UD-Q4_K_XL | 14.2 GB | `+` | `~` | 256K |
| `gemma-xl`      | gemma-4-31B-it **dense** | UD-Q4_K_XL | 18.8 GB | `+` | `~` | 256K |
| `vision`        | gemma-4-E4B-it       | UD-Q4_K_XL | ~5.1 GB | `+` | `+` | 128K |
| `mtp`           | gemma-4-12b-it + MTP | UD-Q4_K_XL | ~7.9 GB | `+` | `+` | 256K |
| `mtp-max`       | gemma-4-12b-it + MTP | UD-Q8_K_XL | ~13.5 GB| `+` | `~` | 256K |

`nano` (Qwen3.5-4B) is the smallest all-round **tool-caller** (with thinking); `vision`
(gemma-4-E4B) is a tiny multimodal model that also takes **image/audio** input — handy
as a lightweight classifier. Every instruct model here supports tool calling via `--jinja`.

`reasoning-xl` (Qwen3-Next-80B-A3B) is the largest model that fits a 48 GB box: an 80B MoE
with only ~3B active params, so it keeps the same speed class as `reasoning-max` but with
far more knowledge. Its hybrid architecture is still young in `llama.cpp`, though — on
Apple Silicon it currently runs much faster under **MLX** (see [`mlx-xl`](#mlx-backend)).

**`coder` is Qwen3.6-27B dense — dense beats MoE for code.** A MoE's quality tracks roughly the
geometric mean of its total and active params, so the `reasoning` 35B-A3B MoE behaves like a
~19B dense (`sqrt(35·10) ≈ 19`) and is fast, while a true 27B dense is slower but noticeably
stronger on real coding tasks — which is why `coder` is the dense model and not a same-size MoE.
Reach for `reasoning`/`mlx-coder` (MoE) when you want speed over peak quality. `gemma-pro`
(gemma-4-26B-A4B, **QAT** build) is the non-coding workhorse — quantization-aware training keeps
near-`bf16` quality at 4-bit, and the 4B-active MoE is fast for docs, summaries, translation,
and code review.

On the 32 GB Mac the Q4 dense coders (`coder`, `qwen38`) fit with room for a 16K window;
the ≥Q6 `coder-max` (22 GB) is tight — raise the wired limit first — and `qwen38-max`
(25.3 GB) is 48 GB-only. For speed over peak quality, `mlx-coder` (MoE) is the fast one.

**`qwen38` is Qwen3.8-27B — the `coder`'s successor.** Same 27B dense shape, 256K native
(1M YaRN), but it adds **native vision** (image/video in — the projector is auto-fetched, as
with `gemma`) and a **`reasoning_effort` dial** (`xhigh` default, then `high`/`medium`/`low`/
`none`) that `yyama` exposes as `YYAMA_EFFORT`. It keeps `preserve_thinking`, so agent-loop
cache reuse works exactly as on `coder`. Qwen moved the recommended thinking-mode sampling
to `temp 1.0 / top_p 0.95 / top_k 20` for this generation, and the preset follows. The
family here is `qwen38-lite` (UD-Q3_K_XL, the 12 GB-GPU cut: mostly in-VRAM on the card;
the 32 GB Mac runs the Q5 instead), `qwen38` (UD-Q4_K_XL), `qwen38-q5` (UD-Q5_K_XL, 20.9 GB —
the best quant that stays under the 32 GB Mac's default GPU cap) and `qwen38-max` (UD-Q6_K_XL,
the ≥Q6 coding floor, 48 GB). The other Qwen3.8 releases don't fit these boxes: `Qwen3.8-Flash-Next` is a
125B-A6B hybrid (111 GB at Q4, 79 GB even at Q2) and the 2.4T flagship is datacenter-only.

**`bonsai` is Ternary Bonsai 2.5 27B** (PrismML, Apache 2.0): Qwen3.8-27B with ternary
{-1, 0, +1} weights, 7.67 GB. So the dense 27B fits entirely in the 12 GB card's VRAM and
uses about a quarter of the 32 GB Mac. PrismML reports 75.6 on SWE-bench Verified, against
80.6 for Qwen3.8 FP16 (vendor numbers, not checked here). It uses the Qwen3.8 template and
sampling, so `YYAMA_EFFORT` works, but only `xhigh` and `medium` behave differently. Two
gotchas, both handled by the alias:
- The repo's `:Q2_0` tag resolves to the `PQ2_0` file, which only
  [PrismML's llama.cpp fork](https://github.com/PrismML-Eng/llama.cpp) loads. So `bonsai`
  pins `Ternary-Bonsai-2.5-27B-Q2_0.gguf` with `--hf-file`.
- Stock llama.cpp builds older than **b11556** load `Q2_0` without error and produce
  garbage. `yyama` checks `--version` and refuses to start on those builds.

`--hf-file` also skips the vision projector, so the alias is text-only. The fork-only
`PTQ1_0` (5.99 GB, PrismML's pick for NVIDIA) and the MTP/MLX builds aren't wired up.

**`qwen4` is Qwen4-35B-A3B** (Apache 2.0): the successor to the Qwen3.6 MoE in `reasoning`/`reasoning-max`,
with the same 3B-active speed class, a **1M native context** and vision (the projector is auto-fetched).
It's also much bigger on disk. Besides the 35B MoE it carries a 20B **n-gram embedding table**
("Engram", tensor `per_layer_token_embd`), and unsloth ships that table as the second shard of every
quant (IQ4_NL, 11.5 GB). ¹ So the sizes split as model + Engram: `qwen4` is 23.7 + 11.5 GB and
`qwen4-lite` is 16.2 + 11.5 GB. The Engram is a per-token lookup, not matmul work, so both aliases pass
`-ot per_layer_token_embd=CPU`. Only the first shard needs VRAM or room under the Mac's GPU cap. On macOS
these two aliases also drop `--mlock`, so the table stays memory-mapped and pages in from the SSD instead
of being wired into the 32 GB. That's how `qwen4` fits the 32 GB Mac at all; raise the wired limit for
its 23.7 GB. On the 12 GB GPU the experts and the Engram go to RAM, and 35 GB fits the 64 GB easily.
The "n-gram" here is these embeddings, **not** n-gram speculative decoding.

It uses the Qwen3.8 thinking template and sampling (`temp 1.0 / top_p 0.95 / top_k 20`, `preserve_thinking`
on), but `reasoning_effort` takes `off`/`low`/`high`/`xhigh` (default `high`). `YYAMA_EFFORT` passes
the value through unchanged, so Qwen3.8's `medium`/`none` don't apply here. llama.cpp gained Qwen4
in **b12969** ([#33626](https://github.com/ggml-org/llama.cpp/pull/33626)); `yyama` refuses older
builds. On top of that, three speed settings from [a 12 GB-card write-up](https://jeena.net/qwen4-35b-a3b)
(37 → ~71 tok/s there; details and what was left out are in
[docs/notes/2026-12-11-qwen4-tuning.md](docs/notes/2026-12-11-qwen4-tuning.md)):
- **Built-in MTP drafting** with one token per step (`--spec-type draft-mtp --spec-draft-n-max 1`).
  Needs b13005+. Older builds skip it with a note. `YYAMA_MTP=0` turns it off.
- **Linux: GPU expert cache.** All experts go to RAM and the GPU keeps the hot ones in a 2800 MiB
  cache (`--cpu-moe --moe-cache-mib 2800 -ub 1024`). This replaces `--fit`'s fixed split.
  `YYAMA_MOE_CACHE` sets the size (`0` turns it off). Builds without the flag fall back to `--fit`.
- **Linux: vision encoder on the CPU** (`--no-mmproj-offload`), which gives back ~0.6 GB of VRAM.

Not wired up yet: swapping in a higher-precision Engram (`--ple`). Unsloth hasn't published benchmarks yet (the card
says "being finalized"), so whether it beats Qwen3.8-27B is unconfirmed here.

**`ornith` is Ornith-1.5-35B-A3B — an agentic coder on the MoE chassis.** It's Qwen3.5-35B-A3B
post-trained for SWE and terminal-agent work (MIT), so it runs in the same 3B-active speed class
as `reasoning-max` while scoring higher on the agent benchmarks on its card — the fast alternative
to the dense `coder`/`qwen38` on the 32 GB Mac. It's a thinking model (sampling `temp 0.6 /
top_p 0.95 / top_k 20`). There's no unsloth build of 1.5, so the GGUF is bartowski's imatrix
`Q4_K_M` (21.9 GB, tight: raise the wired limit). Its template has no `preserve_thinking` kwarg,
so agent-loop cache reuse is weaker than on the Qwen3.6/3.8 aliases. Still experimental here.

`gemma-xl` (gemma-4-31B, dense) is the maximum-quality Gemma 4 — vision, 256K — and fits
the 32 GB Mac; on the 12 GB card it runs split like the other dense models, so `gemma-pro`
(the 4B-active MoE) stays the *fast* Gemma there and `gemma-xl` the smart one.

> **Quant floor for coding.** Don't run a coder below ~`Q6` if you can fit it. Low quants
> (`Q4` and under) loop more and botch edit/tool calls; the re-rolls cost more wall-clock than
> the slightly slower decode of a higher quant. `coder-max` (`Q6_K`) exists for this — what
> you optimize is task-completion time, not tokens/sec.

Defaults use a conservative 8–16K context so they're safe on 32 GB. The agentic
tool-callers (`coder`, `coder-max`, `reasoning-max`) default to **16K**, not 8K:
unreliable tool calls — hallucinated or truncated JSON — are the single most common
local-model complaint, and a window that the system prompt + tool schemas + a couple of
turns overflow is a prime cause. The low-RAM `reasoning` (Q2) cut stays at 8K; every box
here now runs `reasoning-max`, so prefer that for tool work. Run any model at its full
trained window with `YYAMA_CTX=max` (on the 32 GB Mac pair it with `YYAMA_KV=q8_0` so the
larger KV cache still fits).

> **Sizing it on your hardware.** [llmcheck.net/benchmarks](https://llmcheck.net/benchmarks)
> compares tok/s across Mac/GPU configs and model sizes — a quick reality check for "what
> will this alias actually do on my box" before committing a download.

> **MTP note:** the `mtp` aliases are experimental. On Apple Silicon the multi-token-
> prediction speedup is marginal and can occasionally garble markup in agent UIs — use
> `gemma` for everyday work and reach for `mtp` only to benchmark.

> **Watch: DiffusionGemma.** A diffusion LLM (`diffusiongemma-26B-A4B-it`, same Gemma-4
> MoE family) is reported to decode *much* faster for single-user, low-concurrency
> inference — exactly yyama's case — by generating in parallel rather than one token at a
> time. Not added yet: it's bleeding-edge (Candle-only port so far; no `llama.cpp`/`mlx-lm`
> support) and quality drops off on harder benchmarks vs an equal-size autoregressive model.
> One to revisit once mainline runtimes support it.

## Web UI

In `server` mode, **[Open WebUI](https://github.com/open-webui/open-webui)** is the
front-end for **both** backends. The active backend runs as a pure OpenAI-compatible API
on `:8081` (`YYAMA_API_PORT`), and Open WebUI opens at <http://localhost:8080>
(`WEBUI_PORT`), pre-pointed at it:

```
browser ─► Open WebUI (:8080) ─► backend OpenAI API (:8081)
                                  llama-server --no-webui  |  mlx_lm.server
```

Open WebUI runs via `uvx` (no install beyond [`uv`](https://docs.astral.sh/uv/)) in the
background and is stopped automatically when you quit (incl. Ctrl-C). **The first run is
slow** — `uvx` installs well over a gigabyte of dependencies before the UI answers, which can
take several minutes with nothing visible; `yyama` prints `Open WebUI is up` once the port
responds, and the log tail if it dies first. Logs go to `$TMPDIR/yyama-webui.log`. Only one backend runs at a
time, so both share the `:8081` API port. The UI runs without a sign-in screen
(`WEBUI_AUTH=False`) — export `WEBUI_AUTH=True` for accounts. Its state (sqlite db,
uploads, secret key) lives in `WEBUI_DATA_DIR` (default `$YYAMA_CACHE/open-webui`), so
nothing is written to your launch directory.

**Opt-out (`YYAMA_WEBUI=0`)** falls back to each backend's native behavior — and llama
then needs no `uvx`/Python:

- **llama** → `llama-server`'s own lightweight built-in UI (+ API) on `:8080`.
- **mlx** → `mlx_lm.server` API-only on `:8081` (MLX has no UI of its own).

### Sampling defaults

`yyama` sets Open WebUI's `DEFAULT_MODEL_PARAMS` automatically based on the model's
family, so each model gets sane sampling out of the box (and — because
`ENABLE_PERSISTENT_CONFIG=False` — it's reapplied on every launch). It's a **baseline**:
anything you tweak per-model or per-chat in the UI still wins.

| family | aliases | defaults |
|---|---|---|
| Qwen3 thinking | `nano`, `nano-max`, `fast`, `coder`, `coder-max`, `reasoning`, `reasoning-max`, `ornith`, `mlx-reasoning`, `mlx-reasoning-max`, `mlx-ornith` | `temp 0.6, top_p 0.95, top_k 20, repetition_penalty 1.1, repetition_context_size 256` |
| Qwen3.8 / Qwen4 thinking | `qwen38-lite`, `qwen38`, `qwen38-q5`, `qwen38-max`, `bonsai`, `qwen4-lite`, `qwen4`, `mlx-qwen38` | `temp 1.0, top_p 0.95, top_k 20, repetition_penalty 1.1, repetition_context_size 256` |
| Qwen instruct | `reasoning-xl`, `mlx-fast`, `mlx-coder`, `mlx-xl` | `temp 0.7, top_p 0.8, top_k 20, repetition_penalty 1.1, repetition_context_size 256` |
| Gemma | `gemma`, `gemma-max`, `gemma-pro`, `gemma-xl`, `vision`, `mtp`, `mtp-max` | `temp 1.0, top_p 0.95, top_k 64, repetition_penalty 1.1, repetition_context_size 256` |

The preset now carries the **anti-loop pair** (`repetition_penalty` + `repetition_context_size`)
as well as `top_k`. The `repetition_context_size 256` matters: `mlx_lm.server`'s default
lookback is only **20 tokens** — too short to even see a multi-line repetition — so a bare
penalty does nothing. These ride to the backend through Open WebUI's `DEFAULT_MODEL_PARAMS`;
whether a given key actually reaches the model depends on Open WebUI forwarding it (the
MLX server also gets a sampling floor server-side — see [MLX backend](#mlx-backend)). Override
the whole preset with `YYAMA_PARAMS` (raw JSON), e.g. `YYAMA_PARAMS='{"temperature":0.3}' yyama coder`,
or `YYAMA_PARAMS='{}'` to send none. For a stubborn loop, raise `repetition_penalty` toward `1.3`.

> **LAN access (no reverse proxy needed).** Binding `0.0.0.0` (the `YYAMA_HOST` default) means the UI answers on **both** `localhost` *and* your Mac's LAN IP at once — so on launch `yyama` prints both URLs:
> ```
> yyama: launching Open WebUI -> http://localhost:8080
>                                http://192.168.1.42:8080  (LAN)
> ```
> Open it from another machine at the LAN URL. You do **not** need to change `YYAMA_API_URL`: Open WebUI proxies API calls *server-side* (its backend on the Mac dials `localhost:8081`), so the browser never contacts the backend API directly — no CORS, no hardcoded-`localhost`. (Set `YYAMA_HOST=127.0.0.1` to bind localhost-only; the LAN line is then omitted.)

> **Running the UI in Docker?** The UI reaches the API at `YYAMA_API_URL` (default `http://localhost:8081/v1`). When Open WebUI runs in a container (Docker/OrbStack) but the backend runs natively, the container's `localhost` is *not* your Mac — so the UI shows *"Server unavailable."* Point it at the host instead:
> ```sh
> YYAMA_API_URL=http://host.docker.internal:8081/v1 yyama mlx-reasoning
> ```

> **`--no-webui` caveat:** a [known llama.cpp bug](https://github.com/ggml-org/llama.cpp/issues/18155) makes `--no-webui` a no-op in some builds, so llama's own UI may *also* stay reachable on `:8081`. Harmless — you use Open WebUI on `:8080`; the `:8081` API is identical either way.

## MLX backend

`llama.cpp` uses its own **Metal** backend (hand-written compute shaders); it does *not*
use [MLX](https://github.com/ml-explore/mlx), Apple's array framework built around unified
memory and the Neural Accelerators. For most models the two are close, but for the newest
MoE architectures (e.g. Qwen3-Next) MLX is currently **~2× faster** on Apple Silicon, since
`llama.cpp`'s support for them is still maturing.

The `mlx-*` aliases run on MLX via `mlx-lm` (through `uvx`, no install beyond
[`uv`](https://docs.astral.sh/uv/)). `cli` mode is a terminal chat (`mlx_lm.chat`);
`server` mode is fronted by [Open WebUI](#web-ui) exactly like the llama.cpp backend.
Models download into the **same shared cache** (`YYAMA_CACHE`) in the standard HuggingFace
`models--org--name/` layout, sitting beside the GGUF repos; `yyama list` marks cached ones
with `*`.

> **Answers truncated mid-sentence / thinking model shows the drop-down but no answer?**
> 1. **Token cap (most common).** `mlx_lm.server`'s built-in default is only **512** `max_tokens`, so when a client omits the limit the answer is cut off at 512 (a thinking model can even spend the whole budget thinking and emit nothing — "Thought for Ns" then silence). `yyama` now passes `--max-tokens` server-side (default **16384**) for MLX models, so this is fixed regardless of what the UI sends. It's an output ceiling, not a preallocation — the KV cache grows lazily, so a high value costs nothing until an answer is actually that long. The default is safe on 32 GB and 48 GB alike; lower it (`MLX_MAX_TOKENS=8192 yyama mlx-xl`) only on a tight 48 GB box where the 80B weights leave little headroom. Don't rely on Open WebUI's **Max Tokens** field: it isn't always sent, which is why the server default matters.
> 2. **Greedy decoding → endless loops.** `mlx_lm.server` defaults to **temperature 0** (and all penalties off) whenever the client under-specifies sampling — the classic cause of a model spiraling into repeated lines (e.g. emitting `new Platform(...)` forever). `yyama` now passes a **server-side sampling floor** (`--temp/--top-p/--top-k/--min-p`, per model family) to `mlx_lm.server`, so it's never silently greedy regardless of the client (Open WebUI, a coding harness, or raw `curl`). Override it with `MLX_SAMPLING` (raw flags), or `MLX_SAMPLING=' '` to disable.
> 3. **Repetition penalty (the real loop-killer).** Temperature/top-p/top-k alone can't break a degenerate loop — once a pattern dominates, only a penalty on already-emitted tokens helps. `mlx_lm.server` reads `repetition_penalty` **per request only** (no CLI flag), and — critically — its `repetition_context_size` default is just **20 tokens**, far too small to catch a multi-line loop. `yyama` puts `repetition_penalty 1.1` + `repetition_context_size 256` in Open WebUI's sampling defaults so the chat path delivers them; **coding harnesses / raw API callers should send the same in each request.** Empirically (Qwen3-Coder-30B, a "make a platformer" prompt) this cut the longest repeated run from 32 lines to 4 and let the model finish cleanly; bump to `1.3` for a stubborn loop.
>
> If a model thinks *too* much for the task, disable thinking per-request with `chat_template_kwargs:{"enable_thinking":false}` (`mlx_lm.server` honors it) — this is why `fast` uses a dedicated non-thinking model.

| alias | model | quant | size | note |
|---|---|---|---|---|
| `mlx-fast`      | Qwen3-4B-Instruct-2507   | 4-bit | ~2.4 GB  | snappy **non-thinking** — answers directly (ideal for the chat UI) |
| `mlx-coder`     | Qwen3-Coder-30B-A3B MoE  | 4-bit | ~17.2 GB | non-thinking coder, 3B active — fast; agentic coding & tool use |
| `mlx-reasoning` | Qwen3.6-35B-A3B MoE      | 4-bit | ~20.4 GB | frontier reasoner — MLX twin of `reasoning-max` (tight on 32 GB) |
| `mlx-ornith`    | Ornith-1.0-35B MoE       | 4-bit | ~20.4 GB | agentic coder MoE (tight on 32 GB) — **1.0**, see below |
| `mlx-qwen38`    | Qwen3.8-27B **dense**    | 5-bit | ~19.4 GB | MLX twin of `qwen38-q5` (thinking; no `YYAMA_EFFORT` dial on MLX) |
| `mlx-reasoning-max` | Qwen3.6-35B-A3B MoE  | 6-bit | ~26 GB   | same model, near-lossless 6-bit (quality option, 48 GB) |
| `mlx-xl`        | Qwen3-Next-80B-A3B MoE   | 4-bit | ~44.8 GB | smartest; **tight** on 48 GB (see note) |

```sh
yyama mlx-reasoning             # 35B reasoner: Open WebUI + OpenAI API on :8081
yyama mlx-xl cli                # 80B MoE, terminal chat
```

> **Why `mlx-ornith` is Ornith 1.0.** The Ornith-1.5 MLX builds are either bf16 / 6-bit
> (69 / 28 GB — too big for 32 GB) or OptiQ mixed-precision, which needs `import optiq` and
> won't load in plain `mlx-lm`. `mlx-community/Ornith-1.0-35B-4bit` is the plain-MLX build that
> fits; the GGUF `ornith` is the 1.5.

> **48 GB note:** `mlx-xl` at 4-bit is 44.8 GB and must fit in GPU-wired memory, leaving little
> headroom. If it OOMs, raise the limit: `sudo sysctl iogpu.wired_limit_mb=44000` (resets on
> reboot). The GGUF `reasoning-xl` (35.6 GB) is the roomier — if slower — alternative.

## Linux / NVIDIA (CUDA)

The same script runs on a Linux box with an NVIDIA card; only the llama.cpp aliases apply
(`mlx-*` refuse to start — MLX is Apple-Silicon-only). Reference box: **Ryzen 7 7800X3D,
64 GB DDR5, RTX 4070 Super 12 GB** (Nobara).

**Install llama.cpp.** The official releases ship no Linux CUDA tarball (CPU / Vulkan / ROCm
only — CUDA builds are Windows-only), so use the official installer, which probes the GPU and
fetches a CUDA build:

```sh
curl -LsSf https://llama.app/install.sh | sh     # -> ~/.local/bin/llama  (SKIP_CUDA=1 to force Vulkan)
```

That installs the unified `llama` binary: `llama serve` is `llama-server`, `llama cli` is
`llama-cli`. `yyama` picks up either packaging (split binaries win if both are on `PATH`).

**How a 12 GB card runs 22 GB models.** `yyama` passes **no `-ngl`** on Linux, so llama.cpp's
defaults apply: `-ngl auto` plus `--fit on` measure the free VRAM (leaving a 1 GiB margin for
the desktop) and decide the split themselves — and for a MoE they park the **experts** in RAM
first (`--n-cpu-moe`), keeping attention and the shared layers on the GPU. Only the ~3–4 B
*active* parameters are touched per token, so a 22 GB `reasoning-max` or 14 GB `gemma-pro`
decodes at a very usable clip even though most of the file lives in system RAM. A **dense**
model gets the same split, but every parameter is touched per token, so decode is bound by
the RAM half (DDR5 ≈ 60 GB/s vs the card's 500): a half-offloaded 27B lands in the single
digits tok/s. That's the whole logic of the `12 GB GPU` column:

- **Fully in VRAM, fast:** `nano`, `fast`, `gemma`, `vision`, `mtp` — the everyday set.
- **MoE, experts in RAM, still fast:** `reasoning-max` (35B-A3B), `qwen4` (35B-A3B, Engram in RAM too), `gemma-pro` (26B-A4B QAT),
  `reasoning-xl` (80B-A3B, 35.6 GB — fits the 64 GB comfortably). On this box there's no
  reason to run the low-RAM `reasoning` (Q2) cut: the Q4 `reasoning-max` costs nothing extra.
- **Dense, split, slow but strong:** `qwen38-lite` (13.1 GB — only a couple of GB spill, so
  it's the fastest Qwen3.8 here), `qwen38`, `coder`, `gemma-xl`. Use them when quality
  matters more than latency, or as the "implement" half of a plan-with-frontier workflow.

**Knobs.** Leave them blank and `--fit` does the right thing; they exist for when it doesn't:

| variable | effect |
|---|---|
| `YYAMA_NGL=N` | pin the GPU layer count (`-ngl N`) instead of `auto` |
| `YYAMA_CPU_MOE=all` / `=N` | force every expert (`--cpu-moe`) or the first N layers' experts (`--n-cpu-moe N`) into RAM — the manual, always-safe MoE setting on 12 GB |
| `YYAMA_KV=q8_0` | as on the Mac: quantize the *value* cache to fit a bigger window; leave K at f16 |
| `YYAMA_EFFORT=medium` | Qwen3.8 only: `reasoning_effort` (`none`/`low`/`medium`/`high`/`xhigh`) |
| `YYAMA_CUDA_GRAPHS=1` | re-enable CUDA graphs (off by default on Linux — see below) |

**CUDA graphs are off by default on Linux.** The llama.app builds (b10679 as of this
writing) crash on the **second** chat turn, and again on exit, with
`cublasCreate_v2: the resource allocation failed` — with gigabytes of VRAM free. The cause
is their multi-stream CUDA-graph optimization, which creates a cuBLAS handle lazily on a
non-zero stream in the middle of graph capture, where allocations are illegal.
`GGML_CUDA_GRAPH_OPT=0` cures the turn but not the exit; `GGML_CUDA_DISABLE_GRAPHS=1` cures
both, so `yyama` exports it on Linux. The cost is some decode speed (most visible on small
models — the 4B `nano` did 104 tok/s with graphs on). When a build without the bug lands,
set `YYAMA_CUDA_GRAPHS=1` in `~/.config/yyama.conf` to get graphs back.

`--mlock` is not passed on Linux (it needs a raised `memlock` ulimit, and the weights that
matter for speed sit in VRAM anyway), and `THREADS` stays at 8 — the 7800X3D's physical
core count, which is what llama.cpp's CPU side wants (not the 16 SMT threads).

**Networking.** `YYAMA_HOST=0.0.0.0` binds the LAN as on the Mac, and the launch banner
prints the LAN URL (found via the default route). `yyama connect pi` defaults to that LAN
IP on Linux rather than `host.docker.internal`, which Linux Docker doesn't resolve without
`--add-host=host.docker.internal:host-gateway`; `--url` overrides as before.

> **Sizing reality check.** Before a 20 GB download, check [llmcheck.net/benchmarks](https://llmcheck.net/benchmarks)
> for this GPU class. The rule of thumb above (MoE ≈ fast, dense ≈ slow when split) is
> the thing to remember; exact tok/s depends on how much `--fit` had to spill.

## API & images

In `server` mode the active backend exposes an **OpenAI-compatible** REST API on `:8081`
(`YYAMA_API_PORT`) — this is what Open WebUI talks to, and any OpenAI client can use it
too; just point it at the local server with a throwaway key:

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8081/v1", api_key="local")
client.chat.completions.create(model="local", messages=[{"role": "user", "content": "hi"}])
```

(In the `YYAMA_WEBUI=0` native opt-out, llama.cpp serves its API on `:8080` instead.)

Endpoints: `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/embeddings`.

**Images / vision** work out of the box on the multimodal models (`gemma`, `gemma-xl`,
`qwen38`, `mtp`) — the projector is loaded by default. Send an image the standard OpenAI way (useful for things
like classification):

```python
client.chat.completions.create(model="local", messages=[{"role": "user", "content": [
    {"type": "text", "text": "What's in this image?"},
    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,<...>"}},
]}])
```

Set `YYAMA_NOMM=1` when you want **text-only** use and would rather reclaim the
projector's RAM (e.g. a coding agent next to a big dense model on the 32 GB Mac). Leave it unset to keep vision on.
One catch: `llama-server` **disables `--cache-reuse` whenever a projector is loaded**
(`cache_reuse is not supported by multimodal`), and `-hf` auto-loads the projector for every
model that ships one (`nano`, `gemma`, `qwen38`, …). So for an agent loop that depends on
prefix reuse, run the model text-only: `YYAMA_NOMM=1 yyama qwen38`.

## Coding agents

The Open WebUI front-end is the *chat* path; for *coding* the point of `yyama` is the plain
OpenAI-compatible endpoint on `:8081`. Point any harness at it — most experience with local
coding models lives here, not in the chat box. Run a coder headless and aim a tool at it:

```sh
YYAMA_WEBUI=0 yyama coder              # serve Qwen3.6-27B on :8080, OpenAI API, no Open WebUI
# or keep the UI and use the API on :8081 alongside it:
yyama coder                            # Open WebUI on :8080, OpenAI API on :8081
```

Wire it into a harness by base URL + a throwaway key (`local`) + model name (`local`):

- **[pi](https://pi.dev)** — the most-recommended harness for local models; small system
  prompt, append-only context (good for cache reuse), MCP + web-search extensions.
- **[OpenCode](https://github.com/sst/opencode)** / **[Crush](https://github.com/charmbracelet/crush)** — Crush ships a smaller system prompt and built-in LSP.
- **Claude Code / aider / Continue** — anything that takes an OpenAI base URL works; set it to
  `http://localhost:8081/v1` (or `http://<mac-lan-ip>:8081/v1` from another machine).

Two things matter far more than tokens/sec for getting usable agent runs:

- **Keep the context append-only.** `--cache-reuse` (and the speedup it buys) only pays off if
  the harness doesn't rewrite the prompt prefix each turn. Harnesses that mutate the system
  prompt every turn defeat the KV cache and reprocess everything; prefer ones that append.
  This is also why `yyama` enables `preserve_thinking` on the Qwen3.6 thinking models — without
  it the reasoning trace is dropped each turn and the whole previous turn has to be re-run.
- **Give it web search.** A web-search/-fetch tool (e.g. an Exa or Perplexity MCP) is the single
  biggest quality multiplier for a local model — it closes the knowledge gap that the smaller
  weights leave open.
- **Give tool-callers enough context.** Agent runs front-load a big system prompt and tool
  schemas before any real work; an 8K window overflows within a turn or two and the model
  starts hallucinating or truncating tool-call JSON. The agentic aliases default to 16K for
  this reason — raise it further (`YYAMA_CTX=…`) on a roomy box rather than starving the agent.
- **Send a repetition penalty in each request.** The MLX server can't take one as a launch flag,
  so a harness hitting the API directly should include `repetition_penalty: 1.1` and
  `repetition_context_size: 256` in every request — otherwise long generations (big HTML files,
  level data) can spiral into endless repeated lines. `yyama`'s server-side floor stops the
  *greedy* case, but the penalty is what kills a degenerate loop, and it only arrives per-request.

Set expectations: a ~30 B local model is "a junior you must steer," not a senior. It shines on
well-scoped, well-specified tasks (name the files to touch, state the architecture, decompose
the work) and flounders on open-ended ones. A common pattern is to **plan with a frontier model
and implement locally** (or implement locally and review with a frontier model). And keep the
working context modest: quality and speed degrade well before the max window — compacting or
starting a fresh turn around 75 % of the window beats riding it to the limit.

> **Loops at long context?** If a model spirals into repetition deep into a session, try
> llama.cpp's `top-n-sigma` sampler — pass it straight through: `yyama coder server --top-n-sigma 1`.
> Long-context coherence is largely a sampling problem, and `top-n-sigma` holds up where
> `top_p`/`top_k` degrade.

## Settings

Set in `~/.config/yyama.conf` (created by `yyama config`) or as environment variables.
Precedence: **env var > config file > built-in default**. `yyama config` prints the
active values.

Shared:

| variable | default | meaning |
|---|---|---|
| `YYAMA_CACHE` | `~/.cache/yyama` | shared model cache for both backends (GGUF **and** MLX); both use the HuggingFace `models--org--name/` layout, so one dir holds everything |
| `YYAMA_HOST`  | `0.0.0.0`           | server bind address (`127.0.0.1` = localhost only) |
| `THREADS`     | `8`                 | CPU threads (physical cores; set it per box in the config — 8 suits the 8-core 7800X3D) |

Front-end / ports (both backends):

| variable | default | meaning |
|---|---|---|
| `YYAMA_WEBUI`    | `1`                 | `1` = Open WebUI front-end; `0` = native (llama's own UI / MLX API-only) |
| `WEBUI_PORT`     | `8080`              | Open WebUI port (also llama's native UI port when `YYAMA_WEBUI=0`) |
| `YYAMA_API_PORT` | `8081`              | backend OpenAI-compatible API port (`llama-server` / `mlx_lm.server`) |
| `YYAMA_API_URL`  | `http://localhost:$YYAMA_API_PORT/v1` | URL Open WebUI dials (proxied server-side; use `host.docker.internal` if the UI runs in a container) |
| `YYAMA_PARAMS`   | auto per family     | Open WebUI sampling baseline (JSON); blank = auto, or e.g. `{"temperature":0.3}` / `{}` for none |
| `WEBUI_DATA_DIR` | `$YYAMA_CACHE/open-webui` | Open WebUI state dir (db, uploads, secret key) |

llama.cpp (plain aliases):

| variable | default | meaning |
|---|---|---|
| `YYAMA_CTX`   | per-model default   | `max` = full native window, or an explicit token count |
| `YYAMA_KV`    | `f16`               | **value**-cache quant; `q8_0` reclaims KV RAM. The **key** cache stays `f16` (see below) |
| `YYAMA_KV_K`  | `f16`               | **key**-cache quant; opt in only if you need the headroom — quantizing K breaks tool calls (see below) |
| `YYAMA_NOMM`  | off (projector on)  | skip the multimodal projector on `gemma`/`qwen38`/`mtp` for text-only use (frees RAM) |
| `YYAMA_DRAFT` | none                | draft-model HF repo for speculative decoding (e.g. a 0.5B for the dense coder) |
| `YYAMA_NGL`   | platform default    | GPU layers: blank = `-ngl 99` on macOS, nothing on Linux (llama.cpp's `-ngl auto` + `--fit` split the model); a number pins it |
| `YYAMA_CPU_MOE` | auto (`--fit`)    | MoE experts kept in RAM: `all` (`--cpu-moe`) or `N` layers (`--n-cpu-moe N`) — see [Linux / NVIDIA](#linux--nvidia-cuda) |
| `YYAMA_MOE_CACHE` | per model (`qwen4*`: 2800) | Linux: GPU cache in MiB for MoE experts kept in RAM (`--moe-cache-mib`, adds `--cpu-moe` unless `YYAMA_CPU_MOE` is set); `0` = off; try a number on any MoE |
| `YYAMA_MTP`   | per model (`qwen4*`: on) | `0` turns off the built-in MTP speculative drafting |
| `YYAMA_EFFORT` | model default      | `reasoning_effort`: Qwen3.8 (`qwen38*`) takes `none`/`low`/`medium`/`high`/`xhigh`; Qwen4 (`qwen4*`) takes `off`/`low`/`high`/`xhigh` |
| `YYAMA_CUDA_GRAPHS` | off on Linux    | `1` re-enables CUDA graphs; blank exports `GGML_CUDA_DISABLE_GRAPHS=1` to dodge the llama.app-build crash (see [Linux / NVIDIA](#linux--nvidia-cuda)) |

> **Why K and V are split.** Setting `YYAMA_KV=q8_0` quantizes only the **value** cache and
> leaves the **key** cache at `f16`. Quantizing the key cache is what corrupts tool-call JSON
> and sends models into loops in practice, so it's off by default; `f16` K + `q8_0` V keeps
> agentic tool use reliable while still clawing back a good chunk of KV RAM. Set `YYAMA_KV_K`
> too only when you need the absolute maximum context and can tolerate the quality hit.

MLX (`mlx-*` aliases):

| variable | default | meaning |
|---|---|---|
| `MLX_LM`         | `mlx-lm`            | mlx-lm version spec, e.g. `mlx-lm==0.27.1` |
| `MLX_MAX_TOKENS` | `16384`             | server-side output cap (mlx_lm.server's own default of 512 truncates) |
| `MLX_SAMPLING`   | auto per family     | server-side sampling floor flags for `mlx_lm.server` (avoids greedy loops); blank = auto, or e.g. `--temp 0.7 --top-p 0.8 --top-k 20 --min-p 0`, or `' '` to disable |

`YYAMA_CACHE` is shared: `yyama` exports it as `LLAMA_CACHE` for the llama.cpp side and
as `HF_HUB_CACHE` for the MLX side. Because every model — GGUF or MLX — is stored as a
`models--org--name/` directory, you can move existing downloads into one place by hand:

```sh
mkdir -p ~/.cache/yyama
mv ~/.cache/llama.cpp/models--*        ~/.cache/yyama/   # GGUFs
mv ~/.cache/huggingface/hub/models--*  ~/.cache/yyama/   # MLX repos
```

## Tuning notes (Apple Silicon)

(The Linux/CUDA equivalents live in [Linux / NVIDIA](#linux--nvidia-cuda).)

- **`--flash-attn`** keeps KV-cache growth in check as conversations get longer.
- **`--mlock`** pins weights in RAM so macOS doesn't page the model out under memory
  pressure — essential when a model fills most of the 32 GB. Newer llama.cpp removed the
  flag; `yyama` passes `--load-mode mmap+mlock` (same effect) when the build supports it.
- **`--no-context-shift`** (server mode) makes a full window an error instead of a silent
  slide — with agents you want to notice and compact, not degrade quietly mid-task.
- **`--cache-reuse` + `preserve_thinking`** make repeat-prefix requests cheap *and* keep the
  cache warm across Qwen3.6 thinking turns — the combination is what makes agent loops fast.
- **KV cache:** quantize the **value** cache (`YYAMA_KV=q8_0`) but leave the **key** cache at
  `f16`; quantizing K is what breaks tool-call JSON and triggers loops.
- **Quant for coding:** prefer `≥ Q6` (`coder-max`). Lower quants loop and botch edits, and
  the re-rolls cost more wall-clock than the slower decode of a higher quant.
- On 32 GB, macOS caps GPU-wired memory at ~⅔ of RAM (≈21 GB). For the `~` rows
  (`coder-max`, `reasoning-max`, `mlx-reasoning`) or a big context, raise it:
  `sudo sysctl iogpu.wired_limit_mb=26000` (resets on reboot; leaves ~6 GB for macOS).

# yyama

A tiny POSIX-`sh` wrapper for running a curated set of local models on Apple
Silicon, across two backends behind **one command**:
[`llama.cpp`](https://github.com/ggml-org/llama.cpp) (GGUF, Metal) for the plain
aliases, and [MLX](https://github.com/ml-explore/mlx) (`mlx-lm` via `uvx`) for
aliases prefixed `mlx-`. One command picks the model, quant, backend, and sane
flags; a per-machine config file tunes it for the box you're on (here: a 16 GB M4
mini for daily use and a 48 GB M4 Pro for the heavy quants).

The `mlx-` prefix is the only routing signal: `yyama coder` runs the llama.cpp
coder, `yyama mlx-coder` runs the MLX one. Every llama.cpp launch gets full Metal
offload (`-ngl 99`), flash attention, `--mlock` (weights pinned in RAM), and native
chat-template parsing (`--jinja`). Server mode also enables `--cache-reuse`, so a
repeated system-prompt prefix is reused from the KV cache across requests — handy
for agent loops.

## Requirements

- `llama.cpp` on `PATH` (`llama-server`, `llama-cli`) — e.g. `brew install llama.cpp` — for the plain aliases
- For the MLX models (`mlx-*` aliases): [`uv`](https://docs.astral.sh/uv/) on `PATH` — e.g. `brew install uv`
- Models download from Hugging Face on first run into the shared `YYAMA_CACHE` (default `~/.cache/yyama`). For faster, un-rate-limited pulls of the big quants, authenticate once with `huggingface-cli login` (or set `HF_TOKEN` in env / `~/.config/yyama.conf`). Downloads resume if interrupted.

## Usage

```sh
yyama <model> [mode] [extra backend args...]
yyama list      # catalog (both backends) + which models are cached
yyama config    # create / show ~/.config/yyama.conf
yyama           # help
```

- `<model>` — an alias from the tables below. Plain aliases run on llama.cpp (append `-max` for the 48 GB-class quant); `mlx-*` aliases run on MLX.
- `[mode]` — `server` (default) or `cli` (terminal chat). In `server` mode, **Open WebUI** opens at <http://localhost:8080> in front of the backend's OpenAI API on `:8081` (see [Web UI](#web-ui)); `YYAMA_WEBUI=0` opts out to the native path.
- Anything after that is passed straight through to the selected backend (`llama.cpp` or `mlx_lm`).

```sh
yyama coder                                # 16 GB-safe coder + web UI (llama.cpp)
yyama reasoning-max cli                    # full-quality 35B MoE, terminal chat (48 GB)
yyama mlx-coder                            # 30B MoE coder via MLX + Open WebUI
YYAMA_CTX=max YYAMA_KV=q8_0 yyama gemma     # full native context, KV-quantized
```

## Models

Fit on 16 GB: `+` fits · `~` tight · `x` needs 48 GB.

| alias | model | quant | size | 16 GB | native context |
|---|---|---|---|:---:|---|
| `nano`          | Qwen3.5-4B            | UD-Q5_K_XL | 3.25 GB | `+` | 256K (1M YaRN) |
| `nano-max`      | Qwen3.5-4B            | Q8_0       | 4.48 GB | `+` | 256K (1M YaRN) |
| `fast`          | Qwen3-8B              | UD-Q5_K_XL | 5.9 GB  | `+` | 32K (128K YaRN) |
| `coder`         | Qwen2.5-Coder-14B    | Q5_K_M     | 10.5 GB | `+` | 32K (128K YaRN) |
| `coder-max`     | Qwen2.5-Coder-14B    | Q8_0       | 15.7 GB | `x` | 32K (128K YaRN) |
| `reasoning`     | Qwen3.6-35B-A3B MoE  | UD-Q2_K_XL | 12.3 GB | `~` | 256K (1M YaRN) |
| `reasoning-max` | Qwen3.6-35B-A3B MoE  | UD-Q4_K_M  | 22.1 GB | `x` | 256K (1M YaRN) |
| `reasoning-xl`  | Qwen3-Next-80B-A3B   | UD-Q3_K_XL | 35.6 GB | `x` | 256K |
| `gemma`         | gemma-4-12b-it       | UD-Q4_K_XL | 7.4 GB  | `+` | 256K |
| `gemma-max`     | gemma-4-12b-it       | UD-Q8_K_XL | ~13 GB  | `~` | 256K |
| `vision`        | gemma-4-E4B-it       | UD-Q4_K_XL | ~5.1 GB | `+` | 128K |
| `mtp`           | gemma-4-12b-it + MTP | UD-Q4_K_XL | ~7.9 GB | `+` | 256K |
| `mtp-max`       | gemma-4-12b-it + MTP | UD-Q8_K_XL | ~13.5 GB| `~` | 256K |

`nano` (Qwen3.5-4B) is the smallest all-round **tool-caller** (with thinking); `vision`
(gemma-4-E4B) is a tiny multimodal model that also takes **image/audio** input — handy
as a lightweight classifier. Every instruct model here supports tool calling via `--jinja`.

`reasoning-xl` (Qwen3-Next-80B-A3B) is the largest model that fits a 48 GB box: an 80B MoE
with only ~3B active params, so it keeps the same speed class as `reasoning-max` but with
far more knowledge. Its hybrid architecture is still young in `llama.cpp`, though — on
Apple Silicon it currently runs much faster under **MLX** (see [`mlx-xl`](#mlx-backend)).

Defaults use a conservative 8–16K context so they're safe on 16 GB. Run any model at
its full trained window with `YYAMA_CTX=max`; on the mini pair it with `YYAMA_KV=q8_0`
so the larger KV cache still fits.

> **MTP note:** the `mtp` aliases are experimental. On Apple Silicon the multi-token-
> prediction speedup is marginal and can occasionally garble markup in agent UIs — use
> `gemma` for everyday work and reach for `mtp` only to benchmark.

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
background and is stopped automatically when you quit (incl. Ctrl-C). First run is slow
while `uvx` fetches it; logs go to `$TMPDIR/yyama-webui.log`. Only one backend runs at a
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
| Qwen3 thinking | `nano`, `nano-max`, `fast`, `reasoning`, `reasoning-max`, `mlx-reasoning` | `temperature 0.6, top_p 0.95` |
| Qwen instruct | `coder`, `coder-max`, `reasoning-xl`, `mlx-fast`, `mlx-coder`, `mlx-xl` | `temperature 0.7, top_p 0.8` |
| Gemma | `gemma`, `gemma-max`, `vision`, `mtp`, `mtp-max` | `temperature 1.0, top_p 0.95` |

Only `temperature`/`top_p` are baked in — they're honored by both backends and the Open
WebUI param layer. For `top_k`/`min_p`/`repetition_penalty` (Qwen suggests `top_k 20`,
`min_p 0`; never greedy) use the per-model **Advanced Params** in the UI — `mlx_lm.server`
may ignore them, while `llama-server` honors them. Override the whole preset with
`YYAMA_PARAMS` (raw JSON), e.g. `YYAMA_PARAMS='{"temperature":0.3}' yyama coder`, or
`YYAMA_PARAMS='{}'` to send no defaults.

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
> 1. **Token cap (most common).** `mlx_lm.server`'s built-in default is only **512** `max_tokens`, so when a client omits the limit the answer is cut off at 512 (a thinking model can even spend the whole budget thinking and emit nothing — "Thought for Ns" then silence). `yyama` now passes `--max-tokens` server-side (default **16384**) for MLX models, so this is fixed regardless of what the UI sends. It's an output ceiling, not a preallocation — the KV cache grows lazily, so a high value costs nothing until an answer is actually that long. The default is safe on 16 GB (with `mlx-fast`) and 48 GB alike; lower it (`MLX_MAX_TOKENS=8192 yyama mlx-xl`) only on a tight 48 GB box where the 80B weights leave little headroom. Don't rely on Open WebUI's **Max Tokens** field: it isn't always sent, which is why the server default matters.
> 2. **Greedy decoding (thinking models).** The server defaults to **temperature 0**, and Qwen warns greedy decoding makes thinking models repeat/loop forever. Set in Open WebUI's **Advanced Params** (Admin → Models, or per-chat **Controls**) Qwen's thinking-mode sampling: **Temperature 0.6, Top P 0.95, Top K 20**.
>
> If a model thinks *too* much for the task, disable thinking per-request with `chat_template_kwargs:{"enable_thinking":false}` (`mlx_lm.server` honors it) — this is why `fast` uses a dedicated non-thinking model.

| alias | model | quant | size | note |
|---|---|---|---|---|
| `mlx-fast`      | Qwen3-4B-Instruct-2507   | 4-bit | ~2.4 GB  | snappy **non-thinking** — answers directly (ideal for the chat UI) |
| `mlx-coder`     | Qwen3-Coder-30B-A3B MoE  | 4-bit | ~17.2 GB | non-thinking coder, 3B active — fast; agentic coding & tool use |
| `mlx-reasoning` | Qwen3.6-35B-A3B MoE      | 4-bit | ~20.4 GB | frontier reasoner — MLX twin of `reasoning-max` |
| `mlx-xl`        | Qwen3-Next-80B-A3B MoE   | 4-bit | ~44.8 GB | smartest; **tight** on 48 GB (see note) |

```sh
yyama mlx-reasoning             # 35B reasoner: Open WebUI + OpenAI API on :8081
yyama mlx-xl cli                # 80B MoE, terminal chat
```

> **48 GB note:** `mlx-xl` at 4-bit is 44.8 GB and must fit in GPU-wired memory, leaving little
> headroom. If it OOMs, raise the limit: `sudo sysctl iogpu.wired_limit_mb=44000` (resets on
> reboot). The GGUF `reasoning-xl` (35.6 GB) is the roomier — if slower — alternative.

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

**Images / vision** work out of the box on the multimodal models (`gemma`, `mtp`) — the
projector is loaded by default. Send an image the standard OpenAI way (useful for things
like classification):

```python
client.chat.completions.create(model="local", messages=[{"role": "user", "content": [
    {"type": "text", "text": "What's in this image?"},
    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,<...>"}},
]}])
```

Set `YYAMA_NOMM=1` only when you want **text-only** use and would rather reclaim the
projector's RAM (e.g. a coding agent on the 16 GB mini). Leave it unset to keep vision on.

## Settings

Set in `~/.config/yyama.conf` (created by `yyama config`) or as environment variables.
Precedence: **env var > config file > built-in default**. `yyama config` prints the
active values.

Shared:

| variable | default | meaning |
|---|---|---|
| `YYAMA_CACHE` | `~/.cache/yyama` | shared model cache for both backends (GGUF **and** MLX); both use the HuggingFace `models--org--name/` layout, so one dir holds everything |
| `YYAMA_HOST`  | `0.0.0.0`           | server bind address (`127.0.0.1` = localhost only) |
| `THREADS`     | `8`                 | CPU threads |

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
| `YYAMA_KV`    | `f16`               | KV-cache type; `q8_0` ~halves KV RAM, ~doubling usable context |
| `YYAMA_NOMM`  | off (projector on)  | skip the multimodal projector on `gemma`/`mtp` for text-only use (frees RAM) |
| `YYAMA_DRAFT` | none                | draft-model HF repo for speculative decoding (e.g. a 0.5B for the dense coder) |

MLX (`mlx-*` aliases):

| variable | default | meaning |
|---|---|---|
| `MLX_LM`         | `mlx-lm`            | mlx-lm version spec, e.g. `mlx-lm==0.27.1` |
| `MLX_MAX_TOKENS` | `16384`             | server-side output cap (mlx_lm.server's own default of 512 truncates) |

`YYAMA_CACHE` is shared: `yyama` exports it as `LLAMA_CACHE` for the llama.cpp side and
as `HF_HUB_CACHE` for the MLX side. Because every model — GGUF or MLX — is stored as a
`models--org--name/` directory, you can move existing downloads into one place by hand:

```sh
mkdir -p ~/.cache/yyama
mv ~/.cache/llama.cpp/models--*        ~/.cache/yyama/   # GGUFs
mv ~/.cache/huggingface/hub/models--*  ~/.cache/yyama/   # MLX repos
```

## Tuning notes (M4)

- **`--flash-attn`** keeps KV-cache growth in check as conversations get longer.
- **`--mlock`** pins weights in RAM so macOS doesn't page the model out under memory
  pressure — essential on the 16 GB box.
- On 16 GB, if a large context bumps the default Metal GPU cap, raise the wired limit:
  `sudo sysctl iogpu.wired_limit_mb=13000`.

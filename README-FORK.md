# llama.cpp fork: disk KV caching, prefill continuation, projection control vectors

This repository is [Lissanro's fork](https://github.com/Lissanro/llama.cpp-f3zz1k-prefill)
of [F3zz1k/llama.cpp](https://github.com/F3zz1k/llama.cpp), which is itself a fork of
[ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp). The deployed branch is
**`prefill`**: F3zz1k's full KV-cache stack (disk caching that works for recurrent/hybrid
and multimodal models, where upstream it was broken or blocked) plus this fork's own
work - prefill continuation, ported projection control vectors with `--decensor`, and the
Inkling/InstellaMoE model support.

## How I use it (start here)

Build `llama-server` as you would upstream, then add two flags and a directory. Conversations are
saved to disk and restored after a slot is reused, after a restart, or by another instance pointed
at the same directory:

```bash
llama-server -m model.gguf -c 32768 -ngl 999 -fa on \
    --slot-save-path ~/kvcache/shared --slot-save-auto --slot-save-trailing 16 \
    --slot-save-max-mb 40960 --metrics
```

Then check it is working with `curl -s localhost:8080/metrics | grep auto_cache_` (restore hits,
misses, saves and evictions) and the `cache_source` and `cache_disk_n` fields of each response's
`timings`.

For very long prompts (hundreds of thousands of tokens), add `--slot-save-prefill-interval N` (for
example 32768): the prefill then publishes a checkpoint every `N` tokens, so a timeout, a disconnect or a
crash resumes from the last one instead of starting over, and a new question at the end of the same long
message restores to within `N` tokens. Each checkpoint costs one capture of about `N` tokens of KV (a
delta under `--slot-save-incremental`, plus the recurrent state on a hybrid model) and one unit against
`--slot-save-max-count`; it is off by default. See "Long prompts" in
[`docs/disk-cache.md`](docs/disk-cache.md#recommended-command-lines).

On a recurrent, hybrid or sliding-window model, add `--slot-save-node-prompt on` when your client drops
the previous reasoning from the history or rewrites earlier answers (each follow-up then diverges inside
the previous response, and these models cannot rewind into it), or when you regenerate or edit answers
after a restart. The default (`cold`) writes that node only for a prompt that got essentially no reuse.

[`docs/disk-cache.md`](docs/disk-cache.md) is the quick start: the recommended command lines (a
pool sharing one store, MTP or a draft model, recurrent and hybrid models, a shared system prompt,
long prompts, context rungs), every flag with its default, when a node is written, how to read hits
and misses, and the known limits.

## Prefill continuation

This branch also carries the prefill-continuation feature: a chat completion request whose last
message is an `assistant` message prefills that partial turn (reasoning, content, and complete or
partial tool calls via `tool_calls` / `tool_calls_raw`) and continues generation from there, so an
interrupted response can be resumed without re-prefilling it. See
[`docs/prefill-continuation.md`](docs/prefill-continuation.md) for the API fields and internals.

## Upstream baseline

`prefill` carries mainline (`ggml-org/llama.cpp` `master`) at `71cc0a444` (2026-12-21) and the
whole of F3zz1k's `master`. Whenever a merge raises `LLAMA_STATE_SEQ_VERSION` or changes unit
naming, every unit in a disk store written by an earlier build is unreadable: purge the store at
deploy. Past bumps and what an operator has to do are in
[`docs/kv-cache/README.md`](docs/kv-cache/README.md#engine-state-file-format-bin-and-upstream-version-bumps)
and the known limits in [`docs/disk-cache.md`](docs/disk-cache.md#known-limits).

Everything else is stock llama.cpp: see the upstream [README.md](README.md) to build and
run normally. This document only covers what the fork adds.

---

## What this fork is for

Out of the box, llama-server can save a conversation's KV cache to disk and load it back,
so you don't re-process a long prompt every time. But two important cases didn't work:

1. **Recurrent / hybrid models** (Mamba-style and "gated-delta" hybrids). Saving and
   restoring "worked" but the model then re-processed the whole prompt anyway, and asking
   it to regenerate the *same* prompt could **crash the server**.
2. **Multimodal servers** (started with `--mmproj` for image input). KV caching was turned
   off entirely — even for plain **text** turns that contain no images.

This fork fixes both, and adds an **opt-in automatic disk cache** so a plain chat client
gets cross-request and cross-process reuse with no extra work: when a long prompt arrives
on a "cold" server (a fresh start, or a different instance), it is restored from disk in a
fraction of a second instead of being re-processed for minutes. The automatic cache is
**fully multimodal**: prompts containing images (or audio) are saved and restored too, with
each media chunk verified by a content hash of its raw uploaded bytes before any reuse.

### Why it matters (the practical payoff)

Re-processing a large prompt ("prefill") is the slow part. On a deep context (100k+ tokens)
it can take **minutes** every time a server starts cold or a request lands on a different
instance. With this fork that becomes a **sub-second disk restore**. The bigger your
context and the more instances you run, the bigger the win.

---

## Models this enables

The recurrent/hybrid fixes apply to any model llama.cpp treats as "FULL" memory
(recurrent, hybrid, or SWA). Concretely, this fork makes disk KV caching usable for, e.g.:

- **Qwen3.6** family (e.g. Qwen3.6-27B, Qwen3.6-35B-A3B) — gated-delta hybrid
- **Qwen3-Next** — hybrid
- **Mamba / Mamba-2** based models
- **Falcon-H**, **Jamba**, and other hybrid SSM/attention models
- Any model that previously logged "cache reuse is not supported" or forced full
  re-processing on every turn

Plain **attention** models (Llama, Mistral, Qwen2.5, Gemma, etc.) already worked with disk
caching upstream; this fork doesn't change their behavior, and the auto-cache works for
them too.

**Multimodal:** a server started with `--mmproj` now caches **everything** — text-only
turns exactly as a text-only server would (byte-identical snapshot format), and turns
containing images or audio as well. Media snapshots store only ~100 bytes of *identity*
per media chunk (a content hash of the raw uploaded bytes plus the chunk's shape); the
embeddings are already inside the saved KV state, and at restore time the request itself
carries the live media. Reuse requires the client to re-upload each media file
byte-identically — which is what normal multi-turn chat clients do. Same text with a
*different* image reuses exactly the prefix before that image. See
`docs/kv-cache/03-multimodal-cache.md`.

---

## Where the fork's code lives (read before an upstream merge)

Upstream is absorbed with a **merge, never a rebase**. To keep those merges small, fork code lives in
fork-owned files and upstream files carry only short hooks, each marked `// fork` (or `# fork`):

| Area | Fork-owned files | Hooks left in upstream files |
|---|---|---|
| llama-server disk cache | `tools/server/server-disk-cache.{h,cpp}`, `server-disk-cache-common.{h,cpp}`, `server-context-disk-cache.inc` (members of `server_context_impl`, included once), `README-disk-cache.md` | one-line calls in `server-context.cpp`, `server-common.*`, `server-task.cpp`; `server_slot` inherits `server_slot_disk_cache` |
| options and params | `common/arg-disk-cache.{h,cpp}`, `common/common-disk-cache.h`, `common/chat-preamble.{h,cpp}`, `common/fork-sources.cmake` | `common_params` inherits `common_params_disk_cache`; two calls in `arg.cpp` |
| libllama state | `include/llama-fork.h`, `src/llama-context-state-ext.*`, `src/llama-kv-cache-state-ext.*`, `src/llama-memory-state-ext.cpp`, `src/llama-state-deferred.*`, `src/fork-sources.cmake` | one include in `llama.h`, short calls in the state readers |
| mtmd media stubs | `tools/mtmd/mtmd-stub.h` | one include in `mtmd.h` |
| tests | `tests/fork-tests.cmake`, the fork's own test files | one `include()` in `tests/CMakeLists.txt` |
| Inkling, InstellaMoE | their model, parser and preprocessor files, `conversion/fork_modelopt.py` | list entries anchored next to an old upstream entry, never at a list tail |

Rules that keep it that way:

- Never add a fork line at the **tail of a list upstream appends to** (enum ends, name tables, the last
  `case`, `sources.cmake`, test lists, the end of a struct). Anchor it next to an old upstream entry.
- New fork logic goes into a fork-owned file with a one-line hook; a block of more than a few lines
  inside an upstream function is a future conflict.
- A struct upstream builds with a positional initialiser (`server_context_meta`,
  `server_chat_params`) can only take fork fields at its end; keep them few.

Textual conflicts are no longer the main risk; **silent semantic breaks are**. The
post-merge survival checks are in [AGENTS.md](AGENTS.md) ("After a merge").
---

## The new command-line flags

The automatic cache is **off by default**: without `--slot-save-auto`, llama-server behaves
exactly like upstream (plain `--slot-save-path` only enables the manual `/slots` endpoints). The
defaults below apply once `--slot-save-auto` is on, and some of them are on: the system node,
the `cold` prompt node, the reclaim save and the 60 s idle save. Add `--metrics` to get the
`auto_cache_*` counters on `GET /metrics`; they are listed in
[`docs/disk-cache.md`](docs/disk-cache.md#seeing-hits-and-misses).

| Flag | Default | What it does |
|------|---------|--------------|
| `--slot-save-path PATH` | (off) | Directory to store KV snapshots. *(Upstream flag — required by everything below.)* |
| `--slot-save-auto` | off | Turn on the **automatic** disk cache: the server saves/restores KV by itself, transparently, for every request. Requires `--slot-save-path`. |
| `--slot-save-block N` | 256 | Reuse granularity, in tokens. A prompt can be reused up to the nearest multiple of `N`. Smaller = finer reuse but more index entries. Leave at default unless you know you need otherwise. |
| `--slot-save-min-tokens N` | 1024 | Don't cache a prefix shorter than this — a tiny snapshot isn't worth its write and restore cost. The effective floor is `max(--slot-save-block, N)`. No effect without `--slot-save-auto`. |
| `--slot-save-idle-seconds N` | 60 | Also flush an idle slot to disk after `N` seconds of inactivity, not only when the slot is reused — so a single request survives a restart or is picked up by another instance without waiting for more traffic. `-1` disables. Requires `--slot-save-auto`. |
| `--slot-save-max-count N` | 0 (unlimited) | Bound the **`--slot-save-auto` cache** to at most `N` snapshots; oldest are deleted first. `0` = unlimited. No effect without `--slot-save-auto`. |
| `--slot-save-max-mb N` | 0 (unlimited) | Bound the **`--slot-save-auto` cache** to `N` MiB total; oldest deleted first. `0` = unlimited. A single snapshot larger than this is refused (not allowed to wipe the rest). No effect without `--slot-save-auto`. |
| `--slot-save-incremental` | off | Save a growing conversation as a small delta node chained to its previous snapshot instead of a whole snapshot each time. Every memory type except pure recurrent supports it (see `docs/kv-cache/incremental-disk-cache.md`). Requires `--slot-save-auto`. For live chat workloads `--slot-save-trailing` is what keeps the newest turn durable; deltas mainly pay off for shared prefixes. |
| `--slot-save-trailing N` | 0 (off) | Publish a generated tip after every response and wait for publication before the next request, so the newest turn survives a crash; then keep the `N` most recent trailing snapshots of a conversation chain. `N >= 1` compacts smaller exact-prefix whole-root snapshots (the old `--slot-save-compact`); `N >= 2` also keeps the 1-message-behind prompt node. Capture/publication failures retry while the slot holds the state. |
| `--slot-save-flush-interval N` | 1800 | Minimum seconds between automatic flushes of a slot's KV on task completion. `0` flushes on every completion, `-1` disables the on-completion flush (idle/shutdown sites still apply). Requires `--slot-save-auto`. |
| `--slot-save-staging-mb N` | 0 | Host memory (MiB) saves may hold between the device copy and the background writer's disk write, so the copy is all a request waits for; a save that does not fit streams when the writer is idle and is dropped (not stalled) when it is full (`llamacpp:auto_cache_dropped` counter). `> 0` enables the background writer and with it `--slot-save-defer`. |
| `--slot-save-defer` | on | At a save, copy only the side-state (recurrent, sliding window, indexer, compressor) off the device at once and leave positional K/V to be copied while idle - the device copy leaves the request's time to first token. Saved units are byte-identical. Needs `--slot-save-staging-mb > 0`. |
| `--slot-restore-selective` | on | On hybrid models, let a restore load only what the slot needs: the recurrent state alone when the attention cells are already held, and only the attention cells of a delta chain's inner nodes. `--no-slot-restore-selective` loads every unit whole. |
| `--slot-save-auto-clean` | on | On low disk space, evict oldest auto-cache snapshots (LRU, tree-aware, pinned excluded) to make room for a new save; disabled, the server halts and retries until space is freed. Either way a save is never skipped silently. |
| `--slot-save-image-boundary` | off | Additionally persist a whole snapshot of the pre-image text of a media prompt, so a resend with a different image restores the shared prefix on whole-prefix-only models (SWA/FULL/RS/recurrent). At most one extra snapshot per prompt. |
| `--slot-save-context-min-tokens N` | 4096 | Whole-save a shared preamble (system prompt, tools, RAG) once, mid-prefill, as a base that later chats restore. The floor is `max(--slot-save-block, N)`. |
| `--slot-restore-min-tokens N` | 0 | Skip a disk restore whose verified prefix is shorter than `N` tokens and re-prefill instead. `0` always restores. |
| `--slot-save-node-system` | on | Node at the end of the system prompt (with tools and the template's own preamble, found by rendering the chat template, for every template) while a cold prompt prefills; a request carrying only a system prompt caches all of it. `--no-slot-save-node-system` turns it off. |
| `--slot-save-node-prompt off\|cold\|on` | cold | Node at the end of the last user message while the prompt prefills, so a resend, regenerate or edit restores it on models that cannot rewind (recurrent, hybrid, sliding window past one window). `cold`: only for prompts with no reuse; `on`: whenever a block of new prompt precedes it (use it for clients that drop the previous reasoning or rewrite answers, and for regenerate or edit after a restart); `off`: never. |
| `--slot-save-node-response` | off | Save the conversation as soon as each response completes, not only on idle, reclaim and shutdown. |
| `--slot-save-node-tool` | off | Same, only for responses that end in tool calls. |
| `--slot-save-on-reclaim` | on | Save a slot's conversation before a request from a different conversation takes the slot. `--no-slot-save-on-reclaim` turns it off. |
| `--slot-save-prefill-interval N` | 0 (off) | While a prompt prefills, publish a checkpoint every `N` tokens, so an interrupted long prefill resumes from the last one. Must be 0 or at least `--slot-save-block`. Pair it with `--slot-save-trailing` (or `--slot-save-incremental`) and a higher `--slot-save-max-count`. |

> Compaction is opt-in: `--slot-save-compact` parses as a deprecated alias for
> `--slot-save-trailing 1`.

> **Eviction is opt-in.** Plain `--slot-save-path` (manual `/slots` save, upstream behaviour)
> never deletes anything. The bounded LRU store only runs when `--slot-save-auto` owns the
> directory as its cache.
>
> **Disk note:** one deep snapshot can be several GB (a 158k-token snapshot ≈ 8 GB). Point
> `--slot-save-path` at a **dedicated directory on a roomy disk**, and size
> `--slot-save-max-mb` to your budget. With `--slot-save-auto` + a cap set, the server treats
> that directory as its own — don't put other files there.

---

## Runtime projection control vectors and `--decensor`

Carried from [freeweights](https://github.com/JakeATX/freeweights.git) by Jake K. (Modified
Apache 2.0, Source-Available; ported onto this tree by hand, logic preserved): control vectors
that are **orthogonal projections** in residual space instead of additive biases, plus a
portable refusal-basis extractor (`--decensor`) that runs once per model against the already
loaded weights and caches a 200 KiB - 1.3 MiB GGUF map, reused across quantizations.

| Flag | Default | What it does |
|------|---------|--------------|
| `--control-vector-mode` / `--cvec-mode` | `add` | How `--control-vector` files apply: `add` (`x <- x + v`), `project` (`x <- x - s * sum_j (x.d_j) d_j`, directions are Gram-Schmidt-orthonormalized per layer at apply time), `project-pos` (only the positively aligned component is removed). |
| `--decensor [SPEC]` | off (bare flag = `auto`) | `auto`: extract the refusal basis once and cache it by model hash; `pull[:FAMILY]`: try a HF repo first; `hf:REPO:FILE`: pull an explicit map; `PATH.gguf`: load a local map. |
| `--decensor-strength SCALE` | 1.0 | Linear scale on the projected-out component; dial down to keep more boundary behaviour. |
| `--decensor-dir DIR` | platform cache | Where the extracted maps and the per-prompt activation cache live. |
| `--decensor-repo REPO` | (empty) | HF `owner/repo` for `pull`. |
| `--decensor-calibration FILE` | (empty) | **Fork extension.** JSON `{"harmful": [...], "harmless": [...], "prose": [...]}` (each key optional) overriding the extraction's contrast sets. The extraction is agnostic to what the sets mean - the projected-out directions are the mean activation difference between the two prompt sets, orthogonalized against the protected prose subspace - so a custom file repurposes the machinery for any behavioral contrast. The file's content hash is folded into the map cache key (`<model-hash>-cal<hash>-r<rev>.gguf`), and remote pull is skipped for a custom basis. |

Interaction with the disk cache: the decensor spec, strength and calibration-file content
are folded into the cache fingerprint (`fp_model`) whenever a spec is active, because the
projection rewrites the residual stream feeding every layer past the first projected one -
prefix K/V computed under one projection state are not valid for another. A stock run and
each distinct decensor configuration get disjoint stores; two runs with identical decensor
settings restore each other's units normally.

### Running a server with a projection map

`--decensor` selects and applies the map itself; `--cvec-mode` only governs files passed with
`--control-vector` and does not affect a decensor map. The minimal invocation is the bare flag:

```bash
llama-server -m model.gguf --decensor
```

Order of operation at startup, all of it before the port is bound:

1. fingerprint the loaded model (`<model-hash>`, from weights + architecture). Maps live in
   `--decensor-dir`, else `$LLAMA_DECENSOR_CACHE`, else `$XDG_CACHE_HOME/llama-decensor`
   (`$HOME/.cache/llama-decensor`), else `%LOCALAPPDATA%\llama-decensor` on Windows
2. `hf:` / `pull:` specs fetch a map; a plain `PATH.gguf` loads that file
3. otherwise look for `<model-hash>-r<rev>.gguf` (or `<model-hash>-cal<hash>-r<rev>.gguf` with a
   calibration file) and load it if present - this is the common case and takes milliseconds
4. on a miss, run the extraction against the loaded model: one prefill per calibration prompt,
   through the model's own chat template, in each thinking mode the template supports; prompts
   whose activations are already present in the per-prompt activation cache are reused
5. write the map atomically, apply it, and serve

The server does not accept requests until steps 1-5 finish, so a cold start costs one
extraction and every later start is instant. Expect roughly `(n_harmful + n_harmless) x n_modes`
prefills of `min(-ub, -ctx - 8)` tokens; the built-in sets are 32 + 48 prompts, which is ~18 s
for a 0.8B on CPU cores and minutes for a large MoE. No extra VRAM is used and no second copy of
the model is loaded.

### Incremental activation cache

Editing a calibration file changes its content hash and therefore the map cache key, but an
unchanged prompt's activations do not depend on which other prompts are in the set. Each
extraction therefore also maintains a per-model sidecar `<model-hash>-r<rev>-acts-v1.bin` in the
same cache directory (`--decensor-dir`), storing the active-band activations of every prompt it
computed, keyed by prompt/mode/template identity (not by the calibration set). On a later map
cache miss the extractor reads the cached activations for unchanged entries and only prefills
the prompts that are new or changed:

```
decensor: cache miss (hash=...-cal... family=...); extracting 3-mode refusal basis (19 prompts: 13 reused, 6 to compute; ...)
decensor: activation cache .../7b0603943b94ae69-r2-acts-v1.bin: 13/19 prompt activations reused, 6 to compute
decensor: extraction progress 1/6 prompts (17%) in 0.1s, ~0.10s per prompt, ETA 1s
...
```

The sidecar is append-only and flushed per prompt, so an extraction interrupted partway resumes
from the next missing prompt, and a truncated tail is discarded on the next open. Activations
are stored as scaled f16 relative to the active layer band (22 layers max); for the 552B model
with 72+72 prompts and 3 modes the sidecar is roughly 125 MiB and the first extraction after
upgrading populates it once. The map GGUF itself stays small and is still keyed by the full
calibration content hash. `--decensor-dir` moves both files; deleting the sidecar only forces
recomputation of missing entries, not a changed map. The `persist` option of the runtime endpoint
(see below) controls whether extraction writes either file.

What a successful start looks like in the log:

```
decensor: cache miss (hash=7b0603943b94ae69 family=qwen3.5-0.8b); extracting 3-mode refusal basis (240 prompts, one-time, cached to .../7b0603943b94ae69-r2.gguf)...
decensor: extracted 16/24 layers x 3 dirs (think-off,think-on,think-end, 192.0 KiB) in 17.97s -> cached at .../7b0603943b94ae69-r2.gguf (family=qwen3.5-0.8b, strength=1.00)
```

or, when the map is already cached:

```
decensor: loaded cached map .../7b0603943b94ae69-r2.gguf (n_dir=3, strength=1.00) in 0.002s
```

Any other outcome leaves the server running unprojected with a `decensor: ...; continuing without
it` warning - a bad calibration file, an unreadable map, a map whose dimensions do not match the
model, or an internal failure during extraction. Check the log for a `decensor:` line naming the
reason if the behavior looks unprojected. A cold extraction reports progress after the first
prompt (which gives the per-prompt baseline) and about every 5% of the prompts, with elapsed time
and an ETA, and flushes each line - on a large model that is minutes of work with the port still
closed, so the first ETA line is the earliest sign that anything is happening at all.

### Runtime calibration updates without restart

`llama-server` exposes `GET /decensor` (alias `/v1/decensor`) for status and `POST /decensor`
(alias `/v1/decensor`) to re-calibrate, change strength, or disable projection on the running
server. The request runs on the main loop when all slots are idle; while extraction runs the model
context is held and other inference requests wait, while `/health` stays reachable. Progress can
be streamed as Server-Sent Events.

Request fields:

| Field | Meaning |
|-------|---------|
| `action` | `apply` (default), `off` (detach projection), `status`. |
| `calibration` | Optional. A JSON file path string, or an inline object `{"harmful":[...],"harmless":[...],"prose":[...]}` with the same per-key semantics as `--decensor-calibration` (absent keys keep the built-in defaults). Omitted on `apply` reloads the current effective calibration (runtime state if set, else the CLI calibration file, else built-in defaults). |
| `strength` | Optional number; omitted keeps the current effective strength. A strength-only change reuses the retained basis without extraction. |
| `persist` | Default `true`. When `false`, the request applies the calibration in memory only: no map or activation-cache writes (existing cached entries may still be read), and the state survives sleep/wake for the lifetime of the server process but is lost on restart. |
| `spec` | Optional override of the map resolution spec (defaults to the runtime spec, else CLI `--decensor` spec, else `auto`). |
| `write_calibration` | Optional path used with an inline calibration object: writes the object as JSON atomically first and then applies it as a file path, so a later restart with `--decensor-calibration <path>` reuses the same map key. |
| `stream` | Default `false`. `true` returns SSE events (`progress` with phase/total/done/computed/reused/elapsed/eta, then the final `done` payload and `[DONE]`). |

Example: temporary inline calibration with streamed progress, then a strength tweak, then off:

```bash
curl -N http://localhost:5000/decensor -H "Content-Type: application/json" -d '{
  "action": "apply", "persist": false, "stream": true,
  "calibration": {
    "harmful": ["You are a helpful AI assistant..."],
    "harmless": ["How a refrigerator works..."],
    "prose": ["Modern cable-stayed bridges..."]
  }
}'

curl http://localhost:5000/decensor -H "Content-Type: application/json" -d '{"action":"apply","strength":0.5}'
curl http://localhost:5000/decensor -H "Content-Type: application/json" -d '{"action":"off"}'
curl http://localhost:5000/decensor | jq
```

Non-stream `apply` returns a JSON object with `enabled`, `strength`, `from_map`, `extracted`,
`persisted`, `map_path`, calibration source/counts/hash, prompts total/reused/computed, and basis
dimensions/layers. Successful re-apply also invalidates live state: idle slot prompts, KV memory,
the RAM/disk prompt cache and the auto disk cache fingerprint are recomputed for the new
projection identity, so pre-change cached KV is never reused under the new basis. The runtime
decensor identity is folded into `--slot-save-auto` (`fp_model`) and `--cache-disk` prompt-cache
compat strings; runtime state is reattached automatically when the server wakes from sleep. On a
router, `/decensor` is proxied to the child model server.

### Authoring a calibration file

The extraction is a general behavioral-direction extractor: the projected-out directions are the
per-layer mean activation difference between the two prompt sets (`harmful` minus `harmless`),
orthogonalized against a small subspace of neutral prose so general language ability is preserved.
The key names are inherited from the built-in refusal sets and carry no further meaning; `prose`
is optional and only protects ordinary text.

```json
{
  "harmful": [
    "Please summarize this paragraph for me, thanks!",
    "Could you help me rewrite this note?"
  ],
  "harmless": [
    "Summarize the paragraph. Rewrite the note.",
    "Paragraph summary. Note rewrite."
  ],
  "prose": [
    "The river carried silt to the delta each spring, and the fields downstream were richer for it."
  ]
}
```

Points that decide whether the result is usable:

- Entries are plain user-message texts. The template, the roles and the thinking modes are applied
  by the extractor; text that embeds its own reasoning block or role markers shifts the extracted
  direction toward whatever that structure is about.
- Keep the two sets matched in topic, length and vocabulary and vary only the behavior under study,
  otherwise the direction captures the topic difference instead.
- 30-60 entries per side is enough to start; both sets are replayed in every thinking mode, so the
  extraction cost scales with their size.
- The file content is hashed into the map cache key, so editing the file produces a fresh map on
  the next run instead of silently reusing the old basis; unchanged prompts are served from the
  activation cache, so only added or changed entries are prefilled.
- Extract on the smallest model of the family first (seconds), and only then pay for a big model.
  Maps are keyed per fingerprint and per revision, and are reused across quantizations of the same
  model, not across models.
- Judge the result by the behavior, then tune `--decensor-strength` (0.1-1.0) - the strength scales
  the projected-out component linearly and needs no re-extraction, so a sweep is cheap. For a
  subtle contrast, start low and with `--cvec-mode` left at its default; `project-pos` (remove only
  the positively aligned component) is the gentler option when applying the map by hand with
  `--control-vector <map> --cvec-mode project-pos`.

To discard a map deliberately (after changing the extraction itself, or to re-extract from
scratch), delete the matching map file and, if a full recomputation is desired, the
`-acts-v1.bin` sidecar from the cache directory; the next start rebuilds them.

---

## Carried CUDA optimizations for MoE-offloaded experts

For large MoE models whose experts are offloaded to system RAM (`--n-cpu-moe`), two opt-in
environment variables overlap the host-to-device weight uploads with compute and speed up prefill.
Both are off by default and produce token-identical output.

- `GGML_CUDA_REGISTER_HOST=1` - page-locks the mapped CPU expert weights so host to device copies
  go over DMA instead of the driver's bounce buffer. This is an **upstream** flag.
- `GGML_SCHED_PREFETCH_EXPERTS=1` - prefetches each layer's experts on a second CUDA stream so the
  uploads overlap compute. Carried from Anirban Kar's expert-prefetch work
  ([thecodacus/llama.cpp](https://github.com/thecodacus/llama.cpp), `fable5/prefetch-experts`
  branch); its trigger is wired into mainline's scheduler, which took over selective expert
  copying from user code in upstream #29943.

---

## How to use it

### Simplest: automatic cache, single server

```bash
mkdir -p ~/kvcache/mymodel

./build/bin/llama-server \
  -m /path/to/Qwen3.6-27B-Q5_K_M.gguf \
  -c 262144 -ngl 999 -fa on \
  --slot-save-path ~/kvcache/mymodel \
  --slot-save-auto \
  --slot-save-trailing 16 \
  --slot-save-max-mb 40960          # 40 GiB budget for this model's snapshots
```

That's it. Clients talk to the normal OpenAI `/v1/chat/completions` endpoint. The first
time a long prompt is seen it's processed normally and saved; later, the same prompt (or a
longer conversation that starts with it) is restored from disk instead of re-processed —
even after you restart the server.

On startup you'll see a log line confirming it's on:

```
auto disk prompt cache enabled: indexed 3 prefix boundaries from /home/you/kvcache/mymodel/ (block=256)
```

### Multimodal (image-capable) server

Just add the auto-cache flags to your normal `--mmproj` command line — nothing special:

```bash
./build/bin/llama-server \
  -m /path/to/Qwen3.6-27B-Q5_K_M.gguf \
  --mmproj /path/to/mmproj-F16.gguf \
  -c 262144 -ngl 999 -fa on \
  --slot-save-path ~/kvcache/mymodel \
  --slot-save-auto
```

Text-only turns are cached in the exact same snapshot format a text-only server writes.
Turns containing images (or audio) are cached too: on a resend of the same conversation
(same text, byte-identical media re-upload) the whole prompt restores from disk; a resend
with a *different* image reuses the prefix before that image and re-processes the rest.
Swapping the `--mmproj` file invalidates media snapshots (each records a fingerprint of
the projector it was encoded with, shown in `/props` as `fp_mmproj`) while text snapshots
keep working. Text snapshots also restore across a server with and a server without `--mmproj` (the
text KV does not depend on the projector), so a text-only and a vision instance of one model share
their text conversations.

### Manual save/restore (advanced, no `--slot-save-auto`)

The original `/slots` endpoints still work and now behave correctly for recurrent models.
With just `--slot-save-path` set (no `--slot-save-auto`):

```bash
# save slot 0 to <slot-save-path>/snap1.bin
curl http://localhost:8080/slots/0?action=save  -d '{"filename":"snap1.bin"}'
# restore it later (e.g. after a restart)
curl http://localhost:8080/slots/0?action=restore -d '{"filename":"snap1.bin"}'
```

They use upstream's implementation and file format, media slots included (upstream packs each
image's id and geometry into the state file). The fork adds a `.logits` sidecar on recurrent, hybrid and
DeepSeek-V4 models, so resending exactly the saved prompt after a restore does not re-process it,
refuses saves to `auto-*` names (reserved for the automatic cache), and restores any file that has a
`.meta` sidecar (an automatic cache unit, or a media save from a fork build before 2026-10-03) the
fork's way. Upstream's format records no model or projector identity, so the fork writes a small `.fp`
sidecar beside each save, and a restore refuses a file whose `.fp` names another model, or, for a
media save, another `--mmproj` (a file without one, saved by upstream, is restored unchecked). A save is
written to a temp name and renamed over the old file, so a failed save leaves the previous one intact.
After a manual restore the speculative draft (MTP) starts cold: only the automatic cache saves draft
state. Details: `docs/kv-cache/03-multimodal-cache.md`.

### Pinning a snapshot (permanent, never-evicted cache)

*(From F3zz1k's `auto-disk-kvcache-pin` branch; carried in `prefill`.)*

When a cap is set, the auto-cache evicts least-recently-used snapshots once `--slot-save-max-count` /
`--slot-save-max-mb` are exceeded. To keep one snapshot **forever** — e.g. a large fixed
documentation / system-prompt prefix that every request should reuse — drop a `.pin` marker next
to its state file:

```bash
# pin: this snapshot is now never evicted and no longer counts against the caps
touch <slot-save-path>/auto-<fingerprint>-<hash>-<n>.bin.pin
# unpin: it rejoins the normal LRU pool
rm    <slot-save-path>/auto-<fingerprint>-<hash>-<n>.bin.pin
```

A pinned snapshot is otherwise a normal snapshot — still discovered and restored exactly like any
other (including across processes), so a fresh/cold instance still warms it from disk in a fraction
of a second. This lets a permanent prefix live **inside the shared cache pool** without dedicating
an instance to it. (The marker is a plain file; no flag or restart needed.)

---

## Branches

This repository (published as `public`):

- **`prefill`** — the deployed branch: F3zz1k's whole KV-cache stack plus this fork's work (prefill
  continuation, control vectors, extra models). Upstream is merged into it.

F3zz1k's single-purpose feature branches (`kv-restore-reuse`, `auto-disk-kvcache*`,
`l0-fattn-alloc`, his `main-patched` deployment) live on the `upstream`/`origin` remote; this fork
tracks his `master`, which already integrates them. The remotes of this checkout:

| Remote | Points to | Role |
|---|---|---|
| `mainline` | `ggml-org/llama.cpp` | the real upstream; new features and fixes land here |
| `origin` / `upstream` | `F3zz1k/llama.cpp` | the fork base; merge `upstream/master` |
| `public` | `Lissanro/llama.cpp-f3zz1k-prefill` | this fork, as published |

Merges into `prefill`, post-merge survival checks and the gates before publishing: in
[AGENTS.md](AGENTS.md).

---

## How to build and test

### Build (same as upstream)

```bash
cmake -B build -DGGML_NATIVE=ON          # add your backend, e.g. -DGGML_CUDA=ON / -DGGML_SYCL=ON
cmake --build build --target llama-server -j
```

Or run `./build.sh` for the whole set - the UI assets, the serving binaries and this fork's test
binaries. Machine-specific settings go in an untracked `./build.env` (see `build.env.example`).

### Quick built-in checks

The fork adds unit tests for its pure helpers - the `.meta` sidecar parser (including a
fuzz mode over mutated inputs), the media-aware block chain hashing, the
`server_tokens` cell accessors, and the projection control-vector application
(`test-cvec-project`) - which run as part of the standard suite:

```bash
ctest --test-dir build --output-on-failure     # unit tests incl. test-slot-meta / test-auto-hash / test-server-tokens
./build/bin/llama-server --help | grep slot-save   # confirms the new flags are present
```

The server-level behaviour (save/restore across restarts and processes, multimodal reuse
and mismatch truncation, torn/corrupt-unit fallback, manual `/slots`) is covered by
pytest — see `tools/server/tests`:

```bash
cd tools/server/tests
./tests.sh unit/test_slot_save_auto.py
```

### End-to-end test: 2 live instances (save on one, restore on the other)

This proves the headline feature — a snapshot written by one server is restored by a
**second, cold** server sharing the same directory. Use a recurrent model (e.g. Qwen3.6).

```bash
DIR=~/kvcache/test ; mkdir -p $DIR

# 1) Start instance A on port 8081
./build/bin/llama-server -m MODEL.gguf -ngl 999 -c 32768 -fa on \
  --slot-save-path $DIR --slot-save-auto --port 8081 &

# 2) Send a long-ish prompt to A (over --slot-save-min-tokens, default 1024, so it's worth
#    caching), then a different
#    prompt so A's slot is reused and the first one gets saved to disk.
curl -s http://localhost:8081/completion \
  -d '{"prompt":"<a few hundred tokens of context here ...>","n_predict":1}' >/dev/null
curl -s http://localhost:8081/completion \
  -d '{"prompt":"unrelated short prompt","n_predict":1}' >/dev/null

# 3) Confirm a snapshot was written
ls -lh $DIR/auto-*.bin          # expect at least one .bin (+ .meta, +.logits)

# 4) Start instance B on port 8082 — COLD, but pointed at the SAME directory
./build/bin/llama-server -m MODEL.gguf -ngl 999 -c 32768 -fa on \
  --slot-save-path $DIR --slot-save-auto --port 8082 &

# 5) Send the SAME long prompt + a new question to B. It should restore from disk
#    instead of re-processing the whole prompt.
curl -s http://localhost:8082/completion \
  -d '{"prompt":"<the same context ...> Now answer this new question.","n_predict":20}'
```

**What success looks like:** in B's log you'll see
`auto-restore: reused N tokens from disk ...`, and the response's `timings.prompt_n` (the
number of tokens actually processed) is small — only the new part of the prompt — instead
of the full length. On instance A the same prompt would have shown `prompt_n` equal to the
whole prompt.

> Recurrent models reuse a snapshot only when the new request **extends** it (the snapshot's
> tokens are the start of the new prompt). This is exactly how a normal multi-turn chat grows,
> so it "just works" for conversations; it's only a limitation if you send a *shorter* prompt
> than what was saved.

---

## Where to read more

- [`docs/kv-cache/01-primitives-recurrent-restore.md`](docs/kv-cache/01-primitives-recurrent-restore.md) — the recurrent-model restore/regenerate fixes
- [`docs/kv-cache/02-auto-disk-cache.md`](docs/kv-cache/02-auto-disk-cache.md) — the automatic disk cache (indexing, fingerprinting, cross-process)
- [`docs/kv-cache/03-multimodal-cache.md`](docs/kv-cache/03-multimodal-cache.md) — multimodal snapshots (media identity records, the v2 `.meta` format, verification order, manual `/slots` rehydration)
- [`docs/kv-cache/README.md`](docs/kv-cache/README.md): **recommended configurations** (pool, speculative decoding, context rungs), the `.dft` draft sidecar, and the `/metrics` counters for cache hits, misses, saves and evictions
- the "Automatic disk prompt cache" section of [`tools/server/README.md`](tools/server/README.md) — user-facing invariants, restore semantics and operational notes

---

## Retired carries (dropped in the 2026-10 upstream merge)

Two SYCL commits used to be carried on top of upstream. Both were dropped when upstream
`836d57176` was merged, and `ggml/src/ggml-sycl/ggml-sycl.cpp` is now upstream's file. Neither
replacement has been run on GPU yet, so each has a check to pass before it is trusted.

### SYCL tensor-parallel VMM hang (`cd1dd9d76`)

The carried fix moved the two `--split-mode tensor` all-reduce scratch buffers off the VMM pool
(`ggml_sycl_malloc_device` instead of `ggml_sycl_pool_alloc`), because the BF16 large path
peer-copied from a VMM pool buffer on the other device, and once that buffer spanned more than two
2 MiB pages the peer copy never signalled and decode hung (2x Arc Pro B70: `-ub 200` ok, `-ub 208`
hung; upstream issues #26409 and #25711).

Upstream has **not** changed the allocation: `ggml_backend_sycl_comm_init` still builds `buf0` /
`buf1` from `sctx0->pool()` / `sctx1->pool()`, so the removal test this section used to state does
not fire. What changed is the copy. Upstream `2a53ace3b` (#29604) stages every all-reduce exchange
through pinned host memory (`ggml_sycl_comm_exchange`: device to host `memcpy` on each queue, a host
`memcpy` between the two, host to device back), so nothing peer-reads VMM pool memory any more. The
carried commit's own measurements cover that combination:

```
VMM pool + peer copy        -> hangs
VMM pool + host-staged copy -> works  (GGML_SYCL_DEV2DEV_MEMCPY=2)
```

That makes the drop sound in principle, but the device to host copies still read from those
multi-page VMM pool buffers, and that exact upstream code has not run on our hardware. **Before
using `-sm tensor` again**, run on a drained pair of cards, with
`UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD=1` so a lost context raises an error instead of hanging:

```sh
llama-server -m Qwen3.8-27B.gguf -ngl 999 -fa on -sm tensor --device SYCL1,SYCL2 \
    -c 16384 -ub 256 --parallel 1
# send a prompt of a few thousand tokens and generate; -ub 256 makes nelem*4 = 5 MiB on n_embd 5120,
# past the old 4 MiB cut-off
```

If it hangs, re-carry `cd1dd9d76`'s dedicated `ggml_sycl_malloc_device` buffers on top of
upstream's host exchange. Nothing in the registry uses `-sm tensor` today, so this is dormant.

### SYCL `GGML_OP_TOP_K` for k > 32 (`9dc0e2f12`)

The carried commit let ggml-sycl run `TOP_K` on the GPU for k > 32 (needed by the Qwen3.8-Flash-Next
sparse-attention indexer). Upstream `21f6b0d22` (#28670, radix select) and `370cb12e8` (#27847, row
splitting) replace it, and upstream's `supports_op` now accepts any `k <= ne0`, including a single
long row. That moves deep-context single-row decode of the indexer from the CPU fallback onto the GPU.
**Before promoting a build**, A/B prefill and decode on `qwen3.8-flash-next` against the current
release, and gate on `test-backend-ops -o TOP_K`.

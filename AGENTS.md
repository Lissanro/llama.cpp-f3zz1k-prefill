# Working on this fork

This is a fork of [F3zz1k/llama.cpp](https://github.com/F3zz1k/llama.cpp), which is itself a
fork of [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp). On top of F3zz1k's KV-cache
work it adds:

- **Disk KV caching fixes** - recurrent/hybrid models and multimodal servers cache and restore
  correctly, plus an opt-in automatic cross-process disk cache. See [README-FORK.md](README-FORK.md)
  and [`docs/kv-cache/`](docs/kv-cache/).
- **Prefill continuation** - interrupt a running task and wake a core without losing what was
  already prefilled. See [`docs/prefill-continuation.md`](docs/prefill-continuation.md).

Everything else is stock llama.cpp. Build and run per the upstream [README.md](README.md) and
[docs/build.md](docs/build.md) unless a section below says otherwise. This document covers how to
keep the fork healthy and the conventions its code follows; it is a working note for the fork,
not an upstream contribution guide.

---

## Keeping up with upstream

The fork tracks two bases:

| Remote     | Points to                                            | Role |
|------------|------------------------------------------------------|------|
| `mainline` | `ggml-org/llama.cpp`                                 | the real upstream; new features and fixes land here |
| `upstream` | `F3zz1k/llama.cpp` (`origin` is the same, over SSH)  | F3zz1k's KV-cache fork; the base of this fork |
| `public`   | `Lissanro/llama.cpp-f3zz1k-prefill`                  | this fork, as published |

Set any missing remote once:

```bash
git remote add mainline https://github.com/ggml-org/llama.cpp.git
git remote add upstream https://github.com/F3zz1k/llama.cpp.git
```

### Merging mainline

```bash
git fetch mainline
git merge --no-ff mainline/master      # on the branch you work on
```

Small merges often land clean. The larger periodic ones conflict, almost always in the files the
fork patches: `tools/server/server-context.cpp`, `tools/server/server-task.{h,cpp}`,
`tools/server/server-common.cpp`, `common/chat.cpp`, `common/chat-peg-parser.{h,cpp}`,
`common/chat-auto-parser-generator.cpp`, `common/parsers/*`, `src/llama-{arch,context,model,graph}.cpp`,
`src/models/*.cpp`, `common/speculative.cpp`, `tests/CMakeLists.txt`.

A 3-way merge can silently mis-place a small hunk into the wrong decode loop (this has caused a
segfault). After any mainline merge, build and exercise the save -> restart -> restore path, then
run the test suite below. When a conflict is ambiguous, take the branch's side: the fork's intent
lives in the branch, mainline only supplies the new baseline. Never resolve conflicts with an
octopus (multi-branch) merge - merge one base at a time.

### Merging F3zz1k's fork

```bash
git fetch upstream
git merge --no-ff upstream/master      # or the specific feature branch it publishes
```

Same conflict guidance. Keep the ordering: F3zz1k base features first, then mainline, then the
fork's own feature work, so the merge graph stays linear and reviewable.

### After a merge

Survival checks, in order, before any build is trusted:

- State format first: `git diff <old>..<new> -- src/llama-kv-cache*.cpp src/llama-memory*.cpp
  include/llama.h` and `LLAMA_STATE_SEQ_VERSION`. The fork parses that format itself
  (`state_skip`, positional capture, deferred copy), so a moved field is a silent break; when the
  version bumps, purge the deployed disk store.
- API renames fork files call that git cannot see - upstream refactors relocate parsing and
  handlers between classes without touching fork code. Diff `llama-server --help` old vs new: no
  `--slot-save-*` flag may disappear.
- `./build.sh`, the helper ctests and `test-chat`, then the server pytest suites
  (`tools/server/tests/unit/test_slot_save*.py`, `unit/test_prefill_external.py`) on the CPU
  backend; a full `test-backend-ops` sweep on CPU is cheap insurance. The pytest suites are the
  net for lost restore sites and nodes - the kind of break the unit tests cannot observe.
- Push `public/prefill` only after all of the above passes; a merged-but-unverified tree stays
  local.

### Before any rebase or history rewrite

The working tree must be clean and a backup ref must exist first:

```bash
git branch backup/pre-<op>-$(date +%Y%m%d-%H%M%S) HEAD
```

Recover a botched rebase with `git rebase --abort` (it only unwinds the rebase state). Never
`git rebase --continue` or `git commit --amend` a rebase you did not start.

---

## Building

Build with the local `./build.sh`: it builds the UI assets the server validates (npm in
`ui/apps/chat`) and then the serving binaries and the fork's test binaries from an explicit
cmake target list:

```bash
./build.sh
```

Machine-specific settings (backend, compiler paths, `-j`, the target list) go in an untracked
`./build.env` beside it - see `build.env.example` - which it sources when present. To configure
by hand instead, follow [docs/build.md](docs/build.md) with the backend you need (e.g.
`-DGGML_CUDA=ON`). Do not run a bare `cmake --build` for the full build against a stale or
foreign cache - it yields broken partial builds. Targeted incremental rebuilds of specific
targets after a source change are fine:

```bash
cmake --build build --config Release -j --target test-chat test-slot-meta test-auto-hash test-server-tokens
```

---

## Testing

The fork ships unit tests for its pure helpers. Run them after any change that touches the cache,
hash, token, or chat-parsing code:

```bash
ctest --test-dir build -R "slot-meta|auto-hash|server-tokens"   # KV-cache + token helpers
./build/bin/test-chat                                            # chat template + PEG parser
./build/bin/test-chat --template "GigaChat3.5"                   # a single template
```

Server-level behaviour (save/restore across restarts and processes, multimodal reuse, manual
`/slots`) is covered by pytest in `tools/server/tests`:

```bash
cd tools/server/tests && ./tests.sh unit/test_slot_save_auto.py
```

The prefill path is exercised end-to-end against a live server; see
[`docs/prefill-continuation.md`](docs/prefill-continuation.md) for the scenario.

### Server pytest environment

The suites need these environment knobs (none are defaults of the harness):

| Variable | Why |
|----------|-----|
| `LLAMA_SERVER_TEST_PORT_BASE` | default `8080` is commonly occupied by unrelated services; each xdist worker takes `base + worker*10` ports, so give N workers at least `N*10` free ports (e.g. `19000`). |
| `PYTEST_WORKERS` | `tests.sh` defaults to `auto` (= every core); a small fixed count is enough and keeps the machine usable. |
| `LLAMA_CACHE` | model cache directory; the default is `./tmp` *relative to the tests dir*, so every tree re-downloads every test model. Point it at one shared absolute directory and keep it - re-downloading the presets is slow and flaky on constrained links. `download_models.py` in the tests dir pre-populates it from the repos the tests reference (`--verify-only` to just report, `--import DIR --as REPO[:TAG]` to install already downloaded files, positional repo prefixes to limit the run). |
| `LLAMA_TEST_BACKEND` | `cpu`, `gpu-cuda` or `gpu-sycl`. `test_slot_save_auto.py` freezes emitted `.bin` captures per backend and auto-detects from `libggml-*.so` files next to the server binary; a `BUILD_SHARED_LIBS=OFF` build has none, so the override is required there. |
| `CUDA_VISIBLE_DEVICES=""` | makes a CUDA-built binary run fully CPU-only; use it whenever the GPUs must stay untouched (it allocates no VRAM at all). |

Example run on CPU with the GPUs left alone:

```bash
cd tools/server/tests && CUDA_VISIBLE_DEVICES="" PYTEST_WORKERS=8 LLAMA_TEST_BACKEND=cpu \
  LLAMA_SERVER_TEST_PORT_BASE=19000 \
  LLAMA_CACHE=/path/to/shared/test-model-cache \
  ./tests.sh unit/test_slot_save*.py unit/test_prefill_external.py
```

---

## Code conventions

Follow upstream llama.cpp conventions. The rules that matter here:

- **ASCII only.** No em-dash, no unicode arrow, no `...` / `x` standing in for the ASCII
  equivalents. Keep comments and identifiers plain: `-`, `->`, `x`, `...`.
- **Code first, comment second.** Most code needs no comment. Where one is warranted it is one to
  two lines, states a non-obvious invariant (not what the code already says), and is written in
  plain, simple terms. Do not hard-wrap to a fixed column, and do not restate the code.
- **Reuse existing infrastructure.** Prefer extending what is present over adding a new
  subsystem; a simpler change that does most of the job beats a complete but invasive one.
- **Do not split a line mid-sentence**, and do not force lines to a fixed width.
- **Read the relevant files before editing.** The change must blend with the surrounding code.

The chat template / parser layer uses a dedicated Jinja engine in `common/jinja` (there is no
Minja dependency). PEG tool-call parsing lives in `common/chat-peg-parser.cpp` plus
`common/parsers/` (one file per template family); the auto-parser that generates a PEG grammar
from a template is `common/chat-auto-parser-generator.cpp`.

### Comment examples

Good - self-explanatory, no comment:

```cpp
n_ctx = read_metadata("context_length", 1024);
```

Good - explains a non-obvious invariant:

```cpp
// reset here, as we will release the slot below
n_tokens = 0;
```

Bad - restates the code:

```cpp
// Populate n_ctx from the "context_length" metadata key, default 1024 if absent
n_ctx = read_metadata("context_length", 1024);
```

---

## Commit discipline

- One concern per commit; commit as soon as it builds, before starting the next.
- Concise, factual, ASCII. A `component : what changed` subject line; a short body only when the
  why is not obvious.
- A correction to work that was just committed and has not been pushed folds in with
  `git commit --amend`; a new commit is for genuinely new work.
- This fork is public: write every commit and comment as if anyone could read it. No private
  context, no internal references, no personal notes in messages or code.

---

## Useful resources

- [docs/build.md](docs/build.md) - building
- [docs/disk-cache.md](docs/disk-cache.md) - the automatic disk cache: quick start, flags, limits
- [docs/development/HOWTO-add-model.md](docs/development/HOWTO-add-model.md) - adding a model
- [tools/server/README.md](tools/server/README.md) - server usage, including the automatic disk cache
- [tools/server/README-dev.md](tools/server/README-dev.md) - server internals
- [docs/autoparser.md](docs/autoparser.md) - the auto-parser (PEG grammar from a template)
- [common/jinja/README.md](common/jinja/README.md) - the Jinja engine
- [README-FORK.md](README-FORK.md) - the fork's features: what they do, the flags, how to use and test them
- [docs/prefill-continuation.md](docs/prefill-continuation.md) - the prefill feature
- [skills/slice-model/SKILL.md](skills/slice-model/SKILL.md) - slice a big HF model for testing (upstream skill; the other files under skills/ target upstream contributors)
Commit message:

```
// GOOD: concise

llama : fix KV being cleared during context shift

Assisted-by: MODEL-NAME


// BAD: verbose, wrong trailer

This commit introduces a comprehensive fix for the key-value cache management
system, addressing an issue where context shifting could lead to unintended
overwriting of cached values, thereby improving model inference stability.

Co-authored-by: MODEL-NAME
```

## CUDA

Keep these compiler and hardware pitfalls in mind when writing or reviewing CUDA code (`ggml/src/ggml-cuda/`):

- **`if constexpr` followed by `#pragma unroll` (`nvcc <= 12.6` bug):** On CUDA `<= 12.6` (fixed in CUDA 12.8; Windows CUDA 12 releases still use CUDA 12.4), `cudafe++` silently drops `#pragma unroll` when it immediately follows a discarded last branch of an `if constexpr` (e.g. `if constexpr (false) { ... }` without `else`, or `if constexpr (true) { ... } else { ... }`). This can leave loops un-unrolled and force local arrays into `.local` memory. Separate them with a no-op `(void) 0;` statement and a brief comment, another statement/block boundary, or move the `if constexpr` into a helper function.
- **PDL + `__restrict__` race conditions:** Do not use raw `__restrict__` in kernels using Programmatic Dependent Launch (`ggml_cuda_pdl_lc()` / `ggml_cuda_pdl_sync()`) or in `__device__` helpers inlined into them. With `__restrict__`, `nvcc` can emit read-only non-coherent loads (`ld.global.nc`) and hoist them above `ggml_cuda_pdl_sync()` (`griddepcontrol.wait`), reading memory before the producing kernel finishes writing it. Use `GGML_CUDA_RESTRICT` (defined in `ggml/src/ggml-cuda/common.cuh`) instead, which expands to empty when PDL is active on Hopper+ (`__CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER`) and `__restrict__` otherwise. In `__global__` kernels, apply `GGML_CUDA_RESTRICT` to local pointer aliases inside the kernel body rather than the kernel parameter list (since `__CUDA_ARCH__` is only defined during device compilation).

## Before pushing

Do all of these before any `git push` or `gh pr create`:

1. Run the [code-review](skills/code-review/SKILL.md) skill yourself on the full diff and fix what it finds. Check that the change follows [Code style](#code-style) in this file.
2. Clean up stray files: check `git status` and the diff against `master`. Remove anything not part of the change, e.g. markdown files holding notes, plans or context, debug scripts, logs, test outputs.
3. Reduce the scope: one logical change per PR. Split unrelated changes into separate PRs, and submit them one after another, not all at once. Smaller PRs are faster to review, so keep the scope as small as you can, especially for routine work like adding a model or fixing a small bug. These must be split (maintainers may combine them in some cases):
    - New model + `llama-server` changes: the server changes go in a follow-up PR.
    - New model + backend changes: new CPU ops are fine in the same PR, other backends (CUDA, Metal, Vulkan, etc.) go in follow-up PRs.
    - Jinja engine changes (`common/jinja`): almost always a dedicated PR.
    - New model: the first PR makes it run correctly in the basic case. Save/load, perf or memory improvements, and large refactors go in follow-up PRs.
4. New contributors (no merged PR in ggml-org/llama.cpp yet) may have only one open PR at a time. Check with `gh pr list --repo ggml-org/llama.cpp --author @me --state all`. If the user has no merged PR and already has one open, PAUSE and tell them to wait until it is merged or closed. Do not circumvent this limit by opening draft PRs.

## Writing PR descriptions and comments

Structure:

1. Start with 2 short sentences: what changed, and why.
2. Then 1-3 short paragraphs if needed (code blocks do not count).
3. Put anything longer (logs, benchmarks, test commands, alternatives considered) inside a collapsible `<details>` block.

Do not use headings, bold text, emojis or long bullet lists inside a comment. For PR descriptions, follow the sections of the [PR template](.github/pull_request_template.md) and apply the same structure inside each section.

If the change touches code shared by multiple models, testing the affected models is required, with real weights or at least with a slice (see [slice-model](skills/slice-model/SKILL.md)). State explicitly in the PR description which models were tested.

For perf changes, put reproducible steps and the full `llama-bench` / `llama-perplexity` (or equivalent) output in a `<details>` block, and name the hardware and backend. AI-written PRs often overstate the gain or hide that it was measured on one specific setup. Report the numbers as measured, with no headline-style claims.

When referring to existing code in this repository, use a GitHub permanent link (a commit SHA that already exists on ggml-org/llama.cpp, plus the line range). GitHub renders it as a code snippet, e.g.:

```
https://github.com/ggml-org/llama.cpp/blob/a07831a0081f00077b3cf676514c45e34167126c/app/download.cpp#L10-L19
```

Permanent links to other projects are not rendered as a snippet. Wrap them in a markdown link with a readable name instead, e.g. `[the PyTorch reference code](https://github.com/...)`.

### Example

````markdown
// GOOD

Addressed in the latest commit. The retry loop now stops on HTTP 4xx errors instead of retrying them.

It reuses the existing status check rather than adding a new helper:

https://github.com/ggml-org/llama.cpp/blob/a07831a0081f00077b3cf676514c45e34167126c/app/download.cpp#L10-L19

The backoff values follow [the huggingface_hub implementation](https://github.com/huggingface/huggingface_hub/blob/<commit>/src/huggingface_hub/utils/_http.py#L80-L95), so the behavior matches `hf download`.

<details>
<summary>Test commands and output</summary>

```sh
llama-cli -hf ggml-org/gemma-3-1b-it-GGUF --offline
...
```

</details>

_Written with MODEL-NAME_


// BAD (headings, bold, emoji, wall of bullets, link to other project pasted raw)

## Summary of Changes 🚀

This PR introduces a **comprehensive** improvement to the download retry mechanism:

- **Retry logic**: The retry loop has been enhanced to properly handle ...
- **Error handling**: Comprehensive handling of HTTP 4xx status codes ...
- **Consistency**: Aligned with https://github.com/huggingface/huggingface_hub/blob/<commit>/src/huggingface_hub/utils/_http.py#L80-L95
- **Testing**: Thoroughly tested across multiple scenarios ...
````

## Resources

To conserve context space, load these as needed.

Skills: reusable task workflows live in [skills/](skills/) - check there for a skill matching your task before starting.

General:
- [Contributing guidelines](CONTRIBUTING.md)
- [Existing issues](https://github.com/ggml-org/llama.cpp/issues) and [existing PRs](https://github.com/ggml-org/llama.cpp/pulls)
- [How to add a new model](docs/development/HOWTO-add-model.md)
- [PR template](.github/pull_request_template.md)

Server:
- [Build documentation](docs/build.md)
- [Server usage documentation](tools/server/README.md)
- [Server development documentation](tools/server/README-dev.md) (if the user asks for a new feature, check that it falls inside the server's scope defined there)

Chat template and parser:
- [PEG parser](docs/development/parsing.md) - alternative to regex that llama.cpp uses to parse model output
- [Auto parser](docs/autoparser.md) - higher-level parser that uses PEG under the hood, automatically detects model-specific features
- [Jinja engine](common/jinja/README.md)

Testing:
- [Slice model](skills/slice-model/SKILL.md) - build a small slice (few layers/experts) of a big HF model without downloading the full weights, to test conversion and inference

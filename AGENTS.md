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

### Before any rebase or history rewrite

The working tree must be clean and a backup ref must exist first:

```bash
git branch backup/pre-<op>-$(date +%Y%m%d-%H%M%S) HEAD
```

Recover a botched rebase with `git rebase --abort` (it only unwinds the rebase state). Never
`git rebase --continue` or `git commit --amend` a rebase you did not start.

---

## Building

Build with the local `./build.sh`. It configures the full optimized build (every target, including
the test binaries) and builds it:

```bash
./build.sh
```

`./build.sh` is a local convenience script and is not committed here; if it is absent, configure
per [docs/build.md](docs/build.md) with the backend you need (e.g. `-DGGML_CUDA=ON`). Do not run a
bare `cmake --build` for the full build against a stale or foreign cache - it yields broken partial
builds. Targeted incremental rebuilds of specific targets after a source change are fine:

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
- [docs/development/HOWTO-add-model.md](docs/development/HOWTO-add-model.md) - adding a model
- [tools/server/README.md](tools/server/README.md) - server usage, including the automatic disk cache
- [tools/server/README-dev.md](tools/server/README-dev.md) - server internals
- [docs/autoparser.md](docs/autoparser.md) - the auto-parser (PEG grammar from a template)
- [common/jinja/README.md](common/jinja/README.md) - the Jinja engine
- [README-FORK.md](README-FORK.md) - the KV-cache fork: flags, usage, branches, upstream tracking
- [docs/prefill-continuation.md](docs/prefill-continuation.md) - the prefill feature
- [skills/slice-model/SKILL.md](skills/slice-model/SKILL.md) - slice a big HF model for testing (upstream skill; the other files under skills/ target upstream contributors)

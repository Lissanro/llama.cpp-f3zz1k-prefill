#!/usr/bin/env python3
"""Pre-download the HF test models used by the server pytest suites into LLAMA_CACHE.

The suites resolve models with --hf-repo at server startup, which downloads on
demand; on networks where the HF API is flaky, pre-populating the cache keeps
the suite runs offline-stable. The cache follows the HF hub local-cache layout
(models--<org>--<repo>/refs/main + snapshots/<commit>/), so entries produced
here are read back by the server's offline fallback.

Usage:
  python3 download_models.py                 # download everything that is missing
  python3 download_models.py --verify-only   # only report cache state
  python3 download_models.py --import DIR --as REPO[:TAG]  # install already
                              # downloaded files (e.g. saved by a browser)
                              # into the cache layout for REPO

Model list discovery: the (repo, file) tuples are collected by scanning the
test sources for *_hf_repo assignments and ggml-org repo strings, so new tests
are covered without editing this script.
"""

import argparse
import os
import re
import secrets
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent

# repo strings are only accepted from these org prefixes to avoid false
# positives on unrelated "a/b" quoted strings in the test sources
REPO_ORG_PREFIXES = ("ggml-org",)

REPO_ASSIGN_RE = re.compile(
    r"(?:model_draft_hf_repo|model_hf_repo|hf_repo)\s*=\s*\"([^\"]+)\"")
FILE_ASSIGN_RE = re.compile(r"model_hf_file\s*=\s*\"([^\"]+)\"")
BARE_REPO_RE = re.compile(
    r"\"([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(?::[A-Za-z0-9_.+-]+)?)\"")
COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")


def collect_tuples():
    """Scan the test sources for (repo, file-or-None) download tuples."""
    tuples = {}
    for path in sorted(TESTS_DIR.rglob("*.py")):
        current_repo = None
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            m = REPO_ASSIGN_RE.search(line)
            if m:
                current_repo = m.group(1)
                tuples.setdefault((current_repo, None), path.name)
                continue
            m = FILE_ASSIGN_RE.search(line)
            if m and current_repo:
                tuples[(current_repo, m.group(1))] = path.name
                continue
            for s in BARE_REPO_RE.findall(line):
                if s.split("/")[0].startswith(REPO_ORG_PREFIXES):
                    tuples.setdefault((s, None), path.name)
    return sorted(tuples.items(), key=lambda kv: (kv[0][0], kv[0][1] or ""))


def cache_dir():
    d = os.environ.get("LLAMA_CACHE")
    if not d:
        d = str(TESTS_DIR / "tmp")
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    return d


def split_repo_tag(repo_id):
    """Strip a trailing quant tag (repo:Q4_0); the server caches by bare repo id."""
    if ":" in repo_id:
        repo, tag = repo_id.rsplit(":", 1)
        if "/" not in tag:
            return repo, tag
    return repo_id, None


def repo_folder(repo_id):
    repo, _ = split_repo_tag(repo_id)
    return cache_dir() / ("models--" + repo.replace("/", "--"))


def read_cached_commit(repo_id):
    refs = repo_folder(repo_id) / "refs"
    if not refs.is_dir():
        return None
    main = refs / "main"
    if main.is_file():
        commit = main.read_text().strip()
        if COMMIT_RE.match(commit):
            return commit
    return None


def snapshot_dir(repo_id, commit):
    return repo_folder(repo_id) / "snapshots" / commit


def cached_model_files(repo_id):
    commit = read_cached_commit(repo_id)
    if not commit:
        return []
    snap = snapshot_dir(repo_id, commit)
    if not snap.is_dir():
        return []
    return sorted(p for p in snap.rglob("*") if p.is_file())


def tuple_cached(repo, file):
    """True if the cache holds something the server could resolve offline."""
    files = cached_model_files(repo)
    if not files:
        return False
    if file is None:
        # a preset-only repo (e.g. the router tests) caches just preset.ini;
        # the server reaching listening means its referenced models loaded
        return any(p.suffix == ".gguf" or p.name == "preset.ini" for p in files)
    snap = snapshot_dir(repo, read_cached_commit(repo))
    return any(p.relative_to(snap).as_posix() == file for p in files)


def server_bin():
    if os.environ.get("LLAMA_SERVER_BIN_PATH"):
        return Path(os.environ["LLAMA_SERVER_BIN_PATH"])
    exe = "llama-server.exe" if os.name == "nt" else "llama-server"
    return TESTS_DIR / ".." / ".." / ".." / "build" / "bin" / exe


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def download_tuple(repo, file, timeout_s):
    """Download one (repo, file) tuple through the server's own downloader."""
    bin_path = server_bin()
    if not bin_path.is_file():
        print(f"  server binary not found at {bin_path} (set LLAMA_SERVER_BIN_PATH)")
        return False
    port = free_port()
    cmd = [str(bin_path), "--hf-repo", repo,
           "--host", "127.0.0.1", "--port", str(port), "-c", "128"]
    if file:
        cmd += ["--hf-file", file]
    print(f"  $ {' '.join(cmd)}")
    # force CPU-only: the GPUs are usually busy with production cores, and a
    # CUDA build would try to allocate VRAM at load
    env = {**os.environ, "LLAMA_CACHE": str(cache_dir()), "CUDA_VISIBLE_DEVICES": ""}
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, errors="replace", env=env)
    deadline = time.time() + timeout_s
    tail = []
    ok = False
    while time.time() < deadline:
        line = proc.stdout.readline()
        if not line:
            break
        tail.append(line.rstrip())
        tail = tail[-5:]
        if "listening on" in line:
            ok = True
            break
    if time.time() >= deadline and not ok:
        proc.kill()
        print(f"  TIMEOUT after {timeout_s}s")
    else:
        proc.terminate()
    proc.wait(timeout=30)
    if not ok:
        print("  last output:")
        for l in tail:
            print(f"    {l}")
    return ok


def import_dir(repo, src_dir):
    """Install files from src_dir into the cache layout for repo."""
    folder = repo_folder(repo)
    commit = read_cached_commit(repo)
    if not commit:
        commit = secrets.token_hex(20)
    snap = snapshot_dir(repo, commit)
    snap.mkdir(parents=True, exist_ok=True)
    (folder / "refs").mkdir(parents=True, exist_ok=True)
    (folder / "refs" / "main").write_text(commit + "\n")
    n = 0
    for p in sorted(Path(src_dir).iterdir()):
        if not p.is_file():
            continue
        dst = snap / p.name
        if dst.exists():
            print(f"  exists: {p.name}")
            continue
        try:
            os.link(p, dst)
            how = "linked"
        except OSError:
            shutil.copy2(p, dst)
            how = "copied"
        print(f"  {how}: {p.name}")
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verify-only", action="store_true",
                    help="only report cache state, download nothing")
    ap.add_argument("--import", dest="imports", action="append", metavar="DIR",
                    help="install files from DIR into the cache layout")
    ap.add_argument("--as", dest="as_repo", metavar="REPO", action="append",
                    help="repo id for the preceding --import dir")
    ap.add_argument("--timeout", type=int, default=1800,
                    help="per-repo download timeout in seconds (default 1800)")
    ap.add_argument("repos", nargs="*", metavar="REPO",
                    help="only handle tuples whose repo id matches one of these prefixes")
    args = ap.parse_args()

    if args.imports:
        repos = args.as_repo or []
        if len(repos) != len(args.imports):
            sys.exit("each --import DIR needs one --as REPO")
        for src, repo in zip(args.imports, repos):
            print(f"importing {src} as {repo}:")
            import_dir(repo, src)
        return

    tuples = collect_tuples()
    if args.repos:
        tuples = [kv for kv in tuples
                  if any(kv[0][0] == r or kv[0][0].startswith(r + "/") for r in args.repos)]
        print(f"{len(tuples)} tuples after filtering by {args.repos}")
    print(f"found {len(tuples)} model repo/file tuples in the test sources:")
    for (repo, file), src in tuples:
        print(f"  {repo}" + (f" [{file}]" if file else "") + f"  ({src})")

    missing = []
    for (repo, file), src in tuples:
        label = repo + (f" [{file}]" if file else "")
        if tuple_cached(repo, file):
            print(f"CACHED  {label}")
            continue
        print(f"MISSING {label}")
        if not args.verify_only:
            if download_tuple(repo, file, args.timeout) and tuple_cached(repo, file):
                print(f"CACHED  {label} (after download)")
                continue
            print(f"FAILED  {label}")
        missing.append(label)

    print()
    print(f"cache: {cache_dir()}")
    if missing:
        print(f"{len(missing)} tuple(s) still missing:")
        for label in missing:
            print(f"  {label}")
        sys.exit(1)
    print("all model tuples are cached")


if __name__ == "__main__":
    main()

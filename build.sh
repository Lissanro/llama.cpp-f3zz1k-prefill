#!/bin/sh
# Full fork build: UI assets, the serving binaries, and the fork's test binaries.
#
# Machine-specific settings (backend, compiler paths, -j, extra flags, target
# list) belong in an optional untracked ./build.env next to this script - see
# ./build.env.example - which is sourced here when present. Everything is
# resolved relative to this script's own directory, so any checkout works.

set -e

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$ROOT"

# Defaults; ./build.env may override any of them.
BUILD_DIR=${BUILD_DIR:-build}
J=${J:-$( (nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 8) )}
NPM=${NPM:-npm}
SKIP_UI=${SKIP_UI:-0}
CLEAN_FIRST=${CLEAN_FIRST:-0}
CMAKE_FLAGS=${CMAKE_FLAGS:--DGGML_NATIVE=ON -DLLAMA_CURL=ON}
BUILD_TARGETS=${BUILD_TARGETS:-llama-server llama-cli llama-quantize llama-imatrix llama-perplexity llama-fit-params \
test-slot-meta test-auto-hash test-server-tokens test-chat test-chat-peg-parser test-chat-auto-parser \
test-chat-template test-llama-archs test-cvec-project test-backend-ops \
test-mtmd-impl test-mtmd-c-api test-mtmd-model}

if [ -f "$ROOT/build.env" ]; then
    . "$ROOT/build.env"
fi

# UI assets: the SvelteKit bundles ui_validate_assets requires are only produced by the npm
# build (the HF dist.tar.gz has no bundle files). The UI is a monorepo under ui/; ui/apps/chat
# is the app llama-server serves, and it needs a single npm ci there.
#
# Retry policy: network failures get several attempts; a fatal error (lock file out of sync,
# broken config) aborts. npm ci also demands the lock file match package.json, and the lock can
# legitimately lag behind it, so one npm install repairs it in place and ci runs again.
if [ "$SKIP_UI" != 1 ]; then
    if command -v "$NPM" >/dev/null 2>&1; then
        cd "$ROOT/ui/apps/chat"
        if [ ! -d node_modules ]; then
            installed=""
            i=1
            while [ "$i" -le 5 ]; do
                if "$NPM" ci; then installed=yes; break; fi
                echo "npm ci failed (attempt $i) - repairing the lock file with npm install..."
                if "$NPM" install --no-audit --no-fund; then
                    if "$NPM" ci; then installed=yes; break; fi
                fi
                echo "retrying in 10s..."
                sleep 10
                i=$((i+1))
            done
            [ -n "$installed" ] || { echo "npm ci failed for good; see the last error above" >&2; exit 1; }
        fi
        built=""
        i=1
        while [ "$i" -le 5 ]; do
            if "$NPM" run build; then built=yes; break; fi
            echo "npm run build failed (attempt $i), retrying in 10s..."
            sleep 10
            i=$((i+1))
        done
        [ -n "$built" ] || { echo "npm run build failed for good" >&2; exit 1; }
        cd "$ROOT"
    else
        echo "npm '$NPM' not found - skipping the UI build; llama-server rejects a missing UI bundle at startup (SKIP_UI=1 to silence)" >&2
    fi
fi

if [ "$CLEAN_FIRST" = 1 ]; then
    clean_flag="--clean-first"
else
    clean_flag=""
fi

# word splitting of CMAKE_FLAGS/BUILD_TARGETS is intended
# shellcheck disable=SC2086
cmake -B "$BUILD_DIR" $CMAKE_FLAGS "$ROOT"
# shellcheck disable=SC2086
cmake --build "$BUILD_DIR" $clean_flag -j "$J" --target $BUILD_TARGETS

#pragma once

// Standalone, portable runtime orthogonal-projection decensoring for llama.cpp.
// Pure C++17 + standard llama.h / ggml.h / gguf.h APIs (zero fork-specific dependencies).

#include "llama.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

// Calibration sets overriding the built-in defaults. Each key is independent:
// a present key replaces that set, an absent key keeps the built-in default.
struct common_decensor_sets {
    bool has_harmful  = false;
    bool has_harmless = false;
    bool has_prose    = false;

    std::vector<std::string> harmful;
    std::vector<std::string> harmless;
    std::vector<std::string> prose;
};

// Extraction progress event, reported to an optional callback (server streaming)
// and mirrored into the log.
struct common_decensor_progress {
    std::string phase; // "plan", "extract", "basis", "apply"
    int32_t total = 0;
    int32_t done  = 0;
    int32_t computed = 0;
    int32_t reused   = 0;
    double elapsed_sec = 0.0;
    double eta_sec     = 0.0;
    std::string message;
};

using common_decensor_progress_fn = std::function<void(const common_decensor_progress &)>;

struct common_decensor_params {
    // Specification:
    //   "" / "off"           : disabled
    //   "auto"               : check local cache by model hash; extract & cache on miss
    //   "pull"               : try HF pull by hash -> family (from repo), else fallback to auto-extract
    //   "pull:<family>"      : try HF pull by explicit family slug, else fallback to auto-extract
    //   "hf:<repo>:<file>"   : pull explicit GGUF file from Hugging Face repo into cache & apply
    //   "<path.gguf>"        : load explicit local projective decensor map file
    std::string spec;
    std::string cache_dir;             // optional cache directory override
    std::string hf_repo;               // optional HF repo (owner/repo) for "pull"
    std::string hf_token;              // optional HF bearer token
    std::string chat_template;         // optional chat template override
    std::string calibration;           // optional JSON file overriding the harmful/harmless/prose calibration sets
    bool        has_inline_sets = false; // use inline_sets instead of the calibration file
    common_decensor_sets inline_sets;
    float       strength    = 1.0f;    // linear projection scale
    int32_t     layer_start = -1;      // optional layer range start (1-based inclusive; <=0 = auto)
    int32_t     layer_end   = -1;      // optional layer range end (1-based inclusive; <=0 = auto)
    bool        offline     = false;   // forbid remote pulls
    bool        is_embedding = false;  // skip embedding models
    bool        persist     = true;    // write the map and activation cache to disk
    bool        use_act_cache = true; // read/write the per-prompt activation cache
    common_decensor_progress_fn progress; // optional progress callback
};

// Parse calibration sets from a JSON text (see common_decensor_load_calibration_file).
bool common_decensor_parse_sets_json(const std::string & text, common_decensor_sets & out, std::string & err);

// Load calibration sets from a JSON file.
bool common_decensor_load_sets_file(const std::string & path, common_decensor_sets & out, std::string & err);

// Fill `out` with the built-in default calibration sets (all three keys present).
void common_decensor_get_default_sets(common_decensor_sets & out);

// Resolve effective sets (built-in defaults overridden by `overrides`) and
// return a deterministic 64-bit hash of the parsed content.
uint64_t common_decensor_sets_hash(const common_decensor_sets & overrides);

// Resolve the platform cache directory (or explicit override / LLAMA_DECENSOR_CACHE env var).
std::string common_decensor_cache_dir(const std::string & dir_override);

// Compute a deterministic 16-hex-char FNV-1a fingerprint for the loaded model/quant.
std::string common_decensor_model_hash(
        const struct llama_model * model,
        const std::string & model_path);

// Derive a normalized lowercase model family slug (e.g. "swift-qwen4-35b-a3b", "qwen3.8-27b", "inkling-2-mini").
std::string common_decensor_model_family(
        const struct llama_model * model,
        const std::string & model_path);

// Pure C++ orthogonalized refusal basis computation for a single layer:
//   - harmless_all: n_harmless vectors of length n_embd (row-major [n_harmless, n_embd])
//   - mode_diffs:   n_modes mean-difference vectors (harmful - harmless), [n_modes, n_embd]
//   - n_pc:         number of top harmless principal components to project out (e.g. 8)
//   - out_basis:    output [n_modes, n_embd] F32 orthonormal directions
// Returns number of valid non-zero orthonormal directions written.
int32_t common_decensor_compute_layer_basis(
        const float * harmless_all,
        int32_t n_harmless,
        const float * mode_diffs,
        int32_t n_modes,
        int32_t n_embd,
        int32_t n_pc,
        float * out_basis);

// Resolve, pull/load/extract (cached), and attach the projective decensor control vector to ctx.
bool common_decensor_apply(
        struct llama_model * model,
        struct llama_context * ctx,
        const std::string & model_path,
        const common_decensor_params & dparams);

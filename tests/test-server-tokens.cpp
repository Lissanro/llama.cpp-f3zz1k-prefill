// tests for the server_tokens media-safe accessors used by the auto disk cache:
// get_cell_tokens(), extract_media_records(), boundary_is_chunk_safe(); and for the prefill
// echo diffs (return_prefill) built by server_prefill_echo_diffs()

#include "server-common.h"
#include "server-task.h"
#include "mtmd.h"

#include <cstdio>
#include <string>
#include <vector>

static void test_prefill_echo_diffs() {
    // per-token echo: one diff per prefill text token, tagged with its section, ids aligned
    // 1:1 with the diffs; structural tokens emit nothing
    {
        const llama_tokens toks = {1, 2, 3, 4};
        const std::vector<std::string> pieces = {"a", "b", "<s>", "c"};
        const std::vector<int8_t> sections = {
            SERVER_PREFILL_REASONING, SERVER_PREFILL_REASONING,
            SERVER_PREFILL_STRUCTURAL, SERVER_PREFILL_CONTENT,
        };
        std::vector<common_chat_msg_diff> diffs;
        std::vector<llama_tokens> ids;
        server_prefill_echo_diffs(toks, pieces, sections, "", "", {}, diffs, ids);
        GGML_ASSERT(diffs.size() == 3);
        GGML_ASSERT(ids.size() == 3);
        GGML_ASSERT(diffs[0].reasoning_content_delta == "a" && diffs[0].content_delta.empty());
        GGML_ASSERT(diffs[1].reasoning_content_delta == "b");
        GGML_ASSERT(diffs[2].content_delta == "c" && diffs[2].reasoning_content_delta.empty());
        GGML_ASSERT(ids[0].size() == 1 && ids[0][0] == toks[0]);
        GGML_ASSERT(ids[1].size() == 1 && ids[1][0] == toks[1]);
        GGML_ASSERT(ids[2].size() == 1 && ids[2][0] == toks[3]);
    }

    // per-token echo with only structural tokens (tool-call-only prefill): nothing emitted
    {
        const llama_tokens toks = {5, 6};
        const std::vector<std::string> pieces = {"x", "y"};
        const std::vector<int8_t> sections(2, SERVER_PREFILL_STRUCTURAL);
        std::vector<common_chat_msg_diff> diffs;
        std::vector<llama_tokens> ids;
        server_prefill_echo_diffs(toks, pieces, sections, "", "", {}, diffs, ids);
        GGML_ASSERT(diffs.empty());
        GGML_ASSERT(ids.empty());
    }

    // coarse echo (missing attribution): the reasoning/content blobs keep their shape and the
    // first diff carries the whole prefill id array
    {
        const llama_tokens toks = {7, 8, 9};
        std::vector<common_chat_msg_diff> diffs;
        std::vector<llama_tokens> ids;
        server_prefill_echo_diffs(toks, {}, {}, "AB", "CD", {}, diffs, ids);
        GGML_ASSERT(diffs.size() == 2);
        GGML_ASSERT(diffs[0].reasoning_content_delta == "AB");
        GGML_ASSERT(diffs[1].content_delta == "CD");
        GGML_ASSERT(ids.size() == 2);
        GGML_ASSERT(ids[0] == toks);
        GGML_ASSERT(ids[1].empty());
    }

    // coarse echo with structured tool calls and no reasoning/content
    {
        const llama_tokens toks = {10, 11};
        common_chat_tool_call tc;
        tc.name = "f";
        tc.arguments = "{}";
        tc.id = "call_0";
        std::vector<common_chat_msg_diff> diffs;
        std::vector<llama_tokens> ids;
        server_prefill_echo_diffs(toks, {}, {}, "", "", {tc}, diffs, ids);
        GGML_ASSERT(diffs.size() == 1);
        GGML_ASSERT(diffs[0].tool_call_index == 0);
        GGML_ASSERT(diffs[0].tool_call_delta.name == "f");
        GGML_ASSERT(ids.size() == 1 && ids[0] == toks);
    }

    // coarse echo, reasoning only: single diff carrying the ids
    {
        const llama_tokens toks = {12};
        std::vector<common_chat_msg_diff> diffs;
        std::vector<llama_tokens> ids;
        server_prefill_echo_diffs(toks, {}, {}, "R", "", {}, diffs, ids);
        GGML_ASSERT(diffs.size() == 1);
        GGML_ASSERT(diffs[0].reasoning_content_delta == "R");
        GGML_ASSERT(ids.size() == 1 && ids[0] == toks);
    }
}

int main(void) {
    // mtmd_test_create_input_chunks: one text chunk {1, 2, 3, 4, 5} followed by one
    // 4x4 image chunk with id "image_1" (no model required)
    mtmd::input_chunks chunks(mtmd_test_create_input_chunks());
    GGML_ASSERT(chunks.ptr);
    GGML_ASSERT(chunks.size() == 2);

    const size_t n_text = 5;
    const size_t n_img  = mtmd_input_chunk_get_n_tokens(chunks[1]);
    const size_t n_pos  = (size_t) mtmd_input_chunk_get_n_pos(chunks[1]);
    GGML_ASSERT(n_img > 0);

    server_tokens toks(chunks, /* has_mtmd */ true);
    GGML_ASSERT(toks.size() == n_text + n_img);

    // get_cell_tokens: cell-aligned, media cells are LLAMA_TOKEN_NULL
    {
        const llama_tokens & cells = toks.get_cell_tokens();
        GGML_ASSERT(cells.size() == n_text + n_img);
        for (size_t i = 0; i < n_text; ++i) {
            GGML_ASSERT(cells[i] == (llama_token) (i + 1));
        }
        for (size_t i = n_text; i < cells.size(); ++i) {
            GGML_ASSERT(cells[i] == LLAMA_TOKEN_NULL);
        }
    }

    // get_cell_tokens on a text-only prompt: no media, no NULLs, no mtmd assert
    {
        const llama_tokens text = { 10, 20, 30 };
        server_tokens text_toks(text, /* has_mtmd */ false);
        GGML_ASSERT(text_toks.get_cell_tokens() == text);
        GGML_ASSERT(text_toks.extract_media_records().empty());
        for (size_t i = 0; i <= text.size(); ++i) {
            GGML_ASSERT(text_toks.boundary_is_chunk_safe(i));
        }
    }

    // extract_media_records: one record describing the image chunk
    const std::vector<server_media_record> records = toks.extract_media_records();
    {
        GGML_ASSERT(records.size() == 1);
        const server_media_record & rec = records[0];
        GGML_ASSERT(rec.start_idx == n_text);
        GGML_ASSERT(rec.n_tokens  == n_img);
        GGML_ASSERT(rec.n_pos     == n_pos);
        GGML_ASSERT(rec.nx        == 4);
        GGML_ASSERT(rec.ny        == 4);
        GGML_ASSERT(rec.is_audio  == 0);
        GGML_ASSERT(rec.id        == "image_1");
    }

    // boundary_is_chunk_safe: safe at text tokens, the chunk start and one-past-the-end;
    // unsafe strictly inside the chunk
    {
        for (size_t i = 0; i <= n_text; ++i) {
            GGML_ASSERT(toks.boundary_is_chunk_safe(i)); // text tokens + chunk start
        }
        for (size_t i = n_text + 1; i < n_text + n_img; ++i) {
            GGML_ASSERT(!toks.boundary_is_chunk_safe(i)); // strictly inside the image
        }
        GGML_ASSERT(toks.boundary_is_chunk_safe(n_text + n_img)); // one-past-the-end
    }

    // the record-based overload (scan-time shape) must agree with the member at every idx
    {
        const llama_tokens & cells = toks.get_cell_tokens();
        for (size_t i = 0; i <= cells.size(); ++i) {
            GGML_ASSERT(boundary_is_chunk_safe(cells, records, i) == toks.boundary_is_chunk_safe(i));
        }
    }

    test_prefill_echo_diffs();

    printf("test-server-tokens: all tests passed\n");
    return 0;
}

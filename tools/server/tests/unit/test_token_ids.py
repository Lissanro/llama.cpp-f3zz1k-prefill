# Token ids in OAI chat responses: the `tokens` field on non-streaming responses and on
# streaming chunks, plus the per-token prefill echo (return_prefill). The invariant under
# test: the generated ids concatenated over a stream equal the generated ids of the
# non-streaming response for the same generation, and with return_prefill the stream first
# carries the per-token echo ids (every non-structural prefill id, in prefill order).
#
# The template is a minimal chatml variant that renders reasoning_content inside thinking
# tags, so reasoning prefills go through the reconstructed prefill path (per-token echo).
import json
import pytest
from utils import *

server: ServerProcess

# thinking tags are assembled at runtime to keep the file free of literal special-tag text
THINK_START = "<" + "think" + ">"
THINK_END = "<" + "/" + "think" + ">"

CHAT_TEMPLATE = (
    "{%- for message in messages %}{%- if message.role == 'assistant' %}"
    "<|im_start|>assistant\n"
    "{%- if message.reasoning_content %}__THINK_START__\n"
    "{{ message.reasoning_content }}\n__THINK_END__\n"
    "{%- endif %}{{ message.content }}<|im_end|>\n"
    "{%- else %}<|im_start|>{{ message.role }}\n"
    "{{ message.content }}<|im_end|>\n"
    "{%- endif %}{%- endfor %}{%- if add_generation_prompt %}"
    "<|im_start|>assistant\n{%- endif %}"
).replace("__THINK_START__", THINK_START).replace("__THINK_END__", THINK_END)

SYSTEM = {"role": "system", "content": "You are a helpful assistant. Answer concisely."}
USER = {"role": "user", "content": "What is 2+2?"}
PREFILL_REASONING = "I think it is"
PREFILL_CONTENT = "The answer is"


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()
    server.jinja = True
    server.chat_template = CHAT_TEMPLATE
    server.temperature = 0.0


def _non_streaming(messages, return_prefill=None, max_tokens=16):
    data = {"max_tokens": max_tokens, "messages": messages}
    if return_prefill is not None:
        data["return_prefill"] = return_prefill
    res = server.make_request("POST", "/chat/completions", data={**data, "stream": False})
    assert res.status_code == 200
    return res.body


def _streaming(messages, return_prefill=None, max_tokens=16):
    data = {"max_tokens": max_tokens, "messages": messages, "stream": True}
    if return_prefill is not None:
        data["return_prefill"] = return_prefill
    chunks = list(server.make_stream_request("POST", "/chat/completions", data=data))
    token_lists = []
    text = {"reasoning_content": [], "content": []}
    for chunk in chunks:
        assert chunk["choices"], "every chunk carries a choice"
        if "tokens" in chunk:
            assert isinstance(chunk["tokens"], list)
            assert all(isinstance(t, int) for t in chunk["tokens"])
            token_lists.append(chunk["tokens"])
        delta = chunk["choices"][0]["delta"]
        for field in text:
            if delta.get(field) is not None:
                text[field].append(delta[field])
    return token_lists, {k: "".join(v) for k, v in text.items()}


def test_non_streaming_tokens_field():
    global server
    server.start()
    body = _non_streaming([SYSTEM, USER])
    tokens = body["tokens"]
    assert isinstance(tokens, list) and len(tokens) > 0
    assert len(tokens) == body["usage"]["completion_tokens"]


def test_stream_concat_matches_non_streaming():
    global server
    server.start()
    body = _non_streaming([SYSTEM, USER])
    token_lists, text = _streaming([SYSTEM, USER])
    assert token_lists, "the stream carries token ids"
    assert [t for lst in token_lists for t in lst] == body["tokens"]
    assert text["content"] == body["choices"][0]["message"]["content"]


def test_return_prefill_streaming_per_token_echo():
    global server
    server.start()
    messages = [SYSTEM, USER, {"role": "assistant",
                               "reasoning_content": PREFILL_REASONING,
                               "content": PREFILL_CONTENT}]
    body_true = _non_streaming(messages, return_prefill=True)
    body_false = _non_streaming(messages, return_prefill=False)

    # greedy generation is identical in both runs; return_prefill only prepends the prefill
    # ids, so their count is the length difference
    tokens_true = body_true["tokens"]
    tokens_false = body_false["tokens"]
    assert tokens_false and tokens_true[-len(tokens_false):] == tokens_false
    n_prefill = len(tokens_true) - len(tokens_false)
    assert n_prefill > 0

    # message includes the prefill only with return_prefill
    msg_true = body_true["choices"][0]["message"]
    msg_false = body_false["choices"][0]["message"]
    assert msg_true["reasoning_content"].startswith(PREFILL_REASONING)
    assert msg_true["content"].startswith(PREFILL_CONTENT)
    assert not (msg_false.get("reasoning_content") or "").startswith(PREFILL_REASONING)
    assert not msg_false["content"].startswith(PREFILL_CONTENT)

    token_lists, text = _streaming(messages, return_prefill=True)
    concat = [t for lst in token_lists for t in lst]
    # the stream carries the echo ids first, then the generated ids. Structural prefill
    # tokens (assistant opener, thinking tags) emit nothing, so the echo ids are exactly
    # the non-structural part of the non-streaming prefill id array, in order
    n_stream_prefill = len(concat) - len(tokens_false)
    echo_ids = concat[:n_stream_prefill]
    assert concat[n_stream_prefill:] == tokens_false
    # every echoed id is a prefill id, in prefill order; the structural ids are the only
    # prefill ids missing from the stream
    prefill_ids = tokens_true[:n_prefill]
    it = iter(prefill_ids)
    assert all(any(tok == p for p in it) for tok in echo_ids)
    assert 0 < n_stream_prefill < n_prefill
    # the first n_stream_prefill chunks-with-ids are the synthetic per-token echo chunks:
    # one id each, in echo order
    assert len(token_lists) >= n_stream_prefill
    assert all(len(lst) == 1 for lst in token_lists[:n_stream_prefill])
    assert [lst[0] for lst in token_lists[:n_stream_prefill]] == echo_ids
    # the pieces reassemble the prefilled turn; the stream is session-faithful while the
    # non-streaming message tolerates the generation prompt's whitespace around thinking tags,
    # so compare with that tolerance
    assert text["reasoning_content"].strip() == msg_true["reasoning_content"].strip()
    assert text["content"].strip() == msg_true["content"].strip()


def test_qwen_thinking_content_and_tool_prefill():
    global server
    server.chat_template_file = "../../../models/templates/Qwen3.5-4B.jinja"
    server.n_ctx = 4096
    server.start()

    body = _non_streaming([SYSTEM, USER, {"role": "assistant", "content": PREFILL_CONTENT}], return_prefill=True, max_tokens=1)
    msg = body["choices"][0]["message"]
    assert msg["content"].startswith(PREFILL_CONTENT)
    assert not msg.get("reasoning_content")

    raw = "<tool_call>\n<function=read_file>\n<parameter=path>\n/tmp/sample.txt\n</parameter>\n</function>\n</tool_call>"
    tools = [{"type": "function", "function": {"name": "read_file", "description": "Read a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]
    res = server.make_request("POST", "/chat/completions", data={
        "messages": [SYSTEM, {"role": "user", "content": "Read /tmp/sample.txt."}, {"role": "assistant", "tool_calls_raw": raw}],
        "tools": tools,
        "max_tokens": 1,
        "stream": False,
        "return_prefill": True,
    })
    assert res.status_code == 200
    msg = res.body["choices"][0]["message"]
    assert not msg.get("reasoning_content")
    calls = msg.get("tool_calls") or []
    assert calls and calls[0]["function"]["name"] == "read_file"
    assert json.loads(calls[0]["function"]["arguments"])["path"] == "/tmp/sample.txt"

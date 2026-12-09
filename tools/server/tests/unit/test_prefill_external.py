# End-to-end assistant prefill tests against an already-running tool-capable server.
# Set PREFILL_TEST_BASE_URL to override the default http://127.0.0.1:5021.
# The suite skips when no server is listening; it never starts or stops that server.
import json
import os

import pytest
import requests

BASE_URL = os.environ.get("PREFILL_TEST_BASE_URL", "http://127.0.0.1:5021").rstrip("/")
SYSTEM = {"role": "system", "content": "Answer concisely and use the provided tools when appropriate."}
READ_TOOL = {"type": "function", "function": {"name": "read_file", "description": "Read a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}
WRITE_TOOL = {"type": "function", "function": {"name": "write_file", "description": "Write text to a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}}
TOOLS = [READ_TOOL, WRITE_TOOL]


@pytest.fixture(scope="module")
def server_url():
    try:
        res = requests.get(BASE_URL + "/health", timeout=3)
    except requests.RequestException:
        pytest.skip("no llama-server for external prefill tests at " + BASE_URL)
    if res.status_code != 200:
        pytest.skip("no healthy llama-server for external prefill tests at " + BASE_URL)
    return BASE_URL


def request(server_url, messages, *, stream=False, tools=TOOLS, tool_choice="auto", max_tokens=128, return_prefill=None):
    body = {"messages": messages, "tools": tools, "tool_choice": tool_choice, "max_tokens": max_tokens, "stream": stream, "temperature": 0.0}
    if return_prefill is not None:
        body["return_prefill"] = return_prefill
    if stream:
        res = requests.post(server_url + "/v1/chat/completions", json=body, stream=True, timeout=180)
        assert res.status_code == 200, res.text
        chunks = []
        for line in res.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data: "):
                continue
            data = line[6:].strip()
            if data == "[DONE]":
                continue
            chunks.append(json.loads(data))
        return chunks
    res = requests.post(server_url + "/v1/chat/completions", json=body, timeout=180)
    assert res.status_code == 200, res.text
    return res.json()


def control_raw(server_url, tool, user_text):
    choice = request(server_url, [SYSTEM, {"role": "user", "content": user_text}], tools=[tool], tool_choice="required", max_tokens=256)["choices"][0]
    calls = choice["message"].get("tool_calls") or []
    assert choice["finish_reason"] == "tool_calls" and calls, choice
    assert calls[0]["function"]["name"] == tool["function"]["name"]
    raw = calls[0].get("__raw") or ""
    assert raw, "the server must return raw tool-call text for continuation"
    return raw, calls[0]


def raw_prefix_before(raw, needle):
    assert needle in raw, raw
    return raw[:raw.index(needle)]


def arguments(call):
    args = call["function"]["arguments"]
    return json.loads(args) if isinstance(args, str) else args


def stream_tool_calls(chunks):
    names = {}
    args = {}
    raw = {}
    finish = None
    for chunk in chunks:
        for choice in chunk.get("choices", []):
            if choice.get("finish_reason"):
                finish = choice["finish_reason"]
            for tc in choice.get("delta", {}).get("tool_calls", []):
                idx = tc.get("index", 0)
                fn = tc.get("function", {})
                if fn.get("name"):
                    names[idx] = fn["name"]
                args[idx] = args.get(idx, "") + (fn.get("arguments") or "")
                raw[idx] = raw.get(idx, "") + (tc.get("__raw") or "")
    return names, args, raw, finish


def test_reasoning_and_content_cases_nonstreaming(server_url):
    user = {"role": "user", "content": "Read /tmp/sample.txt."}
    reasoning = "I need to read the file."
    content = "I will call read_file."
    for case, trailing in [
        (1, {"role": "assistant", "reasoning_content": reasoning}),
        (2, {"role": "assistant", "reasoning_content": reasoning, "content": content}),
        (4, {"role": "assistant", "reasoning_content": reasoning, "content": ""}),
    ]:
        body = request(server_url, [SYSTEM, user, trailing], max_tokens=1, return_prefill=True)
        msg = body["choices"][0]["message"]
        assert (msg.get("reasoning_content") or "").lstrip().startswith(reasoning), case
        if case == 2:
            assert (msg.get("content") or "").startswith(content)

    body = request(server_url, [SYSTEM, {"role": "user", "content": "What is 2+2?"}, {"role": "assistant", "content": "The answer is"}], tools=[], max_tokens=1, return_prefill=True)
    msg = body["choices"][0]["message"]
    assert msg["content"].startswith("The answer is")
    assert not msg.get("reasoning_content")


def test_complete_tool_calls_nonstreaming(server_url):
    raw, control = control_raw(server_url, READ_TOOL, "Read /tmp/sample.txt.")
    trailing_raw = {"role": "assistant", "tool_calls_raw": raw}
    body = request(server_url, [SYSTEM, {"role": "user", "content": "Read /tmp/sample.txt."}, trailing_raw], tools=[READ_TOOL], max_tokens=1, return_prefill=True)
    calls = body["choices"][0]["message"].get("tool_calls") or []
    assert calls and calls[0]["function"]["name"] == "read_file"
    assert arguments(calls[0])["path"] == "/tmp/sample.txt"

    structured = {"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": "read_file", "arguments": control["function"]["arguments"]}}]}
    body = request(server_url, [SYSTEM, {"role": "user", "content": "Read /tmp/sample.txt."}, structured], tools=[READ_TOOL], max_tokens=1, return_prefill=True)
    calls = body["choices"][0]["message"].get("tool_calls") or []
    assert calls and calls[0]["function"]["name"] == "read_file"
    assert arguments(calls[0])["path"] == "/tmp/sample.txt"


def test_single_partial_write_nonstreaming(server_url):
    raw, _ = control_raw(server_url, WRITE_TOOL, "Write 'hello world' to /tmp/sample.txt.")
    partial = raw_prefix_before(raw, "hello world")
    body = request(server_url, [SYSTEM, {"role": "user", "content": "Write 'hello world' to /tmp/sample.txt."}, {"role": "assistant", "tool_calls_raw": partial}], tools=[WRITE_TOOL], max_tokens=128, return_prefill=False)
    choice = body["choices"][0]
    calls = choice["message"].get("tool_calls") or []
    assert choice["finish_reason"] == "tool_calls" and calls, choice
    assert calls[0]["function"]["name"] == "write_file"
    args = arguments(calls[0])
    assert args["path"] == "/tmp/sample.txt"
    assert "hello world" in args["content"]


def test_complete_then_partial_nonstreaming(server_url):
    raw, _ = control_raw(server_url, READ_TOOL, "Read /tmp/sample.txt.")
    second = raw.replace("/tmp/sample.txt", "/tmp/sample2.txt")
    partial = raw_prefix_before(second, "/tmp/sample2.txt")
    messages = [SYSTEM, {"role": "user", "content": "Read /tmp/sample.txt and /tmp/sample2.txt."}, {"role": "assistant", "tool_calls_raw": raw + partial}]
    body = request(server_url, messages, tools=[READ_TOOL], max_tokens=128, return_prefill=False)
    calls = body["choices"][0]["message"].get("tool_calls") or []
    assert calls and arguments(calls[0])["path"] == "/tmp/sample2.txt", calls

    body = request(server_url, messages, tools=[READ_TOOL], max_tokens=128, return_prefill=True)
    calls = body["choices"][0]["message"].get("tool_calls") or []
    assert len(calls) >= 2, calls
    assert arguments(calls[0])["path"] == "/tmp/sample.txt"
    assert arguments(calls[1])["path"] == "/tmp/sample2.txt"


def test_reasoning_and_content_streaming(server_url):
    reasoning = "I need to read the file."
    content = "I will call read_file."
    messages = [SYSTEM, {"role": "user", "content": "Read /tmp/sample.txt."}, {"role": "assistant", "reasoning_content": reasoning, "content": content}]
    chunks = request(server_url, messages, max_tokens=1, return_prefill=True, stream=True)
    reasoning_out = ""
    content_out = ""
    saw_tokens = False
    for chunk in chunks:
        saw_tokens = saw_tokens or "tokens" in chunk
        for choice in chunk.get("choices", []):
            delta = choice.get("delta", {})
            reasoning_out += delta.get("reasoning_content") or ""
            content_out += delta.get("content") or ""
    assert reasoning_out.lstrip().startswith(reasoning)
    assert content_out.startswith(content)
    assert saw_tokens


def test_single_partial_write_streaming(server_url):
    raw, _ = control_raw(server_url, WRITE_TOOL, "Write 'hello world' to /tmp/sample.txt.")
    partial = raw_prefix_before(raw, "hello world")
    chunks = request(server_url, [SYSTEM, {"role": "user", "content": "Write 'hello world' to /tmp/sample.txt."}, {"role": "assistant", "tool_calls_raw": partial}], tools=[WRITE_TOOL], max_tokens=128, return_prefill=False, stream=True)
    names, args, raw_delta, finish = stream_tool_calls(chunks)
    assert finish == "tool_calls" and names, (names, args, raw_delta, finish)
    idx = next(iter(names))
    assert names[idx] == "write_file"
    parsed = json.loads(args[idx])
    assert parsed["path"] == "/tmp/sample.txt"
    assert "hello world" in parsed["content"]
    assert raw_delta[idx], "the generated raw suffix must be streamed"
    assert "hello world" in partial + raw_delta[idx]


def test_complete_then_partial_streaming(server_url):
    raw, _ = control_raw(server_url, READ_TOOL, "Read /tmp/sample.txt.")
    second = raw.replace("/tmp/sample.txt", "/tmp/sample2.txt")
    partial = raw_prefix_before(second, "/tmp/sample2.txt")
    chunks = request(server_url, [SYSTEM, {"role": "user", "content": "Read /tmp/sample.txt and /tmp/sample2.txt."}, {"role": "assistant", "tool_calls_raw": raw + partial}], tools=[READ_TOOL], max_tokens=128, return_prefill=False, stream=True)
    names, args, raw_delta, finish = stream_tool_calls(chunks)
    assert finish == "tool_calls" and names, (names, args, raw_delta, finish)
    idx = next(iter(names))
    assert names[idx] == "read_file"
    assert json.loads(args[idx])["path"] == "/tmp/sample2.txt"
    assert raw_delta[idx], "the second call's generated raw suffix must be streamed"
    assert "/tmp/sample2.txt" in partial + raw_delta[idx]

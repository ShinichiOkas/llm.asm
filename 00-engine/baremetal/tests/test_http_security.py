"""Exercise the firmware handler in a Linux process with an in-memory TCP slot."""
import json
from pathlib import Path
import random
import subprocess
import sys
import unittest

BIN = Path(sys.argv.pop(1) if len(sys.argv) > 1 else "build/native_http_sec").resolve()
HOST = b"Host: 10.0.0.1:8080"
TOKEN = b"0123456789abcdef0123456789abcdef"
AUTH = b"Authorization: Bearer " + TOKEN
CT = b"Content-Type: application/json"
MESSAGES = b'{"messages":[{"role":"user","content":"hi"}]}'
CHAT = b"POST /v1/chat/completions HTTP/1.1"


def request(line, *fields, body=b""):
    return b"\r\n".join((line, *fields, b"", body))


class HttpSecurity(unittest.TestCase):
    def exchange(self, wire, status, *args):
        out = subprocess.run([BIN, *args], input=wire, stdout=subprocess.PIPE,
                             check=True, timeout=2).stdout
        if status is None:
            self.assertEqual(out, b"")
            return
        headers, body = out.split(b"\r\n\r\n", 1)
        self.assertEqual(int(headers.split()[1]), status, out[:200])
        self.assertNotIn(b"access-control-allow-origin", headers.lower())
        return headers, body

    def test_local_tool_policy(self):
        subprocess.run([BIN, "tools"], check=True, timeout=2)

    def test_boot_token(self):
        result = subprocess.run([BIN, "entropy"], timeout=2)
        if result.returncode == 77:
            self.skipTest("RDRAND unavailable")
        self.assertEqual(result.returncode, 0)

    def test_minimal_health(self):
        _, body = self.exchange(request(b"GET /health HTTP/1.1", HOST), 200)
        self.assertEqual(json.loads(body), {"status": "ok"})

    def test_authentication(self):
        for route in (b"GET /v1/models", b"GET /screenshot", b"GET /apps/demo", b"GET /preview",
                      b"POST /v1/chat/completions"):
            for fields in ([], [b"Authorization: Bearer short"],
                           [AUTH[:-1] + b"0"], [b"X-Authorization: Bearer " + TOKEN]):
                headers, _ = self.exchange(request(route + b" HTTP/1.1", HOST, *fields), 401)
                self.assertIn(b"WWW-Authenticate: Bearer", headers)
        self.exchange(request(b"GET /v1/models HTTP/1.1", HOST, AUTH), 200)
        self.exchange(request(b"GET /v1/models HTTP/1.1", HOST, AUTH), 401, "no-token")
        self.exchange(request(CHAT, HOST, AUTH, CT, b"Content-Length: 0"), 400)
        self.exchange(request(b"OPTIONS * HTTP/1.1", HOST), 204)

    def test_content_type(self):
        field = b"Content-Length: " + str(len(MESSAGES)).encode()
        # Auth is checked before Content-Type.
        self.exchange(request(CHAT, HOST, b"Content-Type: text/plain", field, body=MESSAGES), 401)
        for bad_ct in ([], [b"Content-Type: text/plain"],
                       [b"Content-Type: application/x-www-form-urlencoded"],
                       [b"Content-Type: application/json-seq"]):
            self.exchange(request(CHAT, HOST, AUTH, *bad_ct, field, body=MESSAGES), 415)
        self.exchange(request(CHAT, HOST, AUTH, CT, CT, field, body=MESSAGES), 400)
        for ok_ct in (CT, b"Content-Type: APPLICATION/JSON; charset=utf-8",
                      b"content-type: application/json \t; charset=utf-8"):
            self.exchange(request(CHAT, HOST, AUTH, ok_ct, field, body=MESSAGES), 200)

    def test_completions(self):
        for streaming in (False, True):
            body = MESSAGES
            if streaming:
                body = body[:-1] + b',"stream":true}'
            field = b"content-LENGTH: " + str(len(body)).encode()
            headers, reply = self.exchange(request(CHAT, HOST, AUTH, CT, field, body=body), 200)
            if streaming:
                self.assertIn(b"text/event-stream", headers)
                self.assertIn(b"data: [DONE]", reply)
            else:
                self.assertIn("choices", json.loads(reply))

    def test_sandbox(self):
        for route in (b"/apps/demo", b"/preview"):
            headers, _ = self.exchange(request(b"GET " + route + b" HTTP/1.1", HOST, AUTH), 200)
            csp = next(line for line in headers.splitlines()
                       if line.startswith(b"Content-Security-Policy:"))
            self.assertIn(b"sandbox;", csp)
            self.assertIn(b"default-src 'none'", csp)
            self.assertIn(b"form-action 'none'", csp)

    def test_header_syntax(self):
        for fields in ([], [HOST, HOST], [b"Host: unknown.test:8080"],
                       [HOST, AUTH, AUTH], [HOST, b" folded"],
                       [HOST, b"Transfer-Encoding: chunked"],
                       [HOST, b"Content-Length : 0"],
                       [HOST, b"Content-Length: 0", b"content-length: 0"]):
            self.exchange(request(CHAT, *fields), 400)
        for value in (b"", b"-1", b"+1", b"3x", b"1 2", b"0,0"):
            self.exchange(request(CHAT, HOST, AUTH, b"Content-Length: " + value), 400)

    def test_decimal_bounds(self):
        for n in (2**32, 2**63, 2**64 - 1, 2**64, 2**128):
            self.exchange(request(CHAT, HOST, AUTH, b"Content-Length: " + str(n).encode()), 413)
        rng = random.Random(8080)
        for digits in (5, 10, 20, 40, 128):
            for _ in range(4):
                length = str(rng.randrange(10**digits, 10**(digits + 1))).encode()
                self.exchange(request(CHAT, HOST, AUTH, b"Content-Length: " + length), 413)
        # With a fixed-width field, changing the value preserves the header size.
        head = request(CHAT, HOST, AUTH, CT, b"Content-Length: 00000")
        room = 24576 - len(head)
        for delta, status in ((-1, 200), (0, 200), (1, 413)):
            n = room + delta
            wire = head.replace(b"00000", str(n).encode())
            self.exchange(wire + MESSAGES.ljust(min(n, room)), status)

    def test_partial_requests(self):
        self.exchange(request(CHAT, HOST, AUTH, CT, b"Content-Length: 3", body=b"ab"), None)
        self.exchange(request(CHAT, HOST, AUTH, CT, b"Expect: 100-continue", b"Content-Length: 3"), 100)
        self.exchange(request(CHAT, HOST, b"Expect: 100-continue", b"Content-Length: 3"), 401)
        self.exchange(request(CHAT, HOST, AUTH, CT, b"Content-Length: 3")[:-1], None)


    def test_custom_model_name_and_auth(self):
        # Standalone UEFI SNP images (bmnet) register a model name via http_set_model_name
        # and share the same bearer-token authentication gate.
        self.exchange(request(b"GET /v1/models HTTP/1.1", HOST), 401, "model")
        _, body = self.exchange(request(b"GET /v1/models HTTP/1.1", HOST, AUTH), 200, "model")
        self.assertEqual(json.loads(body)["data"][0]["id"], "bmnet-snp-mock")
        field = b"Content-Length: " + str(len(MESSAGES)).encode()
        _, reply = self.exchange(request(CHAT, HOST, AUTH, CT, field, body=MESSAGES), 200, "model")
        self.assertEqual(json.loads(reply)["model"], "bmnet-snp-mock")

    def chat(self, extra, status=200, mode="words"):
        body = b'{"messages":[{"role":"user","content":"hi"}],' + extra + b"}"
        field = b"Content-Length: " + str(len(body)).encode()
        return self.exchange(request(CHAT, HOST, AUTH, CT, field, body=body), status, mode)

    FULL = "Hello world! STOP and more END tail"

    def words(self, extra, stream=False):
        """-> (text, finish_reason, usage or None, raw reply) from the fixed-text engine."""
        if stream:
            extra += b',"stream":true'
        _, reply = self.chat(extra, 200, "words")
        if not stream:
            data = json.loads(reply)
            choice = data["choices"][0]
            return choice["message"]["content"], choice["finish_reason"], data["usage"], reply
        self.assertTrue(reply.endswith(b"data: [DONE]\n\n"))
        text, finish, usage = "", None, None
        for line in reply.decode().split("\n\n"):
            if not line.startswith("data: {"):
                continue
            chunk = json.loads(line[6:])
            usage = chunk.get("usage", usage)
            for choice in chunk["choices"]:
                text += choice["delta"].get("content", "")
                finish = choice["finish_reason"] or finish
        return text, finish, usage, reply

    def test_stop_sequences(self):
        cases = (
            (b'"stop":"STOP"', "Hello world! "),               # split across two pieces
            (b'"stop":["zzz","more"]', "Hello world! STOP and "),
            (b'"stop":"H"', ""),                               # first byte
            (b'"stop":" tail"', "Hello world! STOP and more END"),
            (b'"stop":["world! STOPPED","ld"]', "Hello wor"),  # complete beats a longer partial
            (b'"stop":["o w","o"]', "Hell"),
        )
        for stream in (False, True):
            for extra, want in cases:
                text, finish, _, _ = self.words(extra, stream)
                self.assertEqual((text, finish), (want, "stop"), (extra, stream))
            # nothing matches: all of the text, including a held-back near miss at the end
            for extra in (b'"stop":"xyz"', b'"stop":" tailX"', b'"stop":null', b'"stop":[]',
                          b'"stop":""', b'"stop":["","END tail!"]'):
                text, finish, _, _ = self.words(extra, stream)
                self.assertEqual((text, finish), (self.FULL, "stop"), (extra, stream))
        text, _, usage, _ = self.words(b'"stop":"STOP"')
        self.assertEqual(usage["completion_tokens"], 4)        # ended at the piece that completed it
        for bad in (b'"stop":["a","b","c","d","e"]', b'"stop":"' + b"x" * 64 + b'"',
                    b'"stop":[1]', b'"stop":["ok",null]', b'"stop":123', b'"stop":true'):
            _, reply = self.chat(bad, 400, "words")
            self.assertIn("parameter", json.loads(reply)["error"]["message"], bad)
        text, _, _, _ = self.words(b'"stop":"' + b"x" * 63 + b'"')
        self.assertEqual(text, self.FULL)
        # Escaped supplementary Unicode surrogate pair matches literal UTF-8 stop output
        for stop_expr in (b'"stop":"\\ud83d\\ude00"', b'"stop":"\xf0\x9f\x98\x80"'):
            _, reply = self.chat(stop_expr, 200, "uni")
            data = json.loads(reply)
            self.assertEqual(data["choices"][0]["message"]["content"], "Hi ", stop_expr)
            self.assertEqual(data["choices"][0]["finish_reason"], "stop", stop_expr)
            self.assertEqual(data["usage"]["completion_tokens"], 1, stop_expr)
        # Rejected output batch must discard held stop suffix and stay finish_reason=length
        _, reply = self.chat(b'"stop":"ABC"', 200, "ovstop")
        data = json.loads(reply)
        self.assertEqual(data["choices"][0]["finish_reason"], "length")
        self.assertEqual(len(data["choices"][0]["message"]["content"]), 32767)
        self.assertFalse(data["choices"][0]["message"]["content"].endswith("A"))
        self.assertEqual(data["usage"]["completion_tokens"], 8192)

    def test_stream_usage(self):
        _, _, usage, reply = self.words(b'"stream_options":{"include_usage":true}', stream=True)
        self.assertEqual(usage, {"prompt_tokens": 3, "completion_tokens": 6, "total_tokens": 9})
        self.assertLess(reply.index(b'"finish_reason":"stop"'), reply.index(b'"usage"'))
        for extra in (b'"user":"x"', b'"stream_options":{"include_usage":false}',
                      b'"stream_options":null', b'"stream_options":{}'):
            _, _, usage, reply = self.words(extra, stream=True)
            self.assertIsNone(usage, extra)
            self.assertNotIn(b"usage", reply)
        _, reply = self.chat(b'"stream_options":123', 400, "words")
        self.assertIn("parameter", json.loads(reply)["error"]["message"])

    def test_n_and_developer_role(self):
        for ok in (b'"n":1', b'"n":null', b'"n":1.0', b'"n":1.00'):
            self.assertEqual(self.words(ok)[0], self.FULL)
        for bad in (b'"n":2', b'"n":0', b'"n":16', b'"n":-1', b'"n":1.5', b'"n":"1"', b'"n":false'):
            _, reply = self.chat(bad, 400, "words")
            self.assertIn("parameter", json.loads(reply)["error"]["message"], bad)
        for role, code in ((b"system", 0), (b"developer", 0), (b"user", 1), (b"assistant", 2),
                           (b"developers", 1), (b"sys", 1)):
            body = b'{"messages":[{"role":"' + role + b'","content":"x"},{"role":"user","content":"hi"}]}'
            field = b"Content-Length: " + str(len(body)).encode()
            _, reply = self.exchange(request(CHAT, HOST, AUTH, CT, field, body=body), 200, "role")
            self.assertEqual(json.loads(reply)["choices"][0]["message"]["content"], f"r={code}", role)

    def echoed(self, extra):
        _, reply = self.chat(extra, 200, "q-echo")
        return json.loads(reply)["choices"][0]["message"]["content"]

    def test_sampling_policy(self):
        subprocess.run([BIN, "sampling"], check=True, timeout=2)

    def test_sampling_fields(self):
        unset = "t=4294967295 p=4294967295 k=0 s=0 seed="
        self.assertTrue(self.echoed(b'"user":"x"').startswith(unset))
        self.assertEqual(self.echoed(b'"temperature":0.7,"top_p":0.95,"top_k":40,"seed":42'),
                         "t=700 p=950 k=40 s=1 seed=42")
        self.assertEqual(self.echoed(b'"temperature": 2 , "top_p":1.0,"top_k":1,"seed":0'),
                         "t=2000 p=1000 k=1 s=1 seed=0")
        self.assertEqual(self.echoed(b'"temperature":0,"top_p":0,"top_k":1000'),
                         "t=0 p=0 k=1000 s=0 seed=0")
        self.assertTrue(self.echoed(b'"temperature":0.12345,"seed":null').startswith("t=123 p=4294967295 k=0 s=0"))
        # OpenAI clients may send null for temperature/top_p/top_k or top_k: 0 (all keep defaults)
        self.assertTrue(self.echoed(b'"temperature":null,"top_p":null,"top_k":null,"seed":null').startswith(unset))
        self.assertTrue(self.echoed(b'"temperature":0.7,"temperature":null,"top_k":0').startswith(unset))
        self.assertEqual(self.echoed(b'"seed":-42'),
                         f"t=4294967295 p=4294967295 k=0 s=1 seed={2**64 - 42}")
        for bad in (b'"temperature":2.001', b'"temperature":2.0001', b'"temperature":-0.5',
                    b'"temperature":4294967.296', b'"temperature":"hot"', b'"temperature":1e-1',
                    b'"temperature":nullx', b'"top_p":1.5', b'"top_p":1.0001',
                    b'"top_p":4294967.296', b'"top_p":-1', b'"top_p":null1',
                    b'"top_k":1001', b'"top_k":4294968.296', b'"top_k":2.5',
                    b'"top_k":5.0001', b'"top_k":0.5', b'"top_k":-3', b'"top_k":nullx',
                    b'"seed":"abc"', b'"seed":true', b'"seed":1.5', b'"seed":-'):
            _, reply = self.chat(bad, 400, "q-echo")
            self.assertIn("parameter", json.loads(reply)["error"]["message"], bad)
        # a body without messages is still reported as before
        body = b'{"temperature":0.5}'
        field = b"Content-Length: " + str(len(body)).encode()
        _, reply = self.exchange(request(CHAT, HOST, AUTH, CT, field, body=body), 400, "q-echo")
        self.assertIn("JSON", json.loads(reply)["error"]["message"])

    def test_response_format(self):
        user = {"role": "user", "content": "Reply in JSON."}
        for fmt, flag in (({"type": "json_object"}, 1), ({"type": "text"}, 0), (None, 0), ({}, 0)):
            body = json.dumps({"messages": [user], "response_format": fmt}).encode()
            field = b"Content-Length: " + str(len(body)).encode()
            _, reply = self.exchange(request(CHAT, HOST, AUTH, CT, field, body=body), 200, "j-flag")
            self.assertEqual(json.loads(reply)["choices"][0]["message"]["content"], f"json={flag}", fmt)
        body = json.dumps({"messages": [user]}).encode()
        field = b"Content-Length: " + str(len(body)).encode()
        _, reply = self.exchange(request(CHAT, HOST, AUTH, CT, field, body=body), 200, "j-flag")
        self.assertEqual(json.loads(reply)["choices"][0]["message"]["content"], "json=0")
        for bad in ({"response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": {}}}},
                    {"response_format": {"type": "xml"}},
                    {"response_format": {"type": 1}},
                    {"response_format": "json_object"},
                    {"response_format": 123},
                    {"response_format": []}):
            body = json.dumps({"messages": [user], **bad}).encode()
            field = b"Content-Length: " + str(len(body)).encode()
            _, reply = self.exchange(request(CHAT, HOST, AUTH, CT, field, body=body), 400, "j-flag")
            self.assertIn("parameter", json.loads(reply)["error"]["message"], bad)
        # Backend without LLM_OPS_SET_JSON must reject json_object with 400
        body = json.dumps({"messages": [user], "response_format": {"type": "json_object"}}).encode()
        field = b"Content-Length: " + str(len(body)).encode()
        _, reply = self.exchange(request(CHAT, HOST, AUTH, CT, field, body=body), 400, "q-echo")
        self.assertIn("parameter", json.loads(reply)["error"]["message"])
        # json_object + active tools must return 400; json_object + tool_choice=none is allowed
        body = json.dumps({"messages": [user], "response_format": {"type": "json_object"}, "tools": self.TOOLS}).encode()
        field = b"Content-Length: " + str(len(body)).encode()
        _, reply = self.exchange(request(CHAT, HOST, AUTH, CT, field, body=body), 400, "j-flag")
        self.assertIn("parameter", json.loads(reply)["error"]["message"])
        body = json.dumps({"messages": [user], "response_format": {"type": "json_object"}, "tools": self.TOOLS, "tool_choice": "none"}).encode()
        field = b"Content-Length: " + str(len(body)).encode()
        _, reply = self.exchange(request(CHAT, HOST, AUTH, CT, field, body=body), 200, "j-flag")
        self.assertEqual(json.loads(reply)["choices"][0]["message"]["content"], "json=1")

    TOOLS = [{"type": "function", "function": {
                 "name": "get_weather", "description": "Weather for a \"city\"",
                 "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}},
             {"type": "function", "function": {"name": "now", "parameters": {}}}]

    def post(self, payload, status, mode):
        body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        field = b"Content-Length: " + str(len(body)).encode()
        return self.exchange(request(CHAT, HOST, AUTH, CT, field, body=body), status, mode)[1]

    def rendered(self, payload):
        """-> ([(role, text), ...], tools flag) as the engine is handed them."""
        text = json.loads(self.post(payload, 200, "x-msgs"))["choices"][0]["message"]["content"]
        *msgs, tail = text.split("\x1e")
        return [(int(m[0]), m[2:]) for m in msgs], tail

    def test_tools_go_into_the_system_turn(self):
        user = {"role": "user", "content": "weather?"}
        msgs, flag = self.rendered({"messages": [user], "tools": self.TOOLS})
        self.assertEqual(flag, "tools=1")
        self.assertEqual([m[0] for m in msgs], [0, 1])
        system = msgs[0][1]
        self.assertTrue(system.startswith("# Tools\n\nYou may call one or more functions"))
        block = system[system.index("<tools>\n") + 8:system.rindex("</tools>")]
        self.assertEqual([json.loads(line) for line in block.splitlines()], self.TOOLS)
        self.assertTrue(system.endswith('{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>'))
        self.assertEqual(msgs[1][1], "weather?")
        # the caller's system message stays in front; it need not be listed first in the JSON
        own = {"role": "system", "content": "Be brief."}
        msgs, _ = self.rendered({"tools": self.TOOLS, "messages": [own, user]})
        self.assertEqual(len(msgs), 2)
        self.assertTrue(msgs[0][1].startswith("Be brief.\n\n# Tools\n\n"))
        self.assertIn('"name": "now"', msgs[0][1])
        # no tools in effect
        for extra in ({}, {"tools": []}, {"tools": None}, {"tools": self.TOOLS, "tool_choice": "none"},
                      {"tool_choice": "none", "tools": self.TOOLS}, {"tool_choice": "auto"}):
            msgs, flag = self.rendered({"messages": [own, user], **extra})
            self.assertEqual((msgs, flag), ([(0, "Be brief."), (1, "weather?")], "tools=0"), extra)
        for ok in ("auto", None):
            self.assertEqual(self.rendered({"messages": [user], "tools": self.TOOLS, "tool_choice": ok})[1], "tools=1")
        for bad in ("required", {"type": "function", "function": {"name": "now"}}, 123):
            reply = self.post({"messages": [user], "tools": self.TOOLS, "tool_choice": bad}, 400, "x-msgs")
            self.assertIn("parameter", json.loads(reply)["error"]["message"])
        for bad_tools in (123, {"name": "now"}, True):
            reply = self.post({"messages": [user], "tools": bad_tools}, 400, "x-msgs")
            self.assertIn("parameter", json.loads(reply)["error"]["message"])
        # Empty tools array must not copy a large system message or reject a fitting request
        big_sys = {"role": "system", "content": "s" * 9000}
        msgs, flag = self.rendered({"messages": [big_sys, user], "tools": []})
        self.assertEqual((len(msgs[0][1]), flag), (9000, "tools=0"))

    def test_tool_history_is_rendered_for_the_model(self):
        call = {"id": "call_1", "type": "function",
                "function": {"arguments": '{"city": "Oslo \\"N\\""}', "name": "get_weather"}}
        second = {"id": "call_2", "type": "function", "function": {"name": "now", "arguments": {}}}
        want = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Oslo \\"N\\""}}\n</tool_call>'
        want2 = '<tool_call>\n{"name": "now", "arguments": {}}\n</tool_call>'
        result = {"content": "4 C, rain", "tool_call_id": "call_1", "role": "tool"}
        msgs, _ = self.rendered({"messages": [
            {"role": "user", "content": "weather?"},
            {"content": None, "refusal": None, "role": "assistant", "tool_calls": [call]},
            result,
            {"role": "assistant", "content": "Checking the time.", "tool_calls": [second, call]},
            {"role": "tool", "tool_call_id": "call_2", "content": [{"type": "text", "text": "noon"}]},
            {"role": "assistant", "tool_calls": [{"id": "x", "type": "function", "function": {"name": "now"}}]},
            {"role": "assistant", "content": "plain", "tool_calls": None},
            {"role": "user", "content": "thanks"}]})
        self.assertEqual(msgs, [
            (1, "weather?"),
            (2, want),
            (1, "<tool_response>\n4 C, rain\n</tool_response>"),
            (2, "Checking the time.\n" + want2 + "\n" + want),
            (1, "<tool_response>\nnoon\n</tool_response>"),
            (2, want2),
            (2, "plain"),
            (1, "thanks")])

    def test_tool_text_that_does_not_fit_is_refused(self):
        user = {"role": "user", "content": "x" * 9000}
        big = [{"type": "function", "function": {"name": "f", "description": "d" * 9000}}]
        for payload in ({"messages": [user], "tools": big},
                        {"messages": [user, {"role": "assistant", "tool_calls": [
                            {"function": {"name": "f", "arguments": "a" * 9000}}]}]},
                        {"messages": [{"role": "user", "content": "x" * 16368}]},
                        {"messages": [{"role": "user", "content": [{"type": "text", "text": "x" * 16368}]}]}):
            reply = self.post(payload, 400, "x-msgs")
            self.assertIn("do not fit", json.loads(reply)["error"]["message"])

    def call(self, model_text, stream=False, tools=True):
        payload = {"messages": [{"role": "user", "content": model_text}], "stream": stream}
        if tools:
            payload["tools"] = self.TOOLS
        return self.post(payload, 200, "c-call")

    def test_tool_call_is_returned_to_the_caller(self):
        args = {"city": "Oslo \"N\"", "days": [1, 2], "opts": {"unit": "C"}, "note": "a\nb"}
        made = json.dumps({"name": "get_weather", "arguments": args}, indent=1)
        data = json.loads(self.call(made))
        choice = data["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        self.assertEqual(choice["message"]["content"], "Checking. ")
        (tc,) = choice["message"]["tool_calls"]
        self.assertEqual((tc["type"], tc["function"]["name"]), ("function", "get_weather"))
        self.assertTrue(tc["id"].startswith("call_"))
        self.assertEqual(json.loads(tc["function"]["arguments"]), args)
        self.assertIn("usage", data)

        chunks = [json.loads(part[6:]) for part in self.call(made, stream=True).decode().split("\n\n")
                  if part.startswith("data: {")]
        deltas = [c["choices"][0] for c in chunks]
        self.assertEqual("".join(d["delta"].get("content", "") for d in deltas), "Checking. ")
        (tc,) = [t for d in deltas for t in d["delta"].get("tool_calls", [])]
        self.assertEqual((tc["index"], tc["type"], tc["function"]["name"]), (0, "function", "get_weather"))
        self.assertEqual(json.loads(tc["function"]["arguments"]), args)
        self.assertEqual(deltas[-1], {"index": 0, "delta": {}, "finish_reason": "tool_calls"})

        # arguments left out, and a call cut short after the name
        for made, want in (('{"name": "now"}', {}), ('{"name":"now","arguments":{}', {}),
                           (' {"arguments": {"a": 1}, "name": "now"} ', {"a": 1})):
            tc = json.loads(self.call(made))["choices"][0]["message"]["tool_calls"][0]
            self.assertEqual((tc["function"]["name"], json.loads(tc["function"]["arguments"])), ("now", want), made)

    def test_unreadable_tool_call_comes_back_as_text(self):
        for made in ("get_weather(Oslo)", '{"arguments": {"city": "Oslo"}}', '{"name": 5}',
                     '{"name":"now","arguments":{"a":', "x" * 300):
            for stream in (False, True):
                reply = self.call(made, stream)
                if stream:
                    chunks = [json.loads(p[6:])["choices"][0] for p in reply.decode().split("\n\n")
                              if p.startswith("data: {")]
                    text = "".join(c["delta"].get("content", "") for c in chunks)
                    finish = chunks[-1]["finish_reason"]
                    self.assertNotIn(b"tool_calls", reply)
                else:
                    choice = json.loads(reply)["choices"][0]
                    text, finish = choice["message"]["content"], choice["finish_reason"]
                    self.assertNotIn("tool_calls", choice["message"])
                self.assertEqual((text, finish), ("Checking. " + made, "stop"), (made, stream))

    def test_no_tool_call_without_tools(self):
        choice = json.loads(self.call('{"name": "now"}', tools=False))["choices"][0]
        self.assertEqual((choice["message"]["content"], choice["finish_reason"]), ("Checking. ", "stop"))

    def test_escaped_response_budget(self):
        # 32,600 tabs + "END" (65,203 escaped bytes) fits complete with finish_reason "stop"
        data = json.loads(self.post({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 100}, 200, "z-tabs"))
        choice = data["choices"][0]
        self.assertEqual(choice["finish_reason"], "stop")
        self.assertEqual(choice["message"]["content"], "\t" * 32600 + "END")
        # 32,760 tabs (65,520 escaped bytes) exceeds 64 KiB response buffer -> valid JSON + "length"
        data = json.loads(self.post({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 2000}, 200, "z-tabs"))
        choice = data["choices"][0]
        self.assertEqual(choice["finish_reason"], "length")
        self.assertTrue(len(choice["message"]["content"]) > 32000)

    def test_nonstream_buffer_exhaustion_sets_length_and_stops(self):
        field = b"Content-Length: " + str(len(MESSAGES)).encode()
        _, reply = self.exchange(request(CHAT, HOST, AUTH, CT, field, body=MESSAGES), 200, "buf")
        # Strictly decode as UTF-8: trailing split 0xE2 lead byte must have been trimmed cleanly.
        data = json.loads(reply.decode("utf-8"))
        content = data["choices"][0]["message"]["content"]
        self.assertEqual(data["choices"][0]["finish_reason"], "length")
        self.assertEqual(len(content.encode("utf-8")), 32766)
        self.assertTrue(content.endswith("abcdab"))
        self.assertEqual(data["usage"]["completion_tokens"], 8192)


    def test_screenshot_bmp_formats(self):
        # 2x2 padded (stride=3) framebuffer across all 3 UEFI GOP pixel formats:
        #   s1: BGRX direct copy; s0: RGBX -> BGRX; s2: RGB565 bitmasks -> BGRX.
        expected = {
            "s1": (0x00112233, 0x00445566, 0x00778899, 0x00aabbcc),
            "s0": (0x00112233, 0x00445566, 0x00778899, 0x00aabbcc),
            "s2": (0x00ff0000, 0x0000ff00, 0x000000ff, 0x00ffffff),
        }
        for mode, pixels in expected.items():
            headers, body = self.exchange(
                request(b"GET /screenshot HTTP/1.1", HOST, AUTH), 200, mode
            )
            self.assertIn(b"Content-Type: image/bmp", headers)
            self.assertEqual(len(body), 54 + 16)
            self.assertEqual(body[:2], b"BM")
            self.assertEqual(int.from_bytes(body[18:22], "little"), 2)
            self.assertEqual(int.from_bytes(body[22:26], "little", signed=True), -2)
            self.assertEqual(int.from_bytes(body[30:34], "little"), 0)  # BI_RGB
            got = tuple(
                int.from_bytes(body[54 + i * 4 : 58 + i * 4], "little")
                for i in range(4)
            )
            self.assertEqual(got, pixels, f"mode {mode}")

    def test_malformed_json_skip_returns_400(self):
        # Malformed bodies where json_skip_value meets a delimiter or EOF must
        # fail fast with HTTP 400 rather than looping forever in .cpart_skip.
        cases = (
            b'{"messages":[{"content":[}',
            b'{"messages":[{"content":[   }',
            b'{"messages":[{"content":[}]}}',
            b'{"messages":[{"content":[1,}]}}',
            b'{"messages":[{"content":[{"type":}]}]}',
            b'{"messages":[{"role":"user","content":}]}',
            b'{"messages":[{"role":"user","content":"hi"}],"extra":}',
            b'{"messages":[{"role":"user","content":"hi"}],"stream":}',
            b'{"messages":[{"role":"user","content":"hi"}],"stream_options":{"x":}}',
            b'{"messages":[{"role":"user","content":"hi"}],"extra":"unterminated',
            b'{"messages":[{"role":"user","content":"hi"}],"extra":[1,2',
        )
        for body in cases:
            field = b"Content-Length: " + str(len(body)).encode()
            self.exchange(request(CHAT, HOST, AUTH, CT, field, body=body), 400)
        # Valid non-object items in a multi-part content array still skip cleanly.
        ok_body = b'{"messages":[{"role":"user","content":[{"type":"text","text":"hi"},123,null,"x"]}]}'
        field = b"Content-Length: " + str(len(ok_body)).encode()
        self.exchange(request(CHAT, HOST, AUTH, CT, field, body=ok_body), 200)


if __name__ == "__main__":
    unittest.main()

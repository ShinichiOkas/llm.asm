# Phase 12 · HTTP inference server

A static Linux x86-64 NASM executable serves OpenAI-style text and chat completions over HTTP/1.1. The HTTP process multiplexes TCP connections and two engine pipes with level-triggered epoll. One resident child handles inference, and completed requests enter its queue in arrival order. The included CPU mock runs through the same pipes as an external engine.

## Run

Build on Linux x86-64 with NASM and GNU ld. The executable uses Linux syscalls directly. The test suite additionally uses Python 3.8+, curl and GNU binutils.

```sh
cd 12-http-server
make
./build/asm-llm-server --mock --model mock --template qwen3 --host 127.0.0.1 --port 8080
```

```sh
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"mock","messages":[{"role":"user","content":"Hello"}],"max_tokens":64,"stream":true,"stream_options":{"include_usage":true}}'
```

The mock echoes its input, one UTF-8 **byte** per token. On the chat route this exposes the rendered prompt. Its cached-token count measures the common byte prefix of consecutive prompts. Its throughput measures HTTP and IPC delivery. For generated model text, supply an executable adapter with `--engine /absolute/path/to/adapter --model MODEL`. Phase 07, 08 and 10 executables need an adapter implementing the protocol below.

The default bind address is `127.0.0.1:8080`. Use `--port 0` for a kernel-selected port, printed on stderr. SIGINT and SIGTERM close the engine pipes and reap the child. A child still running after one second is killed and reaped.

## HTTP surface

| Request | Result |
| --- | --- |
| `GET /health` | JSON status |
| `GET /v1/models` | The configured model ID |
| `GET /metrics` | HTTP requests, generated tokens, cached prefix tokens and active inference aborts as Prometheus text counters |
| `POST /v1/completions` | Text choices for a string `prompt` |
| `POST /v1/chat/completions` | Assistant message or streamed deltas for `messages` |

Text requests accept `model`, `max_tokens` (1–2048, default 64), `temperature` (0–2, default 1), `stream`, `stream_options.include_usage`, and `stop` (a string or up to four strings of 1–256 UTF-8 bytes). A supplied model ID must match the server's ID. The server forwards temperature to the adapter. The mock is deterministic.

Chat accepts string content and the `system`, `user` and `assistant` roles. `--template chatml` is the default. `qwen3` adds the empty thinking block for a non-thinking response and handles previous assistant reasoning. `llama3` uses the beginning-of-text token, header delimiters, trimmed message content and end-of-turn tokens. This is a text-only API.

Ordinary responses include token usage and `usage.prompt_tokens_details.cached_tokens`. SSE delivers generated content as each token arrives. It can withhold bytes until a Unicode scalar or a possible stop sequence is resolved. Generation ends with a finish-reason chunk and `data: [DONE]`. With `include_usage`, a usage chunk with empty choices precedes the terminator. [OpenAI chat streaming reference](https://developers.openai.com/api/reference/resources/chat/subresources/completions/streaming-events/)

Request handling supports HTTP/1.1 origin-form targets, persistent connections, ordered pipelining, Content-Length, chunked bodies with extensions and trailers, and 100-continue. Persistent SSE responses use chunked transfer encoding. Socket writes resume at the unsent byte after backpressure. A write-half close still permits a response. The server accepts headers through 8 KiB and decoded request bodies through 64 KiB. JSON parsing validates UTF-8, escapes, surrogate pairs and number grammar, with a limit of 24 nested containers and 8192 value/key nodes. Idle client slots expire after 60 seconds.

### Overload

The server admits 48 connections, including idle keep-alive sockets. Each holds at most one request in the inference queue or engine. When all 48 slots are busy, new connections get HTTP 503 with a JSON error, `Retry-After: 1`, and `Connection: close`. The server rejects these connections before parsing a request, even for `/health`. They do not enter the engine or count toward `http_requests_total`. The retry delay is a hint, not a reservation.

Eight extra sockets can send and drain rejections. After sending the response, the server shuts down its write side and discards up to 81,924 bytes of input to reduce TCP resets. Rejection slots expire on the second one-second clock tick after acceptance or the last successful write. Incoming bytes do not extend that deadline. A late or oversized upload can still see a reset.

When all 56 slots are in use, the server pauses accepts until a slot opens. Existing connections and engine pipes continue to run. New connections wait in the kernel listen queue (requested backlog 48). Clients can time out or fail to connect if that queue fills.

## Engine ABI v1

The server starts one child as `adapter --model MODEL` and inherits the caller's environment. The child reads framed commands on stdin, writes framed replies on stdout, and uses stderr for diagnostics. The wire constants live in [engine_abi.inc](engine_abi.inc). Each frame has a 16-byte little-endian header followed immediately by its payload.

| Offset | Type | Field |
| --- | --- | --- |
| 0 | u32 | Message kind |
| 4 | u32 | Payload size in bytes |
| 8 | u64 | Request ID, copied into the reply |

| Command | Payload | Reply |
| --- | --- | --- |
| `BEGIN` | u32 maximum tokens, IEEE f32 temperature, up to 131072 bytes of rendered UTF-8 | `READY` with u32 prompt tokens and u32 cached tokens |
| `NEXT` | Empty | `TOKEN` with up to 4096 raw bytes from one decoded token, or empty `END` at EOS |
| `CANCEL` | Empty | Empty `ACK` after dropping transient decode state |
| Any command | | Empty `ERROR` ends a failed request |

Read exactly one header and its declared payload, and handle short reads and writes. Only one command is outstanding at a time. An adapter can load its model at startup, tokenize the counted prompt (including embedded NULs) on `BEGIN`, and return the number of prefill tokens it actually skipped. Templates already include their literal control-token spellings. On `NEXT`, sample at the supplied temperature and send the token's raw bytes immediately. The HTTP process owns stop detection, length limits and JSON escaping.

After a disconnect, the server drains an outstanding reply, cancels unfinished inference and waits for the acknowledgement before reusing the engine. `END` and `ERROR` release the request immediately. Backend EOF, an invalid frame or a request-ID mismatch terminates the server with an error. EOF on stdin requests adapter shutdown. The standalone [test adapter](test_adapter.py) exercises the ABI independently of the NASM mock.

## Verification

```sh
make test
```

The suite starts ephemeral loopback servers, checks ELF program headers and undefined symbols, exercises curl and Python clients, and verifies all listeners and child PIDs disappear at teardown. It checks templates, stop sequences across token boundaries, UTF-8 splits, chunked input, keep-alive, pipelining, malformed inputs, cache accounting, 25 sequential completions, 96 mixed concurrent completions with 16 clients, and recovery after a TCP reset. The overload test holds 48 keep-alive connections, checks large and stalled POSTs for 503 and a retry delay, and verifies completion recovery when one slot opens. A gated external adapter withholds its second token until the first has reached the client and a separate health request completes. Other cases cover a 60 KB pipe command, short pipe writes, multi-megabyte output, a stalled reader and backend errors before and after SSE headers.

On 2026-12-01 the CPU-only rig run passed. The server held seven file descriptors before and after stress. Across five 256-byte mock streams, median time to HTTP headers was 0.267 ms, median time to first content was 0.288 ms, and median delivery rate after first content was 52,277 byte tokens/s. The ELF had an RW GNU stack and no interpreter, dynamic segment or undefined symbols.

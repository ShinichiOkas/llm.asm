# Parser fuzzers (`00-engine/baremetal/tests/fuzz`)

Continuous fuzzing for the three parsers that read untrusted bytes off the wire on the
bare-metal `:8080` appliance:

| Harness      | Parser under test                        | Real code assembled            | Entry             |
|--------------|-------------------------------------------|--------------------------------|-------------------|
| `fuzz_http`  | HTTP/1.1 request line + header parser     | `net/http_openai.inc`          | `http_try_handle` |
| `fuzz_json`  | `/v1/chat/completions` JSON body parser   | `net/http_openai.inc`          | `http_parse_chat_json` (via a valid authed POST) |
| `fuzz_dhcp`  | DHCP option (TLV) parser                  | `net/udp_dhcp.inc`             | `net_dhcp_rx`     |

Each shim assembles the **real** engine `.inc` (the same include-and-stub pattern as
`tests/native_http_sec.asm`) and stubs only the NIC / TCP transmit / console / clock. No
parser code is copied, so the harnesses cannot drift from what ships.

## Oracle

libFuzzer and ASan cannot instrument NASM, so coverage is blind and ASan does not see the
assembly's loads/stores. The real memory-safety oracle is therefore:

- **Over-read** — the input abuts a `PROT_NONE` guard page, so any read past the received
  bytes faults (SIGSEGV) immediately.
- **Over-write** — `fuzz_dhcp` puts a zeroed canary zone after every output buffer and
  checks it is still zero after each parse; `fuzz_http`/`fuzz_json` additionally check the
  chat parser's documented output invariants (`msg_count <= 64`, `max_tokens in [1,4096]`,
  `msg_text` cursor within its 16 KiB buffer).
- **Positive control** — `fuzz_selftest` writes into the guard page and asserts it faults,
  so a silently-disabled guard fails CI before a clean fuzz result is trusted.

## Running

    make fuzz-replay                 # deterministic gate: selftest + replay committed corpus
    make fuzz                        # + short bounded libFuzzer run (FUZZ_SECONDS=30 default)
    make fuzz FUZZ_SECONDS=300       # longer local run

`make fuzz` copies the corpus into `build/` first, so committed seeds stay pristine.
Needs `clang` (libFuzzer) and `nasm`; no model or GPU required. CI runs both targets.

## Corpus & dictionaries

`corpus/<http|json|dhcp>/` hold hand-written seeds covering each parser's branches
(valid/!auth/!host/dup-header/Transfer-Encoding/overflowing Content-Length for HTTP;
nested/escaped/truncated/oversize bodies for JSON; OFFER/ACK/truncated-option/over-long-TLV
for DHCP). `*.dict` give libFuzzer the wire tokens.

## Note for maintainers

`http_parse_chat_json` clamps `max_tokens` to **[1, 4096]** (the code at `http_openai.inc`),
while the comment at `http_openai.inc:628` says "1..2048". The fuzzer asserts the code's
actual bound (4096); the comment looks stale.

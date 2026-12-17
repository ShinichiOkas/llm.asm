# win-server: single-EXE OpenAI-compatible server for Windows x64

`server.c` + `win_bridge.asm` link the unmodified `shared/` engine (assembled
`-f win64 -DBARE_METAL`) into one Windows executable; the `.asmbin` model is
appended to it as a PE overlay and mapped zero-copy at startup.

## Build

Needs WSL2 `Ubuntu` with `nasm` (the engine is assembled there), the Visual
Studio C++ x64 build tools (found with `vswhere`), and the models that
`install.bat` downloads and exports.

```powershell
# Qwen3-0.6B (dense, .asmbin v2)
powershell -ExecutionPolicy Bypass -File win-server\build.ps1
# Qwen3.5-0.8B (hybrid Gated DeltaNet + gated attention, .asmbin v3)
powershell -ExecutionPolicy Bypass -File win-server\build.ps1 -Arch qwen35
```

| `-Arch` | engine defines | base exe (no model) | packed exe (default model) |
|---|---|---|---|
| `qwen3` (default) | `-DBARE_METAL -DFAST_Q8=1 -DQ1_CPU` | `build\llm-serv.exe` | `build\llm-serv-Qwen3-0_6B.exe` (`models\qwen3-0.6b-q8_0.asmbin`) |
| `qwen35` | `-DBARE_METAL -DFAST_Q8=1 -DQWEN35=1` (as `make os-qwen35`) | `build\llm-serv-qwen35.exe` | `build\llm-serv-Qwen3.5-0_8B.exe` (`models\qwen35-0.8b-q8_0-v3.asmbin`) |

Other options: `-Model <.asmbin>`, `-OutName <exe>`, `-BaseOnly`, and
`-Install` (copies the packed exe to `-InstallDir`, else `%AGENT_INSTALL_DIR%`,
else `%USERPROFILE%\.local\bin`).

The `qwen35` build loads `.asmbin` v3 files (Qwen3.5-0.8B, Qwen3.5-2B); the
default build loads the Qwen3 files (v1/v2/v4).

## Run

```powershell
build\llm-serv-Qwen3.5-0_8B.exe --port 8080
```

- `GET /` chat UI, `GET /health`, `GET /v1/models`
- `POST /v1/chat/completions` and `POST /v1/completions` (both with `"stream": true`);
  `tools` / `tool_calls` / `role: "tool"`; `"think": true` turns on reasoning
- options: `-m <model.asmbin>` (external model), `--host`, `--port`, `-t <threads>`
  (default: logical CPUs, at most 16), `-c <ctx>` (default 2048), `--model-name`,
  `--prefill-batch` (qwen3 only), `--no-pretok`, `--log-ids` (prints the prompt and
  generated token ids of each request)

## Qwen3.5 build notes

- Chat template, added tokens and tool calls follow the model's
  `chat_template.jinja`: tools are listed as JSON in the system turn, calls are
  `<tool_call><function=NAME><parameter=KEY>value</parameter></function></tool_call>`
  and come back as OpenAI `tool_calls` (argument types from the request's
  tool schema).
- The prompt is prefilled one token at a time (the engine has no batched
  prefill for the recurrent DeltaNet layers): prefill runs at about the decode
  speed.
- The DeltaNet state cannot be rewound, so a request reuses the previous one's
  state only when the whole previous sequence (prompt + generated tokens) is a
  prefix of its prompt; any other request starts again at position 0.

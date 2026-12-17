# Security Policy

## Private Disclosure

Use GitHub's **Report a vulnerability** form to contact the maintainers privately. Include the affected commit, component, hardware or VM configuration, the behavior you observed, and the impact. Redact bearer tokens, private prompts, and identifying details from logs. Keep sensitive details in the private advisory while the maintainers investigate:

https://github.com/alesha-pro/llm.asm/security/advisories/new

## Scope

Report security issues in code maintained in this repository, including the boot loaders, bare-metal kernels, network services, model and firmware parsers, and build tooling. Identify the revision you tested. The current development branch is the reference for fixes. For an issue in vendor firmware, include the firmware version and identify any effect on this project's integration.

## Bare-Metal `00-engine` Trust Boundary

The keyboard and COM1 console have administrator authority. Anyone with access to the serial console, its logs, the hypervisor, or the boot media is inside that boundary. The kernel, NIC driver, GPU driver, and inference engine share a privileged address space.

The Intel NIC serves plaintext HTTP on TCP port `8080`. Use an isolated, trusted LAN or protect the network path with an authenticated encrypted tunnel. Someone who can observe the traffic can replay a bearer token until reboot. Use the appliance's IPv4 address and port in the HTTP `Host` field. The console prints a fresh 128-bit token at network startup and on `/net`. If hardware randomness is unavailable, protected routes reject every credential.

| Route | Access |
| --- | --- |
| `GET /`, `GET /index.html` | Built-in chat client. Enter the token only on this page. It stays in the open page's memory. |
| `GET /health`, `OPTIONS` | Public liveness JSON or an empty options response. |
| `GET /v1/models`, `POST /v1/chat/completions` | Require `Authorization: Bearer <token>`. `POST /v1/chat/completions` also requires `Content-Type: application/json`. Cross-origin CORS headers are omitted by default (`NASMFLAGS=-DCORS_ALLOW_ANY` enables wildcard CORS opt-in while keeping bearer auth required). An authenticated chat request consumes inference time and resets the shared conversation cache. |
| `GET /apps/<name>`, `GET /preview` | Require the same header. Writable HTML is served with a sandbox and a policy that blocks scripts, network resources, and form submission. |

Remote inference starts with tools disabled. At the local console, `/httptools on` allows remote requests to use the current `/tools` setting. Requests with a custom system message always run with tools disabled. Use `/httptools off` to withdraw permission. `/reset` also clears the remote permission. Enabling it grants every token holder access to the same model-driven tools, including changes to RAM applications and the editable web preview.

These controls apply to the bare-metal listener. The separate Linux executables and other phases have their own runtime boundaries.

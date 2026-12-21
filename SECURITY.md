# Security Policy

## Supported Versions

Security fixes are applied to the latest release on the `main` branch (`0.2.x`).

| Version | Supported |
| :--- | :--- |
| `0.2.x` | Yes |
| `< 0.2.0` | No |

## Reporting a Vulnerability

Please report security vulnerabilities privately rather than opening a public issue:

- Use GitHub Private Vulnerability Reporting at `https://github.com/zuhalsicim/sciml-precision-audit/security/advisories/new`, or
- Email `sicimzuhal@gmail.com` with reproduction steps, affected versions, and impact details.

You can expect an acknowledgment within 72 hours and a coordinated fix or mitigation update once verified.

## Scope Notes

- `audit_json_file` parses untrusted JSON inputs with the Python standard library `json` module and rejects non-finite numbers and malformed structures without executing arbitrary code.
- Live Hugging Face presets (`--preset esm2-8m`) download model weights from Hugging Face Hub only when explicitly invoked by the caller.

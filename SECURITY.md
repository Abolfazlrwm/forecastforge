# Security Policy

## Supported Versions

ForecastForge is currently in a **beta** phase (see the status
warning in `README.md`). Fixes, including security fixes, land on
`main`, and the latest tagged release is the best-effort supported
version. Because the project has not reached 1.0 yet, no release is
promised long-term support; older tags will generally not receive
backports.

| Version | Supported |
| ------- | --------- |
| latest tagged release | :white_check_mark: (best effort) |
| older releases | :x: (upgrade to the latest tag) |

## Reporting a Vulnerability

**Please do not report security vulnerabilities through public GitHub
issues.**

If you believe you have found a security vulnerability in ForecastForge,
please report it privately through GitHub's **Private Vulnerability
Reporting**, which is enabled for this repository:

1. **GitHub Security Advisories (preferred):** Use the
   ["Report a vulnerability"](https://github.com/Abolfazlrwm/forecastforge/security/advisories/new)
   feature under this repository's Security tab. This creates a private
   advisory visible only to maintainers until it is resolved.

Please include, where applicable:

- A description of the vulnerability and its potential impact.
- Steps to reproduce, or a proof-of-concept.
- The affected version, commit, or branch.
- Any known mitigations.

### What to Expect

- **Acknowledgment:** We aim to acknowledge receipt of a vulnerability
  report within **5 business days**.
- **Assessment:** We will investigate and aim to provide an initial
  assessment (severity, affected components) within **10 business
  days** of acknowledgment.
- **Resolution:** Timelines for a fix depend on severity and complexity.
  We will keep the reporter informed of progress and coordinate on an
  appropriate disclosure timeline.
- **Credit:** With the reporter's permission, we are happy to credit
  them in the release notes or a security advisory once the issue is
  resolved.

### Scope

ForecastForge now ships an optional FastAPI/uvicorn HTTP serving API,
including stateless forecasts and opt-in registry-backed serving, plus
container images and monitoring integrations. The API currently has **no
built-in authentication or authorization**: treat every route (including
`/v1/registry`, `/metrics`, and the interactive API docs) as publicly
reachable unless your deployment prevents it. Do not expose the service
directly to untrusted networks. Within that boundary the API bounds
what a single request can cost — a request-body size limit enforced
before parsing, history-length and horizon caps, and an allowlist with
bounds for caller-supplied `model_params` (LightGBM's native
`extra_params` are never accepted over HTTP) — but these are not a
substitute for authentication or rate limiting. Put it behind an authenticated gateway or
reverse proxy, terminate TLS there, apply request/time limits, and restrict
access to operational endpoints.

The serving API can optionally write complete submitted time-series
histories to a JSONL request log
(`FORECASTFORGE_SERVING_REQUEST_LOG`); those records may contain sensitive
business data and need access controls, retention limits, and protected
backups. Registry roots and run stores contain model artifacts and
provenance metadata and should be treated as trusted, operator-managed
filesystem inputs. Do not let untrusted users write to those locations.

The optional `[data]` extra includes a Yahoo Finance connector that makes
outbound requests to a third-party market-data provider. The project also
ships Docker build/release workflows, dependency automation, and OIDC-based
PyPI publishing, so supply-chain concerns in dependencies, GitHub Actions,
container images, and release configuration are in scope.

Please include the affected route or component, deployment configuration,
version/commit, and a minimal reproduction where possible. Reports about
authentication boundaries, data exposure, artifact integrity, dependency
supply chain, and CI/CD security are welcome.

Thank you for helping keep ForecastForge and its users safe.

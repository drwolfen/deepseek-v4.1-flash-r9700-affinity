# Security Policy

## Supported Versions

| Version / Branch | Supported |
|---|---|
| `main` / `v6.10.0` (Latest Release) | Yes |
| `< v6.10.0` | No |

## Reporting a Vulnerability

Please report security vulnerabilities privately through GitHub's **Private Vulnerability Reporting** page:

- https://github.com/drwolfen/deepseek-v4.1-flash-r9700-affinity/security/advisories/new

**Do not** open public GitHub issues for undisclosed vulnerabilities.

## Scope

- **In scope:** Rust host engine (`crates/`), HIP C ABI (`aff_gpu_capi`), C++/HIP kernels (`src/`), HTTP/OpenAI server endpoints, container build (`Dockerfile`), and deployment scripts (`deploy/`).
- **Out of scope:** Upstream model weights, prompt outputs from uncensored checkpoints, and base AMD ROCm/amdgpu kernel drivers (report those upstream).

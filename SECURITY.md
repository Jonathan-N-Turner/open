# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :---: |
| `1.3.x` (`main`) | Yes |

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities.

Instead, report vulnerabilities privately through GitHub's **Security Advisories** tab for this repository (`Security -> Advisories -> Report a vulnerability`).

### In-Scope Core Security Issues

- Bypassing authority separation (allowing lower-rank or unverified `AntidoteRecord`s to weaken higher-rank `ScarRecord`s)
- Bypassing namespace or bucket isolation in `score_buckets` or `DerivedVectorStore`
- Tampering with `HandoffLog` entries without failing `verify_integrity()`
- Unsafe deserialization, path traversal, or arbitrary code execution in core modules

We aim to acknowledge reports within 72 hours and publish a fix and advisory once verified.

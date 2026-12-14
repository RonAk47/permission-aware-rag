# Engineering Security Standards

Confidential. Owner: Security Engineering. For engineers, legal counsel and the executive team.

## 1. Authentication

Multi-factor authentication is required for all production systems and for the source code organisation. Shared accounts are not allowed.

## 2. Secrets Management

Store all secrets in the company vault. Service credentials are rotated automatically every 90 days. A secret found in source code is treated as leaked and must be rotated within 24 hours.

## 3. Encryption

Data in transit must use TLS 1.2 or later. Customer data at rest is encrypted with AES-256, with keys managed by the cloud key management service.

## 4. Vulnerability Management

| Severity | Fix deadline |
|---|---|
| Critical | 7 days |
| High | 30 days |
| Medium | 90 days |
| Low | Next planned release |

## 5. Penetration Testing

An external firm performs a penetration test every year, and after any major architecture change.

# Incident Response Runbook

Confidential. Owner: Site Reliability Engineering. For engineers and the executive team.

## 1. Severity Levels

| Severity | Definition | Acknowledge within | Status update every |
|---|---|---|---|
| SEV1 | Full outage or data loss for many customers | 5 minutes | 30 minutes |
| SEV2 | Major feature degraded for many customers | 15 minutes | 60 minutes |
| SEV3 | Minor issue with a workaround | 4 hours | 1 business day |

## 2. Roles

### 2.1 Incident Commander

The incident commander owns the incident from declaration to resolution. They coordinate responders and make the final call on mitigation. The on-call engineer is the incident commander until they hand over.

### 2.2 Communications Lead

The communications lead posts status updates to the status page and to the incident channel at the interval set by the severity level.

### 2.3 Scribe

The scribe keeps a timeline of decisions and actions for the postmortem.

## 3. Response Steps

### 3.1 Detect and Declare

Declare an incident in the incident channel with the command /incident declare, choosing a severity. When in doubt, choose the higher severity.

### 3.2 Triage

Find what changed. Check recent deployments, feature flags and dependency status first.

### 3.3 Mitigate

Restore service before finding the root cause. Rolling back the last deployment is the default first mitigation.

### 3.4 Resolve

Close the incident when customer impact has ended and monitoring has been normal for 30 minutes.

## 4. Postmortems

Every SEV1 and SEV2 incident needs a blameless postmortem within 5 business days. Action items are tracked to completion in the engineering backlog.

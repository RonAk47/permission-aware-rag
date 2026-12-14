# Code Review Guidelines

Owner: Engineering Practices group.

## 1. Why We Review

Code review catches bugs, spreads knowledge and keeps the codebase consistent.

## 2. Rules

### 2.1 Approvals

Every pull request needs one approval. Changes to payment, authentication or permission code need two approvals, one of them from the owning team.

### 2.2 Size

Keep pull requests under 400 changed lines. Split larger changes into a series of smaller pull requests.

### 2.3 Tests

New behaviour needs tests. Bug fixes need a test that fails without the fix.

## 3. Reviewer Expectations

Respond to a review request within 1 business day. Comment on the code, not the person. Mark optional suggestions as "nit".

## 4. Author Expectations

Write a description explaining what changed and why. Respond to every comment before merging.

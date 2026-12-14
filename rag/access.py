"""Access rules from access_rules.yaml: default-deny plus retrieval filters.

A doc with no rule is visible to executives only and flagged for audit.
Unknown roles raise instead of silently matching nothing.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .models import DEFAULT_DENY_ROLES, DEPARTMENTS, ROLES, DocMeta, role_key

log = logging.getLogger(__name__)

# doc_id prefix -> department, used only when a document has no rule.
_PREFIX_DEPT = {"fin_": "finance", "hr_": "hr", "eng_": "engineering",
                "legal_": "legal", "exec_": "executive"}


class AccessRulesError(ValueError):
    """The rules file is missing, malformed or uses an unknown vocabulary value."""


def check_role(role: str) -> str:
    """Return `role` if it is a known role, else raise ValueError (never echoes doc content)."""
    if role not in ROLES:
        raise ValueError(f"unknown role {role!r}; expected one of {', '.join(ROLES)}")
    return role


def build_filter(role: str) -> dict[str, bool]:
    """Chroma `where` filter that keeps only chunks the role may see."""
    return {role_key(check_role(role)): True}


def infer_department(doc_id: str, folder: str = "") -> str:
    """Department from the parent folder, else the doc_id prefix, else 'executive' (most locked-down)."""
    if folder in DEPARTMENTS:
        return folder
    for prefix, dept in _PREFIX_DEPT.items():
        if doc_id.startswith(prefix):
            return dept
    return "executive"


@dataclass
class AccessRules:
    """Parsed rules, keyed by doc_id."""

    rules: dict[str, dict[str, Any]] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> AccessRules:
        try:
            raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as exc:
            raise AccessRulesError(f"cannot read access rules at {path}: {exc}") from exc
        if not isinstance(raw, dict) or not isinstance(raw.get("documents"), dict):
            raise AccessRulesError("access rules must be a mapping with a 'documents' mapping")
        rules: dict[str, dict[str, Any]] = {}
        for doc_id, rule in raw["documents"].items():
            if not isinstance(rule, dict):
                raise AccessRulesError(f"rule for {doc_id!r} must be a mapping")
            roles = rule.get("allowed_roles") or []
            unknown = [r for r in roles if r not in ROLES]
            if not roles or unknown:
                raise AccessRulesError(f"rule for {doc_id!r} has empty or unknown roles: {unknown}")
            rules[str(doc_id)] = rule
        return cls(rules)

    def has_rule(self, doc_id: str) -> bool:
        return doc_id in self.rules

    def allowed_roles(self, doc_id: str) -> list[str]:
        rule = self.rules.get(doc_id)
        return list(rule["allowed_roles"]) if rule else list(DEFAULT_DENY_ROLES)

    def can_see(self, role: str, doc_id: str) -> bool:
        return check_role(role) in self.allowed_roles(doc_id)

    def meta_for(self, doc_id: str, *, doc_type: str, source_path: str,
                 folder: str = "", fallback_title: str = "") -> DocMeta:
        """DocMeta from the rule, or a default-deny DocMeta when there is none."""
        rule = self.rules.get(doc_id)
        if rule is None:
            log.warning("no access rule for %s: default-deny (visible to %s only)",
                        doc_id, ", ".join(DEFAULT_DENY_ROLES))
            return DocMeta(
                doc_id=doc_id,
                title=fallback_title or doc_id,
                department=infer_department(doc_id, folder),
                sensitivity="restricted",
                allowed_roles=list(DEFAULT_DENY_ROLES),
                doc_type=doc_type,
                source_path=source_path,
                access_rule_declared=False,
            )
        return DocMeta(
            doc_id=doc_id,
            title=str(rule.get("title") or fallback_title or doc_id),
            department=str(rule.get("department") or infer_department(doc_id, folder)),
            sensitivity=str(rule.get("sensitivity", "restricted")),
            allowed_roles=list(rule["allowed_roles"]),
            doc_type=doc_type,
            source_path=source_path,
            owner=str(rule.get("owner", "")),
            last_updated=str(rule.get("last_updated", "")),
            access_rule_declared=True,
        )

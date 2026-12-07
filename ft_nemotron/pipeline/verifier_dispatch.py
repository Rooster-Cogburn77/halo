"""Unified verifier dispatcher supporting nemotron_code_patch_v1 and legacy workflow items."""

from __future__ import annotations

import difflib
from typing import Any


def verify_completion(item: dict[str, Any], content: str) -> Any:
    if item.get("verifier_mode") == "code_patch":
        from code_patch_verifier import verify_completion as _vc
        return _vc(item, content)
    from workflow_verifier import verify_completion as _wv
    return _wv(item, content)


def count_changed_lines(old_src: str, new_src: str) -> int:
    """Count exact inserted/deleted lines via stdlib difflib.unified_diff(..., n=0)."""
    diff = difflib.unified_diff(old_src.splitlines(), new_src.splitlines(), lineterm="", n=0)
    changed = 0
    for ln in diff:
        if ln.startswith(("+++", "---", "@@")):
            continue
        if ln.startswith(("+", "-")):
            changed += 1
    return changed


def tie_break_primary_metric(item: dict[str, Any], content: str) -> int:
    """Primary tie-breaker for BoN winners: minimal unified-diff line delta (code_patch) or call count (legacy)."""
    if item.get("verifier_mode") == "code_patch":
        from code_patch_verifier import extract_patch_envelope
        files, _ = extract_patch_envelope(content, editable_files=item.get("editable_files"))
        if not files:
            return 10**9
        repo = item.get("repo_files") or {}
        return sum(count_changed_lines(repo.get(p, ""), new_src) for p, new_src in files.items())
    from workflow_verifier import extract_json_envelope
    env, _ = extract_json_envelope(content)
    return len(env["calls"]) if env else 999

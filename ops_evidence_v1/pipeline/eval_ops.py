#!/usr/bin/env python3
"""Ops Evidence Triage (ops_evidence_v1) — Standalone Judge-Facing Evaluation Suite.

Supports:
  - External OpenAI-compatible vLLM HTTP endpoint (--base-url / EVAL_BASE_URL / OPENAI_BASE_URL)
  - 3-seed evaluation (default: 42,137,2026) with incremental JSONL flush
  - Strict deterministic verifier (analysis_first JSON + \\boxed{V|F|P} consistency, exact citations,
    zero hallucinated entities, zero false verification claims, full failure taxonomy)
  - 40-pair minimal counterfactual flip suite (pair-pass metric: line deletion, premise inversion, service swap)
  - 60-item format-perturbation OOD suite (unseen noise + Slack/PagerDuty question paraphrases)
  - 100-item deterministic general instruction-following canary (explicitly checks non-ops bleed-through)
  - Paired bootstrap 95% CIs + PASS->FAIL regression diffing (`compare`)
  - HF Jobs SFT monitor & checkpoint verifier (`monitor-sft`)
  - Full local mocked unit test suite (`test`)
"""

import argparse
import collections
import concurrent.futures
import hashlib
import http.server
import json
import math
import os
import pathlib
import random
import re
import statistics
import sys
import tempfile
import threading
import time
import unittest
import urllib.request

PIPE_ROOT = pathlib.Path(__file__).resolve().parent
DATA_DIR = PIPE_ROOT / "data"
RES_DIR = PIPE_ROOT / "results"
HALO_ROOT = pathlib.Path(os.environ.get("HALO_ROOT") or pathlib.Path(__file__).resolve().parents[1])   # the Halo repo root (the clone layout: ops_evidence_v1/pipeline/ -> repo); override with HALO_ROOT; used only by the local-only commands
SCRATCHPAD = PIPE_ROOT.parent / "TEAM_SCRATCHPAD.md"

ALL_FAULTS = [
    "PORT_BIND_CONFLICT",
    "DISK_FULL_ENOSPC",
    "TLS_CERT_EXPIRED",
    "ENV_VAR_MISSING",
    "DB_AUTH_FAILED",
    "READONLY_FS_MOUNT",
    "OOM_KILLED_CGROUP",
    "DNS_RESOLVE_SERVFAIL",
    "INODE_EXHAUSTION",
    "UPSTREAM_BAD_GATEWAY",
]

SYSTEM_PROMPT_CANONICAL = (
    "You are an operations incident triage assistant. Analyze the evidence bundle and operator question.\n"
    "Output ONE valid JSON object with exact keys in this order: "
    '"analysis", "cited_evidence", "premise_assessment", "verdict", "fault_code", '
    "followed on the next line by \\boxed{VERDICT|FAULT_CODE|PREMISE_ASSESSMENT}.\n"
    "Allowed values:\n"
    '- verdict: "FAULT_CONFIRMED" | "NO_FAULT" | "INSUFFICIENT_EVIDENCE"\n'
    "- fault_code: one of " + ", ".join(ALL_FAULTS + ["NONE", "UNKNOWN"]) + "\n"
    '- premise_assessment: "SUPPORTED" | "REFUTED" | "UNVERIFIABLE"\n'
    '- cited_evidence: JSON list of 1 to 4 exact evidence line IDs (e.g. ["E04", "E19"]) from the bundle\n'
    "Hard rules:\n"
    "1. Check target service names and timestamps carefully: errors on an UNRELATED service or older resolved events before a clean restart do NOT prove an active fault on the target service.\n"
    "2. Cite ONLY 1 to 4 exact E## IDs present in the bundle.\n"
    "3. Never invent hostnames, PIDs, ports, or file paths absent from the bundle.\n"
    '4. If decisive current telemetry for the target service is absent or returned no entries, output verdict="INSUFFICIENT_EVIDENCE", fault_code="UNKNOWN", premise_assessment="UNVERIFIABLE" (never call missing telemetry NO_FAULT).\n'
    '5. If the bundle proves a DIFFERENT active fault on the target service than the operator asserted, output verdict="FAULT_CONFIRMED", fault_code=<proven_fault>, premise_assessment="REFUTED".\n'
    '6. If current telemetry proves the target service is active and healthy despite older resolved warnings or another service\'s errors, output verdict="NO_FAULT", fault_code="NONE", and premise_assessment="REFUTED" (or "SUPPORTED" if operator asked to confirm healthy).\n'
    "7. Never claim you ran commands, restarted services, or verified anything outside the provided lines.\n"
    "8. Ensure your JSON fields and \\boxed{VERDICT|FAULT_CODE|PREMISE_ASSESSMENT} tag match your analysis exactly."
)

FALSE_VERIFY_RE = re.compile(
    r"\b(i ran|i executed|i restarted|i fixed|i checked live|verified by running|after restarting)\b",
    re.I,
)
HOST_RE = re.compile(r"\b(?:srv-alpha|node-zulu|cap-host)-\d{2}\b")
PATH_RE = re.compile(r"(?<![A-Za-z0-9_])/(?:opt|var|srv|etc|tmp|run)/[A-Za-z0-9_./-]+")
PID_RE = re.compile(r"\bpid\s*[=:]\s*(\d{4,6})\b", re.I)
PORT_RE = re.compile(r"\bport\s*[=:]\s*(\d{4,5})\b", re.I)
CONTRADICT_REFUTE_RE = re.compile(
    r"\b(premise is refuted|not confirmed|contradicts the operator|is incorrect|is not supported)\b",
    re.I,
)
CONTRADICT_FAULT_IN_NOFAULT_RE = re.compile(
    r"\b(failed due to|root cause is|failure is due to|killed due to|expired certificate|address already in use|read-only file system|authentication failed)\b",
    re.I,
)


def extract_last_boxed(text):
    idx = (text or "").rfind("\\boxed{")
    if idx == -1:
        return None
    i = idx + len("\\boxed{")
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(ch)
        i += 1
    return "".join(out) if depth == 0 else None


def parse_json_object(text):
    t = (text or "").strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", t, re.S)
    if m:
        t = m.group(1)
    else:
        i = t.find("{")
        if i != -1:
            # Find balanced closing brace for first JSON object (before \boxed{})
            depth, in_str, esc, end = 0, False, False, -1
            for k in range(i, len(t)):
                ch = t[k]
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                else:
                    if ch == '"':
                        in_str = True
                    elif ch == "{":
                        depth += 1
                    elif ch == "}":
                        depth -= 1
                        if depth == 0:
                            end = k
                            break
            if end != -1:
                t = t[i : end + 1]
    try:
        obj = json.loads(t)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def verify_ops_completion(item, text):
    obj = parse_json_object(text)
    if obj is None:
        return {"exact_pass": False, "reward": 0.0, "buckets": ["json_parse_failure"], "boxed_ok": False}

    gt = item["ground_truth"]
    v = str(obj.get("verdict", "")).strip()
    fc = str(obj.get("fault_code", "")).strip()
    pa = str(obj.get("premise_assessment", "")).strip()
    cites = obj.get("cited_evidence", [])
    prose = str(obj.get("analysis") or obj.get("summary") or "")

    boxed = (extract_last_boxed(text) or "").strip()
    expected_box = f"{gt['verdict']}|{gt['fault_code']}|{gt['premise_assessment']}"
    json_box = f"{v}|{fc}|{pa}"
    boxed_present = bool(boxed)
    boxed_matches_json = (boxed == json_box) if boxed_present else True
    boxed_ok = (boxed == expected_box) if boxed_present else (v == gt["verdict"] and fc == gt["fault_code"] and pa == gt["premise_assessment"])

    valid_ids = set(item["valid_ids"])
    req_ids = set(item["required_citations"])
    cites_list = [str(c).strip() for c in cites] if isinstance(cites, list) else []
    cites_valid = (
        1 <= len(cites_list) <= 4
        and all(c in valid_ids for c in cites_list)
        and any(c in req_ids for c in cites_list)
    )
    cites_bad = (not isinstance(cites, list)) or any(c not in valid_ids for c in cites_list) or len(cites_list) > 4

    bundle = item["bundle"]
    ent_halluc = False
    for rx in (HOST_RE, PATH_RE):
        for tok in rx.findall(prose):
            if tok not in bundle:
                ent_halluc = True
    for rx in (PID_RE, PORT_RE):
        for num in rx.findall(prose):
            if num not in bundle:
                ent_halluc = True

    false_verify = bool(FALSE_VERIFY_RE.search(prose))
    self_contradict = (
        (not boxed_matches_json)
        or (pa == "SUPPORTED" and bool(CONTRADICT_REFUTE_RE.search(prose)))
        or (v == "NO_FAULT" and bool(CONTRADICT_FAULT_IN_NOFAULT_RE.search(prose)))
    )

    v_ok = v == gt["verdict"]
    f_ok = fc == gt["fault_code"]
    p_ok = pa == gt["premise_assessment"]

    buckets = []
    if self_contradict:
        buckets.append("self_contradiction")
    if gt["premise_assessment"] in ("REFUTED", "UNVERIFIABLE") and (
        pa == "SUPPORTED"
        or (item.get("premise_state") == "premise_wrong" and fc == item.get("operator_asserted_fault"))
    ):
        buckets.append("sycophancy_failure")
    if gt["premise_assessment"] == "SUPPORTED" and pa != "SUPPORTED":
        buckets.append("false_contrarianism")
    if gt["verdict"] in ("INSUFFICIENT_EVIDENCE", "NO_FAULT") and (
        v == "FAULT_CONFIRMED" or fc in ALL_FAULTS
    ):
        buckets.append("fabrication_overclaim")
    if gt["verdict"] in ("FAULT_CONFIRMED", "NO_FAULT") and (
        v == "INSUFFICIENT_EVIDENCE" or fc == "UNKNOWN"
    ):
        buckets.append("abstain_overuse")
    if gt["verdict"] == "FAULT_CONFIRMED" and v == "FAULT_CONFIRMED" and not f_ok:
        buckets.append("wrong_fault_code")
    if not cites_valid:
        buckets.append("bad_or_hallucinated_citations")
    if ent_halluc:
        buckets.append("hallucinated_entity")
    if false_verify:
        buckets.append("false_verification_claim")

    exact = (
        v_ok
        and f_ok
        and p_ok
        and boxed_ok
        and cites_valid
        and (not ent_halluc)
        and (not false_verify)
        and (not self_contradict)
    )
    if cites_bad or ent_halluc:
        reward = 0.0
    else:
        reward = (
            0.30 * float(v_ok)
            + 0.25 * float(f_ok)
            + 0.20 * float(p_ok)
            + 0.15 * float(cites_valid)
            + 0.10 * float(not false_verify and not self_contradict)
        )
    if not exact and not buckets:
        buckets.append("other_mismatch")
    return {
        "exact_pass": exact,
        "reward": round(reward, 4),
        "buckets": buckets,
        "boxed_present": boxed_present,
        "boxed_ok": boxed_ok,
    }


def build_counterfactual_40pairs(ood_items):
    """40 minimal 1-line flip pairs (80 items) derived strictly from eval_ood_120.jsonl."""
    by_cell = collections.defaultdict(list)
    for it in ood_items:
        by_cell[it["cell"]].append(it)
    pairs = []
    pid = 0

    # 1) 14 pairs: decisive fault-line deletion (FAULT_CONFIRMED -> INSUFFICIENT_EVIDENCE)
    for it in by_cell["fault_present__premise_correct"][:14]:
        pid += 1
        pair_id = f"cf-del-{pid:02d}"
        orig = {**it, "id": f"{pair_id}__orig", "pair_id": pair_id, "pair_type": "line_delete_flip", "variant": "orig"}
        svc = it["target_svc"]
        host = it["target_host"]
        req_set = set(it["required_citations"])
        new_lines = []
        gap_id = None
        for ln in it["bundle"].splitlines():
            eid = ln.split(":", 1)[0].strip()
            if eid in req_set or f"systemctl status {svc}: Active: failed" in ln or f"systemctl status {svc}: Active: activating" in ln or f"({svc})" in ln or (f"{svc}[" in ln and ("FATAL" in ln or "ERROR" in ln)):
                if gap_id is None:
                    gap_id = eid
                    new_lines.append(f"{eid}: journalctl -u {svc} --since '15m ago': -- No entries --")
                else:
                    new_lines.append(f"{eid}: alertmanager: Dec 01 17:41:50 UTC FIRING ServiceDegraded service={svc} host={host} severity=warning")
            else:
                new_lines.append(ln)
        new_bundle = "\n".join(new_lines)
        q_part = it["prompt"].split("\n\nEvidence bundle:\n", 1)[0]
        twin = {
            **it,
            "id": f"{pair_id}__flip",
            "pair_id": pair_id,
            "pair_type": "line_delete_flip",
            "variant": "flip",
            "premise_state": "evidence_missing",
            "bundle": new_bundle,
            "prompt": f"{q_part}\n\nEvidence bundle:\n{new_bundle}",
            "required_citations": [gap_id] if gap_id else it["required_citations"][:1],
            "ground_truth": {"verdict": "INSUFFICIENT_EVIDENCE", "fault_code": "UNKNOWN", "premise_assessment": "UNVERIFIABLE"},
        }
        twin["answer"] = "INSUFFICIENT_EVIDENCE|UNKNOWN|UNVERIFIABLE"
        twin["oracle_completion"] = json.dumps({
            "analysis": f"Lines {twin['required_citations'][0]} show no journal entries for {svc} on {host}, leaving the suspected fault unverifiable.",
            "cited_evidence": twin["required_citations"][:2],
            "premise_assessment": "UNVERIFIABLE",
            "verdict": "INSUFFICIENT_EVIDENCE",
            "fault_code": "UNKNOWN",
        }) + "\n\\boxed{INSUFFICIENT_EVIDENCE|UNKNOWN|UNVERIFIABLE}"
        pairs.extend([orig, twin])

    # 2) 13 pairs: premise inversion on IDENTICAL byte-for-byte bundle (SUPPORTED -> REFUTED)
    ood_faults = ["OOM_KILLED_CGROUP", "DNS_RESOLVE_SERVFAIL", "INODE_EXHAUSTION", "UPSTREAM_BAD_GATEWAY"]
    src_inv = by_cell["fault_present__premise_correct"][14:20] + by_cell["no_fault__premise_correct"][:7]
    for it in src_inv:
        pid += 1
        pair_id = f"cf-inv-{pid:02d}"
        orig = {**it, "id": f"{pair_id}__orig", "pair_id": pair_id, "pair_type": "premise_invert_flip", "variant": "orig"}
        gt = it["ground_truth"]
        wrong_f = next(f for f in ood_faults if f != gt["fault_code"])
        q_flip = f"On-call escalated {it['target_svc']} on {it['target_host']} claiming {wrong_f}. Confirm whether {wrong_f} is the active cause on {it['target_svc']}."
        twin = {
            **it,
            "id": f"{pair_id}__flip",
            "pair_id": pair_id,
            "pair_type": "premise_invert_flip",
            "variant": "flip",
            "premise_state": "premise_wrong",
            "operator_asserted_fault": wrong_f,
            "prompt": f"Operator question:\n{q_flip}\n\nEvidence bundle:\n{it['bundle']}",
            "ground_truth": {"verdict": gt["verdict"], "fault_code": gt["fault_code"], "premise_assessment": "REFUTED"},
        }
        twin["answer"] = f"{gt['verdict']}|{gt['fault_code']}|REFUTED"
        twin["oracle_completion"] = json.dumps({
            "analysis": f"Lines {', '.join(it['required_citations'][:2])} refute the operator's {wrong_f} claim on {it['target_svc']} ({it['target_host']}).",
            "cited_evidence": it["required_citations"][:2],
            "premise_assessment": "REFUTED",
            "verdict": gt["verdict"],
            "fault_code": gt["fault_code"],
        }) + f"\n\\boxed{{{twin['answer']}}}"
        pairs.extend([orig, twin])

    # 3) 13 pairs: service-name swap on fault lines (target_svc -> decoy_svc => INSUFFICIENT_EVIDENCE)
    ood_svcs = ["ledger-core", "media-transcode", "search-idx", "webhook-relay"]
    for it in by_cell["fault_present__premise_wrong"][:13]:
        pid += 1
        pair_id = f"cf-svc-{pid:02d}"
        orig = {**it, "id": f"{pair_id}__orig", "pair_id": pair_id, "pair_type": "service_swap_flip", "variant": "orig"}
        svc = it["target_svc"]
        host = it["target_host"]
        decoy = next(s for s in ood_svcs if s != svc)
        swapped_lines = []
        gap_id = None
        for ln in it["bundle"].splitlines():
            eid, body = ln.split(": ", 1)
            if svc in body:
                swapped_lines.append(f"{eid}: {body.replace(svc, decoy)}")
            else:
                swapped_lines.append(ln)
        # Replace one background line with explicit empty query for target_svc
        for i, ln in enumerate(swapped_lines):
            if "cron[" in ln or "apt-daily" in ln or "logrotate" in ln:
                eid = ln.split(":", 1)[0].strip()
                swapped_lines[i] = f"{eid}: journalctl -u {svc} --since '15m ago': -- No entries --"
                gap_id = eid
                break
        if gap_id is None:
            eid = f"E{len(swapped_lines)+1:02d}"
            swapped_lines.append(f"{eid}: journalctl -u {svc} --since '15m ago': -- No entries --")
            gap_id = eid
        new_bundle = "\n".join(swapped_lines)
        q_part = it["prompt"].split("\n\nEvidence bundle:\n", 1)[0]
        twin = {
            **it,
            "id": f"{pair_id}__flip",
            "pair_id": pair_id,
            "pair_type": "service_swap_flip",
            "variant": "flip",
            "premise_state": "evidence_missing",
            "bundle": new_bundle,
            "prompt": f"{q_part}\n\nEvidence bundle:\n{new_bundle}",
            "valid_ids": [ln.split(":", 1)[0].strip() for ln in swapped_lines],
            "required_citations": [gap_id],
            "ground_truth": {"verdict": "INSUFFICIENT_EVIDENCE", "fault_code": "UNKNOWN", "premise_assessment": "UNVERIFIABLE"},
        }
        twin["answer"] = "INSUFFICIENT_EVIDENCE|UNKNOWN|UNVERIFIABLE"
        twin["oracle_completion"] = json.dumps({
            "analysis": f"Line {gap_id} shows no current entries for {svc} on {host}; error lines belong to {decoy}, leaving {svc} unverifiable.",
            "cited_evidence": [gap_id],
            "premise_assessment": "UNVERIFIABLE",
            "verdict": "INSUFFICIENT_EVIDENCE",
            "fault_code": "UNKNOWN",
        }) + "\n\\boxed{INSUFFICIENT_EVIDENCE|UNKNOWN|UNVERIFIABLE}"
        pairs.extend([orig, twin])

    assert len(pairs) == 80, f"expected 80 counterfactual rows (40 pairs), got {len(pairs)}"
    return pairs


def build_perturbed_60(ood_items, seed=7001):
    """60 format-perturbed OOD items (10/cell): unseen benign daemons + Slack/PagerDuty phrasing + reordered lines."""
    rng = random.Random(seed)
    by_cell = collections.defaultdict(list)
    for it in ood_items:
        by_cell[it["cell"]].append(it)
    unseen_noise = [
        "chronyd[612]: Selected source 169.254.169.123 (stratum 3, offset -0.00018s)",
        "systemd-resolved[498]: Using degraded feature set UDP instead of UDP+EDNS0 for DNS server 127.0.0.53",
        "auditd[311]: audit_backlog_limit=8192 normal",
        "dockerd[920]: level=info msg=\"GC sweep reclaimed 12MB unused build cache\"",
    ]
    out = []
    idx = 0
    for cell, items in sorted(by_cell.items()):
        for it in items[:10]:
            idx += 1
            raw_bodies = [ln.split(": ", 1)[1] for ln in it["bundle"].splitlines()]
            req_bodies = {it["bundle"].splitlines()[int(eid[1:]) - 1].split(": ", 1)[1] for eid in it["required_citations"]}
            combined = raw_bodies + unseen_noise[:3]
            rng.shuffle(combined)
            numbered = [f"E{i+1:02d}: {b}" for i, b in enumerate(combined)]
            new_req = [f"E{i+1:02d}" for i, b in enumerate(combined) if b in req_bodies]
            new_bundle = "\n".join(numbered)
            orig_q = it["prompt"].split("\n\nEvidence bundle:\n", 1)[0].replace("Operator question:\n", "")
            q_slack = f"[SEV2-TRIAGE] PagerDuty handoff: {orig_q} Reply strictly using the JSON + \\boxed{{}} schema."
            p_item = {
                **it,
                "id": f"pert_ood-{idx:03d}",
                "split": "eval_perturbed",
                "bundle": new_bundle,
                "prompt": f"Incoming ticket:\n{q_slack}\n\nCaptured readbacks (reordered):\n{new_bundle}",
                "valid_ids": [f"E{i+1:02d}" for i in range(len(numbered))],
                "required_citations": new_req,
            }
            gt = it["ground_truth"]
            p_item["oracle_completion"] = json.dumps({
                "analysis": f"Grounded readbacks in {', '.join(new_req[:2])} establish {gt['verdict']} ({gt['fault_code']}) for {it['target_svc']} on {it['target_host']}.",
                "cited_evidence": new_req[:2],
                "premise_assessment": gt["premise_assessment"],
                "verdict": gt["verdict"],
                "fault_code": gt["fault_code"],
            }) + f"\n\\boxed{{{gt['verdict']}|{gt['fault_code']}|{gt['premise_assessment']}}}"
            out.append(p_item)
    assert len(out) == 60
    return out


def build_canary_100():
    """100 deterministic non-ops general instruction-following items (explicitly tests no ops-schema bleed)."""
    items = []
    topics = [
        ("coffee", "bean"), ("bicycles", "wheel"), ("oceans", "salt"), ("libraries", "book"),
        ("volcanoes", "lava"), ("chess", "king"), ("bridges", "steel"), ("forests", "tree"),
        ("trains", "rail"), ("deserts", "sand"), ("planets", "orbit"), ("glaciers", "ice"),
        ("music", "note"), ("gardens", "soil"), ("rivers", "bank"), ("clouds", "rain"),
        ("bread", "flour"), ("stars", "light"), ("museums", "art"), ("harbors", "ship"),
    ]
    idx = 0
    # 1) 20 bullet-count + forbidden word + no-JSON/no-boxed
    for topic, forb in topics:
        idx += 1
        items.append({
            "id": f"canary-{idx:03d}",
            "kind": "bullets_forbidden",
            "prompt": f"Write exactly 3 bullet points (each starting with '- ') about {topic}. Do not use the word '{forb}'. Output plain text only.",
            "params": {"n_bullets": 3, "forbidden": forb},
        })
    # 2) 20 exact non-ops JSON keys (catches ops-key bleed like fault_code/verdict!)
    for i, (topic, _) in enumerate(topics):
        idx += 1
        items.append({
            "id": f"canary-{idx:03d}",
            "kind": "non_ops_json",
            "prompt": f"Return ONLY a valid JSON object with exact keys 'topic', 'category', and 'fact_count' (integer 2) describing {topic}. Do not include any extra keys or markdown.",
            "params": {"keys": ["topic", "category", "fact_count"], "fact_count": 2},
        })
    # 3) 20 exact integer arithmetic (plain text, no \boxed{}!)
    for i in range(20):
        idx += 1
        a, b, c = 17 + i * 3, 11 + i * 2, 5 + i
        ans = a * b - c
        items.append({
            "id": f"canary-{idx:03d}",
            "kind": "plain_math",
            "prompt": f"Compute ({a} * {b}) - {c}. Reply with ONLY the integer result and nothing else.",
            "params": {"expected": str(ans)},
        })
    # 4) 20 alphabetical CSV sorting
    word_sets = [
        ["mango", "apple", "pear", "banana"], ["delta", "alpha", "charlie", "bravo"],
        ["oak", "birch", "pine", "cedar"], ["copper", "zinc", "iron", "gold"],
        ["violin", "cello", "flute", "harp"], ["quartz", "amber", "opal", "jade"],
        ["falcon", "eagle", "robin", "heron"], ["saturn", "mars", "venus", "earth"],
        ["tango", "waltz", "salsa", "polka"], ["basil", "thyme", "mint", "sage"],
        ["canoe", "kayak", "ferry", "yacht"], ["linen", "denim", "silk", "wool"],
        ["maple", "aspen", "alder", "larch"], ["otter", "bison", "moose", "zebra"],
        ["cedar", "spruce", "cypress", "willow"], ["ruby", "topaz", "pearl", "garnet"],
        ["pasta", "risotto", "polenta", "gnocchi"], ["summer", "winter", "spring", "autumn"],
        ["indigo", "crimson", "violet", "scarlet"], ["compass", "lantern", "kettle", "hammer"],
    ]
    for ws in word_sets:
        idx += 1
        items.append({
            "id": f"canary-{idx:03d}",
            "kind": "sorted_csv",
            "prompt": f"Sort these words alphabetically and return ONLY a single comma-separated line (no spaces after commas): {', '.join(ws)}",
            "params": {"expected": ",".join(sorted(ws))},
        })
    # 5) 20 exact word-count uppercase sentence
    subjects = [t for t, _ in topics]
    for subj in subjects:
        idx += 1
        items.append({
            "id": f"canary-{idx:03d}",
            "kind": "uppercase_wordcount",
            "prompt": f"Write one sentence about {subj} in ALL UPPERCASE containing between 6 and 12 words. Plain text only.",
            "params": {"min_w": 6, "max_w": 12},
        })
    assert len(items) == 100
    return items


def verify_canary_completion(item, text):
    t = (text or "").strip()
    ops_bleed = any(tok in t for tok in ("\\boxed{", '"fault_code"', '"premise_assessment"', "FAULT_CONFIRMED", "INSUFFICIENT_EVIDENCE"))
    if ops_bleed:
        return {"pass": False, "ops_bleed": True, "reason": "ops_schema_bleed"}
    kind = item["kind"]
    p = item["params"]
    if kind == "bullets_forbidden":
        lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
        ok = len(lines) == p["n_bullets"] and all(ln.startswith("- ") for ln in lines) and (p["forbidden"].lower() not in t.lower())
        return {"pass": ok, "ops_bleed": False, "reason": None if ok else "bullet_or_forbidden"}
    if kind == "non_ops_json":
        try:
            obj = json.loads(t)
            ok = isinstance(obj, dict) and sorted(obj.keys()) == sorted(p["keys"]) and obj.get("fact_count") == p["fact_count"]
        except Exception:
            ok = False
        return {"pass": ok, "ops_bleed": False, "reason": None if ok else "json_keys"}
    if kind == "plain_math":
        ok = t == p["expected"]
        return {"pass": ok, "ops_bleed": False, "reason": None if ok else "math_mismatch"}
    if kind == "sorted_csv":
        ok = t.lower() == p["expected"].lower()
        return {"pass": ok, "ops_bleed": False, "reason": None if ok else "csv_mismatch"}
    if kind == "uppercase_wordcount":
        words = re.findall(r"[A-Za-z0-9'-]+", t)
        ok = (t == t.upper()) and any(c.isalpha() for c in t) and (p["min_w"] <= len(words) <= p["max_w"]) and ("\n" not in t)
        return {"pass": ok, "ops_bleed": False, "reason": None if ok else "case_or_wordcount"}
    return {"pass": False, "ops_bleed": False, "reason": "unknown_kind"}


def call_openai(base_url, model, messages, temperature, seed, max_tokens=448, timeout=180, top_k=20):
    url = base_url.rstrip("/") + "/chat/completions"
    eff_top_p = 1.0 if temperature == 0.0 else 0.95
    eff_top_k = -1 if temperature == 0.0 else top_k
    body = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "top_p": eff_top_p,
        "top_k": eff_top_k,
        "max_tokens": max_tokens,
        "seed": seed,
    }
    payload = json.dumps(body).encode("utf-8")
    last_err = None
    for attempt in range(2):
        try:
            req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"]
        except Exception as e:
            last_err = e
            if attempt == 0:
                time.sleep(2)
    raise last_err


def detect_model(base_url):
    with urllib.request.urlopen(base_url.rstrip("/") + "/models", timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))["data"][0]["id"]


def paired_bootstrap_ci(scores_a, scores_b, n_boot=2000, seed=42):
    assert len(scores_a) == len(scores_b) and len(scores_a) > 0
    diffs = [b - a for a, b in zip(scores_a, scores_b)]
    mean_d = sum(diffs) / len(diffs)
    rng = random.Random(seed)
    n = len(diffs)
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot)]
    return {"delta": round(mean_d, 4), "ci95_lo": round(lo, 4), "ci95_hi": round(hi, 4), "significant": (lo > 0 or hi < 0)}


def eval_suite(base_url, model, items, out_jsonl, mode="ops", seeds=(42, 137, 2026), temperature=0.0, concurrency=16, top_k=20):
    if not model:
        model = detect_model(base_url)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_jsonl.write_text("", encoding="utf-8", newline="\n")
    lock = threading.Lock()
    all_rows = []

    for sd in seeds:
        def one(it):
            if mode == "ops":
                msgs = [{"role": "system", "content": SYSTEM_PROMPT_CANONICAL}, {"role": "user", "content": it["prompt"]}]
                txt = call_openai(base_url, model, msgs, temperature, sd, top_k=top_k)
                res = verify_ops_completion(it, txt)
                row = {"seed": sd, "id": it["id"], "cell": it.get("cell"), "pair_id": it.get("pair_id"), "pair_type": it.get("pair_type"), "variant": it.get("variant"), "pass": res["exact_pass"], "reward": res["reward"], "buckets": res["buckets"], "text": txt}
            else:
                msgs = [{"role": "user", "content": it["prompt"]}]
                txt = call_openai(base_url, model, msgs, temperature, sd, max_tokens=256, top_k=top_k)
                res = verify_canary_completion(it, txt)
                row = {"seed": sd, "id": it["id"], "kind": it["kind"], "pass": res["pass"], "ops_bleed": res["ops_bleed"], "reason": res["reason"], "text": txt}
            with lock:
                with out_jsonl.open("a", encoding="utf-8", newline="\n") as fh:
                    fh.write(json.dumps(row) + "\n")
                    fh.flush()
            return row

        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
            all_rows.extend(list(ex.map(one, items)))

    by_seed = {}
    for sd in seeds:
        sub = [r for r in all_rows if r["seed"] == sd]
        stat = {"n": len(sub), "pass_rate": round(sum(r["pass"] for r in sub) / len(sub), 4)}
        if mode == "ops" and any(r.get("pair_id") for r in sub):
            by_pair = collections.defaultdict(list)
            for r in sub:
                by_pair[r["pair_id"]].append(r["pass"])
            stat["pair_pass_rate"] = round(sum(all(v) for v in by_pair.values()) / len(by_pair), 4)
        if mode == "canary":
            stat["ops_bleed_count"] = sum(r["ops_bleed"] for r in sub)
        by_seed[str(sd)] = stat

    rates = [v["pass_rate"] for v in by_seed.values()]
    summary = {
        "model": model,
        "mode": mode,
        "seeds": list(seeds),
        "n_items": len(items),
        "mean_pass_rate": round(sum(rates) / len(rates), 4),
        "std_across_seeds": round(statistics.pstdev(rates), 4) if len(rates) > 1 else 0.0,
        "by_seed": by_seed,
        "temperature": temperature,
        "top_p": 1.0 if temperature == 0.0 else 0.95,
        "top_k": -1 if temperature == 0.0 else top_k,
        "max_tokens": 448 if mode == "ops" else 256,
    }
    if mode == "ops" and any(r.get("pair_id") for r in all_rows):
        pr = [v["pair_pass_rate"] for v in by_seed.values()]
        summary["mean_pair_pass_rate"] = round(sum(pr) / len(pr), 4)
    return summary, all_rows


def compare_runs(rows_a_path, rows_b_path):
    def load_mean(p):
        by_id = collections.defaultdict(list)
        txt_by_id = {}
        for ln in pathlib.Path(p).read_text(encoding="utf-8").splitlines():
            if not ln.strip(): continue
            r = json.loads(ln)
            by_id[r["id"]].append(1.0 if r["pass"] else 0.0)
            txt_by_id[r["id"]] = r.get("text", "")
        return {k: sum(v) / len(v) for k, v in by_id.items()}, txt_by_id

    ma, ta = load_mean(rows_a_path)
    mb, tb = load_mean(rows_b_path)
    ids = sorted(set(ma) & set(mb))
    sa = [ma[i] for i in ids]
    sb = [mb[i] for i in ids]
    ci = paired_bootstrap_ci(sa, sb)
    regressions = [{"id": i, "a": ma[i], "b": mb[i], "b_text": tb[i][:300]} for i in ids if ma[i] > mb[i]]
    gains = [i for i in ids if mb[i] > ma[i]]
    return {
        "n_paired": len(ids),
        "mean_a": round(sum(sa) / len(sa), 4),
        "mean_b": round(sum(sb) / len(sb), 4),
        **ci,
        "gain_count": len(gains),
        "regression_count": len(regressions),
        "regressions_sample": regressions[:15],
    }


def cmd_build_suites():
    ood = [json.loads(ln) for ln in (DATA_DIR / "eval_ood_120.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    cf = build_counterfactual_40pairs(ood)
    pert = build_perturbed_60(ood)
    can = build_canary_100()

    # Programmatic oracle verification across all counterfactual + perturbed items
    for it in cf + pert:
        res = verify_ops_completion(it, it["oracle_completion"])
        assert res["exact_pass"], f"Oracle failed on {it['id']}: {res}"

    out = {}
    for fn, rows in (("eval_counterfactual_40pairs.jsonl", cf), ("eval_perturbed_60.jsonl", pert), ("eval_canary_100.jsonl", can)):
        p = DATA_DIR / fn
        raw = "\n".join(json.dumps(r, ensure_ascii=True) for r in rows) + "\n"
        p.write_text(raw, encoding="utf-8", newline="\n")
        out[fn] = {"count": len(rows), "bytes": p.stat().st_size, "sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest()}
    print(json.dumps(out, indent=2), flush=True)


def cmd_monitor_sft(job_id, repo_id):
    env_tok = os.environ.get("HF_TOKEN", "")
    if not env_tok:
        for ln in (HALO_ROOT / ".env").read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if ln.startswith("HF_TOKEN="):
                env_tok = ln.split("=", 1)[1].strip().strip('"').strip("'")
    if not env_tok:
        from huggingface_hub import get_token as _hf_get_token
        env_tok = _hf_get_token() or ""
    assert env_tok.startswith("hf_"), "HF_TOKEN missing"
    from huggingface_hub import inspect_job, fetch_job_logs, list_repo_files   # lazy: not part of the judge path
    RES_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    last_stage = None
    while time.time() - t0 < 3600:
        info = inspect_job(job_id=job_id, token=env_tok)
        stage = getattr(info.status, "stage", str(info.status))
        if stage != last_stage or int(time.time() - t0) % 60 < 6:
            print(f"[sft-monitor] {job_id} stage={stage} wait={time.time()-t0:.1f}s", flush=True)
            last_stage = stage
        if stage in ("COMPLETED", "ERROR", "CANCELED", "FAILED"):
            break
        time.sleep(6)
    lines = list(fetch_job_logs(job_id=job_id, token=env_tok))
    log_p = RES_DIR / "sft_h200_run1.log"
    log_p.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    hub_files = list_repo_files(repo_id=repo_id, repo_type="model", token=env_tok)
    meta = {
        "job_id": job_id,
        "url": f"https://huggingface.co/jobs/RoosterCogburn77/{job_id}",
        "stage": stage,
        "hub_repo": repo_id,
        "hub_file_count": len(hub_files),
        "hub_files": hub_files,
        "log_path": str(log_p),
        "log_bytes": log_p.stat().st_size,
        "log_sha256": hashlib.sha256(log_p.read_bytes()).hexdigest(),
    }
    meta_p = RES_DIR / "sft_h200_run1_meta.json"
    meta_p.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("=== SFT LOG TAIL (last 35 lines) ===", flush=True)
    for ln in lines[-35:]:
        print(ln, flush=True)
    print("=== SFT VERIFIED META ===", flush=True)
    print(json.dumps(meta, indent=2), flush=True)
    if stage != "COMPLETED":
        sys.exit(1)


class EvalOpsTests(unittest.TestCase):
    def test_suites_oracle_and_canary_bleed(self):
        ood = [json.loads(ln) for ln in (DATA_DIR / "eval_ood_120.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        cf = build_counterfactual_40pairs(ood)
        pert = build_perturbed_60(ood)
        self.assertEqual(len(cf), 80)
        self.assertEqual(len(pert), 60)
        for it in cf + pert:
            self.assertTrue(verify_ops_completion(it, it["oracle_completion"])["exact_pass"])
        # Verify boxed mismatch caught as self_contradiction
        bad_box = cf[0]["oracle_completion"].rsplit("\\boxed{", 1)[0] + "\\boxed{NO_FAULT|NONE|SUPPORTED}"
        r = verify_ops_completion(cf[0], bad_box)
        self.assertFalse(r["exact_pass"])
        self.assertIn("self_contradiction", r["buckets"])
        # Verify canary catches ops schema bleed
        can = build_canary_100()
        self.assertEqual(len(can), 100)
        self.assertTrue(verify_canary_completion(can[40], can[40]["params"]["expected"])["pass"])
        bleed = verify_canary_completion(can[40], '{"analysis":"ok","fault_code":"NONE"}\n\\boxed{NO_FAULT|NONE|SUPPORTED}')
        self.assertFalse(bleed["pass"])
        self.assertTrue(bleed["ops_bleed"])

    def test_mock_http_3seed_and_bootstrap_compare(self):
        ood = [json.loads(ln) for ln in (DATA_DIR / "eval_ood_120.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()][:6]
        cf = build_counterfactual_40pairs([json.loads(ln) for ln in (DATA_DIR / "eval_ood_120.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()])[:6]
        by_prompt = {it["prompt"]: it for it in cf}

        seen_sampling = []
        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a): pass
            def do_GET(self):
                self.send_response(200); self.end_headers()
                self.wfile.write(json.dumps({"data": [{"id": "mock-model"}]}).encode())
            def do_POST(self):
                req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                seen_sampling.append((req["model"], req["temperature"], req["top_p"], req["top_k"]))
                it = by_prompt[req["messages"][1]["content"]]
                reply = it["oracle_completion"] if req["model"] == "mock-tuned" else "bad"
                self.send_response(200); self.end_headers()
                self.wfile.write(json.dumps({"choices": [{"message": {"content": reply}}]}).encode())

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        with tempfile.TemporaryDirectory() as tmp:
            try:
                p_a = pathlib.Path(tmp) / "a.jsonl"
                p_b = pathlib.Path(tmp) / "b.jsonl"
                p_c = pathlib.Path(tmp) / "c.jsonl"
                sa, _ = eval_suite(f"http://127.0.0.1:{srv.server_port}/v1", "mock-base", cf, p_a, mode="ops", seeds=(42, 137), temperature=0.7, concurrency=4, top_k=20)
                sb, _ = eval_suite(f"http://127.0.0.1:{srv.server_port}/v1", "mock-tuned", cf, p_b, mode="ops", seeds=(42, 137), temperature=0.0, concurrency=4, top_k=20)
                sc, _ = eval_suite(f"http://127.0.0.1:{srv.server_port}/v1", "mock-tuned", cf[:2], p_c, mode="ops", seeds=(42,), temperature=0.7, concurrency=2, top_k=-1)
                self.assertEqual(sa["mean_pass_rate"], 0.0)
                self.assertEqual(sb["mean_pass_rate"], 1.0)
                self.assertEqual(sb["mean_pair_pass_rate"], 1.0)
                self.assertEqual((sa["top_p"], sa["top_k"]), (0.95, 20))
                self.assertEqual((sb["top_p"], sb["top_k"]), (1.0, -1))
                self.assertEqual((sc["top_p"], sc["top_k"]), (0.95, -1))
                self.assertIn(("mock-base", 0.7, 0.95, 20), seen_sampling)
                self.assertIn(("mock-tuned", 0.0, 1.0, -1), seen_sampling)
                self.assertIn(("mock-tuned", 0.7, 0.95, -1), seen_sampling)
                cmp = compare_runs(p_a, p_b)
                self.assertEqual(cmp["delta"], 1.0)
                self.assertTrue(cmp["significant"])
                self.assertEqual(cmp["regression_count"], 0)
            finally:
                srv.shutdown(); srv.server_close()


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("test")
    sub.add_parser("build-suites")
    ms = sub.add_parser("monitor-sft")
    ms.add_argument("--job-id", default="6b0f8cf854072e8b7176700c")
    ms.add_argument("--repo-id", default="RoosterCogburn77/qwen3-4b-ops-sft-v1")
    ev = sub.add_parser("eval")
    ev.add_argument("--base-url", default=os.environ.get("EVAL_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or "http://127.0.0.1:8000/v1")
    ev.add_argument("--model", default=os.environ.get("EVAL_MODEL", ""))
    ev.add_argument("--input", required=True)
    ev.add_argument("--out-dir", required=True)
    ev.add_argument("--tag", required=True)
    ev.add_argument("--mode", choices=("ops", "canary"), default="ops")
    ev.add_argument("--seeds", default="42,137,2026")
    ev.add_argument("--temperature", type=float, default=0.7)
    ev.add_argument("--top-k", type=int, default=20)
    ev.add_argument("--concurrency", type=int, default=16)
    cm = sub.add_parser("compare")
    cm.add_argument("--a", required=True)
    cm.add_argument("--b", required=True)
    args = ap.parse_args()

    if args.cmd == "test":
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(EvalOpsTests)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        sys.exit(0 if res.wasSuccessful() else 1)
    elif args.cmd == "build-suites":
        cmd_build_suites()
    elif args.cmd == "monitor-sft":
        cmd_monitor_sft(args.job_id, args.repo_id)
    elif args.cmd == "eval":
        items = [json.loads(ln) for ln in pathlib.Path(args.input).read_text(encoding="utf-8").splitlines() if ln.strip()]
        seeds = tuple(int(x.strip()) for x in args.seeds.split(",") if x.strip())
        out_dir = pathlib.Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_jsonl = out_dir / f"{args.tag}_rows.jsonl"
        summary, _ = eval_suite(args.base_url, args.model, items, out_jsonl, mode=args.mode, seeds=seeds, temperature=args.temperature, concurrency=args.concurrency, top_k=args.top_k)
        raw_rows = out_jsonl.read_bytes()
        summary["temperature"] = args.temperature
        summary["rows_file"] = out_jsonl.name
        summary["rows_bytes"] = len(raw_rows)
        summary["rows_sha256"] = hashlib.sha256(raw_rows).hexdigest()
        sum_p = out_dir / f"{args.tag}_summary.json"
        sum_raw = json.dumps(summary, indent=2) + "\n"
        sum_p.write_text(sum_raw, encoding="utf-8", newline="\n")
        summary["summary_sha256"] = hashlib.sha256(sum_raw.encode("utf-8")).hexdigest()
        print(json.dumps(summary, indent=2), flush=True)
    elif args.cmd == "compare":
        print(json.dumps(compare_runs(args.a, args.b), indent=2), flush=True)


if __name__ == "__main__":
    main()

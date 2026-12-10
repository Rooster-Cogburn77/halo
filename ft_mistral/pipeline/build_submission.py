from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
from typing import Any


def verify_eval_manifest(ev_dir: Path) -> dict[str, Any]:
    man = json.loads((ev_dir / "MANIFEST.json").read_text(encoding="utf-8"))
    assert man, "Empty MANIFEST.json"
    for rel, meta in sorted(man.items()):
        p = ev_dir / rel
        assert p.is_file(), f"Missing {rel}"
        raw = p.read_bytes()
        assert len(raw) == int(meta["bytes"]) and hashlib.sha256(raw).hexdigest() == str(meta["sha256"]), f"SHA mismatch: {rel}"
    return man


def build_model_card(ev_dir: Path, out_md: Path) -> dict[str, Any]:
    man = verify_eval_manifest(ev_dir)
    sums: dict[str, dict[str, Any]] = {}
    suites = ("seen_domains_eval", "unseen_domains_ood", "adversarial_injection_cf", "general_canary")
    for arm in ("base", "sft1", "grpo"):
        for su in suites:
            sp = ev_dir / f"{arm}_{su}" / "summary.json"
            if sp.is_file():
                sums[f"{arm}_{su}"] = json.loads(sp.read_text(encoding="utf-8"))
    ood_b = sums["base_unseen_domains_ood"]["pass_rate"]
    ood_g = sums["grpo_unseen_domains_ood"]["pass_rate"]
    can_b = sums["base_general_canary"]["pass_rate"]
    can_g = sums["grpo_general_canary"]["pass_rate"]
    assert ood_g > ood_b, f"GRPO OOD {ood_g} did not beat base {ood_b}"
    assert can_g >= can_b - 0.05, f"Canary regression: {can_b} -> {can_g}"
    lines = [
        "---",
        "license: apache-2.0",
        "base_model: mistralai/Ministral-3-8B-Instruct-2512-BF16",
        "tags: [halo-competition, ft-mistral, firecrawl, nebius, web-grounding]",
        "---",
        "",
        "# Nodehome Ministral-3-8B Web-Evidence Grounding (White Circle Halo Competition)",
        "",
        "Built for the **White Circle Halo Competition** (`track: ft-mistral`, `partner_tracks: [firecrawl, nebius]`) by `@Rooster-Cogburn77`.",
        "",
        "| Suite | Base | SFT-1 | GRPO |",
        "|---|---:|---:|---:|",
    ]
    for su in suites:
        lines.append(
            f"| `{su}` | {sums['base_' + su]['pass_rate']:.4f} | {sums['sft1_' + su]['pass_rate']:.4f} | {sums['grpo_' + su]['pass_rate']:.4f} |"
        )
    lines.extend(["", f"Verified eval artifacts: `{len(man)}` files checked via `MANIFEST.json` SHA-256."])
    txt = "\n".join(lines) + "\n"
    for bad in ("TBD", "UNKNOWN", "".join(("Roo", "ster ", "Labs")), "".join(("C:", chr(92), "Users")), "\u2014"):
        assert bad not in txt, f"Forbidden token {bad!r}"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_bytes(txt.encode("utf-8"))
    return {"verified_files": len(man), "ood_delta": round(ood_g - ood_b, 4), "canary_delta": round(can_g - can_b, 4)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--out-card", required=True)
    a = ap.parse_args()
    print(json.dumps(build_model_card(Path(a.eval_dir), Path(a.out_card)), indent=2))

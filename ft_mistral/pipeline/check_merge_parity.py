from __future__ import annotations
import argparse, gc, json, math, sys
from pathlib import Path
from typing import Any

def extract_messages(row: dict[str, Any]) -> list[dict[str, str]]:
    if isinstance(row.get("messages"), list):
        return [{"role": m["role"], "content": str(m.get("content") or "")} for m in row["messages"]]
    pr = row["prompt"]
    ms = list(pr) if isinstance(pr, list) else [{"role": "user", "content": str(pr)}]
    c = (row.get("completions") or [[]])[0]
    ms.extend(c if isinstance(c, list) else ([{"role": "assistant", "content": str(c)}] if c else []))
    return [{"role": m["role"], "content": str(m.get("content") or "")} for m in ms]

def pick_rows(rows: list[dict[str, Any]], num_rows: int = 10) -> list[int]:
    if not rows: return []
    key = lambda i: (sum(len(m["content"]) for m in extract_messages(rows[i])), i)
    od = sorted(range(len(rows)), key=key); n = min(num_rows, len(od))
    return [od[-1]] if n <= 1 else sorted({od[(k * (len(od) - 1)) // (n - 1)] for k in range(n)}, key=key)

def _lse(v: list[float]) -> float:
    m = max(v); return m + math.log(sum(math.exp(x - m) for x in v))

def compare_logit_rows(al: list[list[float]], ml: list[list[float]], tids: list[int]) -> dict[str, Any]:
    if len(al) != len(ml) or not al: raise ValueError("length mismatch")
    wl = wlp = slp = 0.0; nlp = t1 = 0; fin = True
    for i, (a, m) in enumerate(zip(al, ml)):
        if len(a) != len(m) or not a: raise ValueError("vocab mismatch")
        if any(not (math.isfinite(x) and math.isfinite(y)) for x, y in zip(a, m)): fin = False; continue
        t1 += int(max(range(len(a)), key=a.__getitem__) == max(range(len(m)), key=m.__getitem__))
        wl = max(wl, max(abs(x - y) for x, y in zip(a, m)))
        if i + 1 < len(tids):
            t = tids[i + 1]; d = abs((m[t] - _lse(m)) - (a[t] - _lse(a)))
            wlp = max(wlp, d); slp += d; nlp += 1
    return {"tokens": len(al), "all_finite": fin, "max_abs_logit_diff": round(wl, 6), "max_abs_logprob_diff": round(wlp, 6), "mean_abs_logprob_diff": round(slp / max(1, nlp), 6), "top1_agreement": round(t1 / len(al), 6)}

def evaluate_parity_verdict(rs: list[dict[str, Any]], *, min_top1: float = 0.90, max_mean_lp: float = 0.50, lora_modules: int = 0, bad_load_keys: int = 0, tok_mismatches: int = 0) -> dict[str, Any]:
    fs = []
    if len(rs) < 2: fs.append(f"too_few_rows:{len(rs)}")
    if not all(r["all_finite"] for r in rs): fs.append("non_finite_logits")
    if lora_modules > 0: fs.append(f"lora_modules:{lora_modules}")
    if bad_load_keys > 0: fs.append(f"bad_load_keys:{bad_load_keys}")
    if tok_mismatches > 0: fs.append(f"tok_mismatches:{tok_mismatches}")
    mt1 = min((r["top1_agreement"] for r in rs), default=0.0)
    wml = max((r["mean_abs_logprob_diff"] for r in rs), default=999.0)
    if mt1 < min_top1: fs.append(f"low_top1:{mt1}<{min_top1}")
    if wml > max_mean_lp: fs.append(f"high_mean_lp:{wml}>{max_mean_lp}")
    return {"pass": not fs, "failures": fs, "rows": len(rs), "lora_modules_remaining": lora_modules, "bad_load_keys": bad_load_keys, "tokenizer_mismatches": tok_mismatches, "worst_max_abs_logit_diff": max((r["max_abs_logit_diff"] for r in rs), default=None), "worst_max_abs_logprob_diff": max((r["max_abs_logprob_diff"] for r in rs), default=None), "worst_mean_abs_logprob_diff": wml if rs else None, "min_top1_agreement": mt1 if rs else None, "per_row": rs}

def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    for k in ("--base", "--adapter", "--merged-dir", "--rows-jsonl", "--out-json"): ap.add_argument(k, required=True)
    ap.add_argument("--base-revision"); ap.add_argument("--num-rows", type=int, default=10); ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--min-top1", type=float, default=0.90); ap.add_argument("--max-mean-lp", type=float, default=0.50); ap.add_argument("--warn-only", action="store_true")
    a = ap.parse_args(argv)
    rows = [json.loads(l) for l in Path(a.rows_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    ch = pick_rows(rows, a.num_rows)
    if len(ch) < 2: raise SystemExit(f"REFUSED: {len(ch)} parity rows")
    import torch, transformers
    from peft import PeftModel
    from transformers import AutoConfig, AutoTokenizer
    kw = {"revision": a.base_revision} if a.base_revision else {}
    cfg = AutoConfig.from_pretrained(a.base, **kw)
    arch = (cfg.architectures or [None])[0]; cls = getattr(transformers, arch, None)
    assert cls is not None, f"Unknown arch {arch!r}"
    dt = getattr(torch, str(getattr(cfg, "dtype", None) or getattr(cfg, "torch_dtype", None) or "bfloat16").split(".")[-1])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    flat = lambda x: [int(v) for v in ((x["input_ids"] if not isinstance(x, list) else x)[0] if (x["input_ids"] if not isinstance(x, list) else x) and isinstance((x["input_ids"] if not isinstance(x, list) else x)[0], list) else (x["input_ids"] if not isinstance(x, list) else x))][:a.max_tokens]
    tb, tm = AutoTokenizer.from_pretrained(a.base, **kw), AutoTokenizer.from_pretrained(a.merged_dir)
    seqs = [flat(tb.apply_chat_template(extract_messages(rows[i]), tokenize=True, return_dict=False)) for i in ch]
    tmis = sum(1 for x, i in zip(seqs, ch) if x != flat(tm.apply_chat_template(extract_messages(rows[i]), tokenize=True, return_dict=False)))
    bm = cls.from_pretrained(a.base, dtype=dt, **kw).to(dev).eval()
    pm = PeftModel.from_pretrained(bm, a.adapter).eval()
    refs = []
    for ids in seqs:
        t = torch.tensor([ids], dtype=torch.long, device=dev)
        with torch.no_grad(): lg = pm(input_ids=t, use_cache=False).logits[0]
        refs.append(lg.detach().float().cpu()); del lg, t
        if dev == "cuda": torch.cuda.empty_cache()
    del pm, bm; gc.collect()
    if dev == "cuda": torch.cuda.empty_cache()
    mm, li = cls.from_pretrained(a.merged_dir, dtype=dt, output_loading_info=True)
    mm = mm.to(dev).eval()
    lcnt = sum(1 for nm, _ in mm.named_modules() if "lora" in nm.lower())
    bkeys = sum(len(li.get(k, [])) for k in ("missing_keys", "unexpected_keys", "mismatched_keys"))
    st = []
    for idx, (ri, ids, rf0) in enumerate(zip(ch, seqs, refs)):
        t = torch.tensor([ids], dtype=torch.long, device=dev)
        with torch.no_grad(): m = mm(input_ids=t, use_cache=False).logits[0]
        fin = bool(torch.isfinite(m).all().item() and torch.isfinite(rf0).all().item())
        wl = wlp = slp = 0.0; nlp = t1 = 0; tgt = t[0, 1:]
        for s in range(0, m.shape[0], 512):
            e = min(s + 512, m.shape[0]); mf, rf = m[s:e].float(), rf0[s:e].to(dev)
            wl = max(wl, float((mf - rf).abs().max())); t1 += int((mf.argmax(-1) == rf.argmax(-1)).sum())
            e1 = min(e, m.shape[0] - 1)
            if s < e1:
                dl = (torch.log_softmax(mf[:e1-s], -1).gather(1, tgt[s:e1][:, None]) - torch.log_softmax(rf[:e1-s], -1).gather(1, tgt[s:e1][:, None])).abs()
                wlp = max(wlp, float(dl.max())); slp += float(dl.sum()); nlp += int(e1 - s)
            del mf, rf
        st.append({"row_index": ri, "tokens": len(ids), "all_finite": fin, "max_abs_logit_diff": round(wl, 6), "max_abs_logprob_diff": round(wlp, 6), "mean_abs_logprob_diff": round(slp / max(1, nlp), 6), "top1_agreement": round(t1 / len(ids), 6)})
        refs[idx] = None; del m, t
        if dev == "cuda": torch.cuda.empty_cache()
    rep = {"base": a.base, "base_revision": a.base_revision, "adapter": a.adapter, "merged_dir": a.merged_dir, "architecture": arch, **evaluate_parity_verdict(st, min_top1=a.min_top1, max_mean_lp=a.max_mean_lp, lora_modules=lcnt, bad_load_keys=bkeys, tok_mismatches=tmis)}
    op = Path(a.out_json); op.parent.mkdir(parents=True, exist_ok=True); op.write_bytes((json.dumps(rep, indent=2) + "\n").encode("utf-8"))
    print("MERGE_PARITY", json.dumps({k: rep[k] for k in ("pass", "rows", "min_top1_agreement", "worst_mean_abs_logprob_diff", "worst_max_abs_logit_diff", "failures")}))
    return 0 if (rep["pass"] or a.warn_only) else 1

if __name__ == "__main__": sys.exit(main())

from __future__ import annotations
import argparse, concurrent.futures, hashlib, http.client, json, time, urllib.error, urllib.request
from pathlib import Path
from typing import Any
from web_ground_verifier import SYSTEM_PROMPT, verify_response


def sample_one(url: str, model: str, prompt: str, *, seed: int, temperature: float, max_tokens: int, max_attempts: int = 5, base_backoff_s: float = 1.0, opener=urllib.request.urlopen, sleep_fn=time.sleep) -> tuple[str, str]:
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
            "temperature": temperature,
            "top_p": 0.95,
            "seed": seed,
            "max_tokens": max_tokens,
        }
    ).encode()
    req = urllib.request.Request(f"{url.rstrip('/')}/chat/completions", data=body, headers={"Content-Type": "application/json"}, method="POST")
    for att in range(max_attempts):
        try:
            with opener(req, timeout=120) as r:
                ch = json.loads(r.read().decode())["choices"][0]
            return ch["message"]["content"], str(ch.get("finish_reason", ""))
        except urllib.error.HTTPError as e:
            if e.code in (408, 429, 500, 502, 503, 504, 529) and att + 1 < max_attempts:
                sleep_fn(min(30.0, base_backoff_s * (2**att))); continue
            raise
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError, OSError):
            if att + 1 < max_attempts:
                sleep_fn(min(30.0, base_backoff_s * (2**att))); continue
            raise
    raise RuntimeError("http retry exhausted")


def build_bon_groups(
    items: list[dict],
    *,
    base_url: str,
    model: str,
    n_samples: int = 8,
    temperature: float = 0.8,
    max_tokens: int = 768,
    base_seed: int = 100,
    concurrency: int = 16,
    caller=sample_one,
) -> tuple[list[dict], dict[str, Any]]:
    jobs = [(idx, k, it) for idx, it in enumerate(items) for k in range(n_samples)]

    def _run(j):
        idx, k, it = j
        txt, fr = caller(base_url, model, it["prompt_text"], seed=base_seed + idx * 31 + k, temperature=temperature, max_tokens=max_tokens)
        return idx, txt, fr, verify_response(txt, it)

    if concurrency <= 1:
        res = [_run(j) for j in jobs]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
            res = list(ex.map(_run, jobs))

    by_i: dict[int, list[tuple[str, str, dict[str, Any]]]] = {i: [] for i in range(len(items))}
    for idx, txt, fr, v in res:
        by_i[idx].append((txt, fr, v))

    groups = []
    hist: dict[str, int] = {}
    all_p = all_f = trunc = tot = 0
    for idx, it in enumerate(items):
        comps = []
        rews = []
        for txt, fr, v in by_i[idx]:
            tot += 1
            trunc += int(fr == "length")
            comps.append([{"role": "assistant", "content": txt}])
            rews.append(float(v["reward"]))
        np = sum(1 for r in rews if r > 0.5)
        hist[str(np)] = hist.get(str(np), 0) + 1
        if np == 0:
            all_f += 1
        elif np == n_samples:
            all_p += 1
        else:
            groups.append(
                {
                    "id": it["id"],
                    "domain": it["domain"],
                    "prompt": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": it["prompt_text"]}],
                    "completions": comps,
                    "rewards": rews,
                }
            )
    return groups, {
        "prompts": len(items),
        "n_samples": n_samples,
        "mixed_groups": len(groups),
        "all_pass": all_p,
        "all_fail": all_f,
        "trunc_rate": round(trunc / max(1, tot), 4),
        "pass_hist": hist,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ("--base-url", "--model", "--items", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--concurrency", type=int, default=16)
    a = ap.parse_args()
    its = [json.loads(l) for l in Path(a.items).read_text(encoding="utf-8").splitlines() if l.strip()]
    grps, st = build_bon_groups(its, base_url=a.base_url, model=a.model, n_samples=a.n, temperature=a.temperature, max_tokens=a.max_tokens, concurrency=a.concurrency)
    if not grps:
        raise SystemExit("FATAL: 0 mixed BoN groups produced")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    raw = ("\n".join(json.dumps(g) for g in grps) + "\n").encode()
    out.write_bytes(raw)
    st["sha256"] = hashlib.sha256(raw).hexdigest()
    (out.parent / "bon_manifest.json").write_text(json.dumps(st, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(st))

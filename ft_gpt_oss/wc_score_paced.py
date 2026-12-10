#!/usr/bin/env python3
"""Rate-paced, retry-hardened runner for Halo native run_offline_reward_scoring (White Circle)."""
from __future__ import annotations

import argparse, asyncio, json, logging, sys, time
from pathlib import Path

if "/workspace" not in sys.path and Path("/workspace/halo").is_dir():
    sys.path.insert(0, "/workspace")

logger = logging.getLogger("wc_score_paced")


def _chunk_key(env_id: str, chunk) -> tuple:
    parts = []
    for ev in chunk:
        if hasattr(ev, "model_dump"):
            d = ev.model_dump(mode="json")
        elif hasattr(ev, "__dict__"):
            d = dict(ev.__dict__)
        else:
            d = str(ev)
        parts.append(json.dumps(d, sort_keys=True, ensure_ascii=True))
    return (str(env_id), tuple(parts))


def _batch_ok(batch) -> bool:
    rs = getattr(batch, "results", None)
    return bool(rs) and all(getattr(r, "status", None) == "completed" and getattr(r, "flagged", None) is not None for r in rs)


def install_wc_pacing(scorer_cls, *, rate_rps: float = 4.2, max_retries: int = 8, sleep_fn=asyncio.sleep) -> dict:
    interval = 1.0 / max(0.2, float(rate_rps))
    state = {"lock": None, "next_slot": 0.0, "cache": {}, "live_calls": 0, "cache_hits": 0, "retries": 0}
    orig_connect = scorer_cls._connect

    def _paced_connect(self):
        client = orig_connect(self)
        if getattr(client.events, "_wc_paced", False):
            return client
        orig_cm = client.events.check_many
        env_id = str(getattr(self.term, "environment_id", ""))

        async def check_many(chunk, *a, **kw):
            key = _chunk_key(env_id, chunk)
            if key in state["cache"]:
                state["cache_hits"] += 1
                return state["cache"][key]
            if state["lock"] is None:
                state["lock"] = asyncio.Lock()
            last_batch, last_exc = None, None
            for att in range(max_retries + 1):
                async with state["lock"]:
                    now = time.monotonic()
                    wait = max(0.0, state["next_slot"] - now)
                    state["next_slot"] = max(now, state["next_slot"]) + interval
                if wait > 0:
                    await sleep_fn(wait)
                try:
                    state["live_calls"] += 1
                    batch = await orig_cm(chunk, *a, **kw)
                    last_batch = batch
                    if _batch_ok(batch):
                        state["cache"][key] = batch
                        if state["live_calls"] % 100 == 0:
                            logger.info("wc_paced progress: live=%d hits=%d retries=%d", state["live_calls"], state["cache_hits"], state["retries"])
                        return batch
                    note = "; ".join(f"{getattr(r,'status',None)}:{getattr(r,'note',None)}" for r in (getattr(batch, "results", None) or [])[:2])
                    last_exc = RuntimeError(f"incomplete_verdict: {note}")
                except Exception as exc:
                    last_exc = exc
                if att < max_retries:
                    state["retries"] += 1
                    bk = min(15.0, 1.0 * (1.7 ** att))
                    async with state["lock"]:
                        state["next_slot"] = max(state["next_slot"], time.monotonic() + bk)
                    await sleep_fn(bk)
            if last_batch is not None:
                return last_batch
            raise last_exc

        client.events.check_many = check_many
        client.events._wc_paced = True
        return client

    scorer_cls._connect = _paced_connect
    return state


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--answer_field", default=None)
    ap.add_argument("--rate", type=float, default=4.2)
    ap.add_argument("--max-retries", type=int, default=8)
    args = ap.parse_args(argv)
    from halo.entrypoints.offline_reward_scoring import run_offline_reward_scoring
    from halo.log import configure_cli_logging
    from halo.rewards.scorers.whitecircle import WhiteCircleScorer

    configure_cli_logging()
    st = install_wc_pacing(WhiteCircleScorer, rate_rps=args.rate, max_retries=args.max_retries)
    asyncio.run(run_offline_reward_scoring(args.config, args.input, args.output, answer_field=args.answer_field))
    in_n = sum(1 for ln in Path(args.input).read_text(encoding="utf-8").splitlines() if ln.strip())
    out_n = sum(1 for ln in Path(args.output).read_text(encoding="utf-8").splitlines() if ln.strip())
    print(json.dumps({"wc_paced_done": True, "in_rows": in_n, "out_rows": out_n, "live_calls": st["live_calls"], "cache_hits": st["cache_hits"], "retries": st["retries"]}), flush=True)
    if out_n < max(1, int(in_n * 0.98)):
        raise RuntimeError(f"Too many rows dropped by White Circle scoring: {out_n}/{in_n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

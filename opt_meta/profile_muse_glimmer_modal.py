#!/usr/bin/env python3
# A command-line harness: its printed output is the product, and it imports the heavy modules where they run.
# ruff: noqa: T201, PLC0415
"""1x H200 CUPTI critical-path + peak-VRAM snapshot profiler for muse-glimmer-30b-sft-lora-1gpu.

Modeled on profile_gemma4_modal.py, adapted for the dense Muse-Glimmer composite on a single GPU:
no expert-parallel buckets, no torchrun; base-vs-head arms over PROFILE_SEQS with a step 6-8
CUPTI trace window and a step-8 memory snapshot. DIAG_DUMP_GRADS=1 prints the top-12 post-clip
grads at step 1 (useful here: the row documents a bf16 single-row gradient instability that the
kit never judges -- this verifies our levers leave grads unchanged).
"""

from __future__ import annotations

import json
import os
import runpy
import statistics
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

ROW_ID = "muse-glimmer-30b-sft-lora-1gpu"

# Dense-model buckets: attention (mixed sliding/NoPE layers -- kernel names do not separate
# layer types), the fused surfaces we may arm (rope, glu, flce/head, rms_norm), optimizer,
# dense GEMMs, and the elementwise/memory catch-all.
BUCKETS = (
    # Bare "cutlass" stays with gemm_dense: FA's CUTLASS kernels carry fmha_cutlass/cutlassf/cutlassb
    # names, and a bare pattern here would misbucket every CUTLASS dense GEMM as attention.
    (
        "attention",
        (
            "flashattn",
            "flash_fwd",
            "flash_bwd",
            "fmha",
            "cutlassf",
            "cutlassb",
            "efficient_attention",
            "sdpa",
            "flex_attention",
            "attention",
        ),
    ),
    ("head_flce", ("liger_cross_entropy", "fused_linear_cross_entropy", "cross_entropy", "nll_loss")),
    ("fused_rope", ("rope", "rotary")),
    ("fused_glu", ("_glu_fwd", "_glu_bwd", "geglu", "swiglu", "gelu")),
    ("rms_norm", ("rms_norm", "rmsnorm", "layer_norm")),
    ("optim_adam", ("adam", "multi_tensor", "foreach")),
    ("gemm_dense", ("nvjet", "cublas", "cutlass", "gemm", "addmm", "bmm", "splitk", "gemv")),
    ("elem_mem", ("elementwise", "copy", "memcpy", "memset", "cat", "index", "fill", "reduce", "softmax")),
)


def _bucket(name: str) -> str:
    low = name.lower()
    for label, pats in BUCKETS:
        if any(p in low for p in pats):
            return label
    return "other"


def _union_us(intervals: list[tuple[float, float]]) -> float:
    if not intervals:
        return 0.0
    s = sorted(intervals)
    tot, cs, ce = 0.0, s[0][0], s[0][1]
    for a, b in s[1:]:
        if a <= ce:
            if b > ce:
                ce = b
        else:
            tot += ce - cs
            cs, ce = a, b
    return tot + (ce - cs)


def _analyze_trace(trace_path: Path) -> None:
    data = json.loads(trace_path.read_text("utf-8"))
    evts = data.get("traceEvents", [])
    all_iv: list[tuple[float, float]] = []
    by_b: dict[str, list[tuple[float, float]]] = defaultdict(list)
    raw_b: dict[str, float] = defaultdict(float)
    by_k: dict[str, list[float]] = defaultdict(lambda: [0.0, 0])
    for e in evts:
        if e.get("ph") != "X":
            continue
        cat = str(e.get("cat", "")).lower()
        if cat not in ("kernel", "gpu_memcpy", "gpu_memset"):
            continue
        dur = float(e.get("dur", 0.0))
        if dur <= 0.0:
            continue
        ts = float(e["ts"])
        nm = str(e.get("name", ""))
        b = _bucket(nm)
        all_iv.append((ts, ts + dur))
        by_b[b].append((ts, ts + dur))
        raw_b[b] += dur
        by_k[nm][0] += dur
        by_k[nm][1] += 1
    if not all_iv:
        print("  [CUPTI] no GPU kernel events captured", flush=True)
        return
    t_wall = max(e for _, e in all_iv) - min(s for s, _ in all_iv)
    t_busy = _union_us(all_iv)
    t_idle = max(0.0, t_wall - t_busy)
    print(
        f"  [CUPTI UNION] gpu_wall={t_wall / 1e3:.2f} ms | busy={t_busy / 1e3:.2f} ms ({100.0 * t_busy / max(t_wall, 1):.1f}%) "
        f"| idle_bubble={t_idle / 1e3:.2f} ms ({100.0 * t_idle / max(t_wall, 1):.1f}%) | kernels={len(all_iv)}",
        flush=True,
    )
    print("  --- BUCKET CRITICAL-PATH (exposed = union(all) - union(all \\ B)) ---", flush=True)
    rows = []
    for b, ivs in by_b.items():
        u = _union_us(ivs)
        other = [iv for ob, oivs in by_b.items() if ob != b for iv in oivs]
        exp = max(0.0, t_busy - _union_us(other))
        ov = max(0.0, u - exp)
        rows.append((exp, u, raw_b[b], ov, b))
    for exp, u, raw, ov, b in sorted(rows, reverse=True):
        print(
            f"    {b:<13s} exposed={exp / 1e3:7.2f} ms ({100.0 * exp / max(t_wall, 1):4.1f}%) | "
            f"union={u / 1e3:7.2f} ms | overlap={ov / 1e3:6.2f} ms | raw={raw / 1e3:7.2f} ms",
            flush=True,
        )
    print("  --- TOP 25 RAW GPU KERNELS (step 7) ---", flush=True)
    for nm, (us, cnt) in sorted(by_k.items(), key=lambda kv: -kv[1][0])[:25]:
        print(f"    {us / 1e3:7.2f} ms | calls={cnt:5d} | [{_bucket(nm):<12s}] {nm[:95]}", flush=True)


def _site(frames) -> str:
    for fr in frames or ():
        fn = str(fr.get("filename", ""))
        if "/halo/" in fn or "/transformers/" in fn or "/liger_kernel/" in fn:
            short = fn.split("/halo/", 1)[-1] if "/halo/" in fn else fn.rsplit("/", 2)[-1]
            return f"{short}:{fr.get('line', 0)}:{fr.get('name', '')}"
    if frames:
        fr = frames[0]
        return f"{str(fr.get('filename', '')).rsplit('/', 1)[-1]}:{fr.get('line', 0)}:{fr.get('name', '')}"
    return "unknown"


def _analyze_snapshot(snap: dict, base_alloc_gib: float, peak_alloc_gib: float) -> None:
    try:
        traces = snap.get("device_traces") or []
        evts = traces[0] if traces and traces[0] else next((t for t in traces if t), [])
        live: dict[int, tuple[int, str]] = {}
        cur = 0
        best = 0
        best_by_site: dict[str, int] = {}
        for ev in evts:
            act = ev.get("action")
            addr = ev.get("addr")
            sz = int(ev.get("size", 0))
            if act == "alloc":
                site = _site(ev.get("frames"))
                live[addr] = (sz, site)
                cur += sz
                if cur > best:
                    best = cur
                    agg: dict[str, int] = defaultdict(int)
                    for bsz, bs in live.values():
                        agg[bs] += bsz
                    best_by_site = dict(agg)
            elif act in ("free_completed", "free_requested") and addr in live:
                bsz, _ = live.pop(addr)
                cur -= bsz
        print(
            f"  [VRAM LEDGER] static_pre_step={base_alloc_gib:.2f} GiB | step_peak_delta={best / 2**30:.2f} GiB | "
            f"peak_alloc={peak_alloc_gib:.2f} GiB | h200_140.4_headroom={140.4 - peak_alloc_gib:+.2f} GiB",
            flush=True,
        )
        print("  --- TOP 15 LIVE ALLOCATION SITES AT STEP-8 PEAK ---", flush=True)
        for site, bsz in sorted(best_by_site.items(), key=lambda kv: -kv[1])[:15]:
            print(f"    {bsz / 2**30:6.2f} GiB | {site}", flush=True)
    except Exception as exc:
        print(f"  [VRAM LEDGER] snapshot parse error: {type(exc).__name__}: {exc}", flush=True)


def _run_worker(args: list[str]) -> int:
    label, point_s, script, config, *extra = args
    seq, batch = _parse_point(point_s)
    sys.path.insert(0, str(Path.cwd()))
    import torch
    import torch.distributed as dist
    from torch.profiler import ProfilerActivity, profile
    from transformers import TrainerCallback

    import halo.entrypoints.script as script_runner

    class ProfileCallback(TrainerCallback):
        def __init__(self) -> None:
            self.step = 0
            self.prev_end = 0.0
            self.step_ms: list[float] = []
            self.losses: list[float] = []
            self.grad_norms: list[float] = []
            self.peak_alloc = 0.0
            self.peak_res = 0.0
            self.prof = None
            self.base_alloc_gib = 0.0
            self.snap = None
            self._trace_path = None

        def _is_r0(self) -> bool:
            return not dist.is_initialized() or dist.get_rank() == 0

        def on_train_begin(self, args, state, control, **kwargs):
            torch.cuda.synchronize()
            self.prev_end = time.perf_counter()

        def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
            if self.step != 0 or model is None or os.environ.get("DIAG_DUMP_GRADS") != "1":
                return
            from halo.runtime.dtensor import to_local

            norms = []
            for nm, p in model.named_parameters():
                if p.grad is not None:
                    g = to_local(p.grad)
                    if g.numel():
                        norms.append((float(g.float().norm().item()), nm, tuple(g.shape)))
            norms.sort(reverse=True)
            if self._is_r0():
                print(f"  [STEP1 POST-CLIP TOP12 GRADS {label}]", flush=True)
                for v, nm, shp in norms[:12]:
                    print(f"    frac={v:.5f} | {nm} {shp}", flush=True)

        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs and "loss" in logs:
                self.losses.append(float(logs["loss"]))
            if logs and "grad_norm" in logs:
                self.grad_norms.append(float(logs["grad_norm"]))

        def on_step_end(self, args, state, control, **kwargs):
            torch.cuda.synchronize()
            now = time.perf_counter()
            self.step += 1
            self.step_ms.append((now - self.prev_end) * 1e3)
            self.peak_alloc = max(self.peak_alloc, torch.cuda.max_memory_allocated() / 2**30)
            self.peak_res = max(self.peak_res, torch.cuda.max_memory_reserved() / 2**30)
            # PROFILE_INSTR=0 skips the profiler window and the memory-history recording — the
            # 2026-12-05 crash probe: step 8 is the only step that runs under history recording, and
            # the only step the fused-norm arm crashed on. The knob separates the instrumentation
            # window from the data row as the trigger. The summary, losses, and peaks still collect.
            if self._is_r0() and os.environ.get("PROFILE_INSTR", "1") == "1":
                if self.step == 6:
                    self.prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False)
                    self.prof.__enter__()
                elif self.step == 7 and self.prof is not None:
                    self.prof.__exit__(None, None, None)
                    tp = Path(tempfile.gettempdir()) / f"trace_{label}.json"
                    self.prof.export_chrome_trace(str(tp))
                    self.prof = None
                    self._trace_path = tp
                    self.base_alloc_gib = torch.cuda.memory_allocated() / 2**30
                    torch.cuda.memory._record_memory_history(max_entries=50000)
                elif self.step == 8:
                    self.snap = torch.cuda.memory._snapshot()
                    torch.cuda.memory._record_memory_history(enabled=None)
            self.prev_end = time.perf_counter()

        def on_train_end(self, args, state, control, **kwargs):
            if self.prof is not None:
                self.prof.__exit__(None, None, None)
                self.prof = None
            pa, pr = self.peak_alloc, self.peak_res
            if dist.is_initialized():
                t = torch.tensor([pa, pr], device="cuda", dtype=torch.float64)
                dist.all_reduce(t, op=dist.ReduceOp.MAX)
                pa, pr = float(t[0].item()), float(t[1].item())
            if not self._is_r0():
                return
            unprof = self.step_ms[3:6]
            med = statistics.median(unprof) if unprof else 0.0
            tps = seq * batch / (med / 1e3) if med > 0 else 0.0
            print(f"\n=== PROFILE SUMMARY {label} ===", flush=True)
            print(
                f"  steps_4_6_ms={[round(x, 1) for x in unprof]} median_ms={med:.1f} tok_s_per_gpu={tps:.1f} "
                f"peak_alloc_gib={pa:.2f} peak_res_gib={pr:.2f} losses={[round(x, 4) for x in self.losses[:6]]} "
                f"grad_norms={[round(x, 4) for x in self.grad_norms[:6]]}",
                flush=True,
            )
            # Every step's loss and the mean the kit's loss judgment reads (judging.py: from step 2 on),
            # so a 25-step run answers the loss_mean question directly.
            mean_from_step2 = statistics.mean(self.losses[1:]) if len(self.losses) > 1 else float("nan")
            print(
                f"  losses_all={[round(x, 4) for x in self.losses]} loss_mean_from_step2={mean_from_step2:.6f} "
                f"steps_run={self.step}",
                flush=True,
            )
            tp = getattr(self, "_trace_path", None)
            if tp and tp.exists():
                _analyze_trace(tp)
                tp.unlink(missing_ok=True)
            if self.snap is not None:
                _analyze_snapshot(self.snap, self.base_alloc_gib, pa)

    orig = script_runner.configure_balancing_and_build_callbacks
    script_runner.configure_balancing_and_build_callbacks = lambda *a, **kw: [*orig(*a, **kw), ProfileCallback()]
    sys.argv = [str(Path.cwd() / script), config, *extra]
    runpy.run_path(sys.argv[0], run_name="__main__")
    return 0


def _parse_point(item: str) -> tuple[int, int]:
    """``4096`` or ``4096x5`` → (seq, batch). The ``x`` form reaches the batch: max regime, whose token
    totals — the sweep's probe sizes them on the base — are not powers of two."""
    seq_s, _, batch_s = item.strip().partition("x")
    return int(seq_s), int(batch_s) if batch_s else 1


def _run_driver(base_commit: str, root_str: str) -> int:
    head_tree = Path("/work/halo")
    sys.path.insert(0, str(head_tree))
    import yaml

    from scripts.benchmarks.reference.compare import _base_tree_and_kit, _require_row, ensure_data
    from scripts.benchmarks.reference.launching import OOM_PATTERN, launch_env, launch_overrides, render_config
    from scripts.benchmarks.reference.rows import Point

    root = Path(root_str)
    row = _require_row(ROW_ID)
    base_tree, _ = _base_tree_and_kit(base_commit, root, row["config"])
    points = [_parse_point(x) for x in os.environ.get("PROFILE_SEQS", "4096,8192,16384").split(",") if x.strip()]
    ensure_data(root, row, sorted({4096, 8192, 16384, *(seq for seq, _ in points)}), base_tree)
    template = (head_tree / row["config"]).read_text()
    overrides = launch_overrides(row, yaml.safe_load(template))
    trees = {"base": base_tree, "head": head_tree}

    def _print_oom_lines(out: str) -> None:
        lines = out.splitlines()
        hits = [
            i
            for i, text in enumerate(lines)
            if "OutOfMemoryError" in text or "CUDA out of memory" in text or "Traceback" in text
        ]
        if hits:
            idx = hits[-1]
            print("  --- ERROR CONTEXT ---", flush=True)
            # 90 lines past the last hit: the full traceback tail, exception included — the 14-line
            # window truncated the 2026-12-05 profile's head-arm crashes at the wrapper frame.
            print("\n".join(lines[max(0, idx - 6) : min(len(lines), idx + 90)]), flush=True)
        else:
            print("\n".join(lines[-25:]), flush=True)

    sides = [x.strip() for x in os.environ.get("PROFILE_SIDES", "base,head").split(",") if x.strip()]
    steps = int(os.environ.get("PROFILE_STEPS", "8"))
    arms = [
        (f"{side}_{seq}x{batch}" if batch > 1 else f"{side}_{seq}", side, seq, batch, steps, {}, "")
        for seq, batch in points
        for side in sides
    ]

    with tempfile.TemporaryDirectory(prefix="prof_muse_glimmer_") as tmp:
        tmp_path = Path(tmp)
        for label, side, seq, batch, steps, extra_arm_env, cfg_extra in arms:
            run_dir = tmp_path / label
            run_dir.mkdir(parents=True, exist_ok=True)
            vals = launch_env(root, row, Point(seq, batch), steps, run_dir)
            cfg = run_dir / "config.yaml"
            cfg.write_text(render_config(template, vals) + cfg_extra)
            env = {
                **os.environ,
                **row.get("env", {}),
                **extra_arm_env,
                "PYTHONPATH": str(trees[side]),
                "PYTHONDONTWRITEBYTECODE": "1",
                "REF_OUT": str(run_dir / "unused.json"),
            }
            cmd = [sys.executable, __file__, "--worker", label, f"{seq}x{batch}", row["script"], str(cfg), *overrides]
            print(f"\n>>> STARTING 1xH200 {label} (steps={steps}, tree={trees[side]})", flush=True)
            print(
                f"[driver] worker env: CUDA_LAUNCH_BLOCKING={env.get('CUDA_LAUNCH_BLOCKING', 'unset')} "
                f"HALO_MUSE_GLIMMER_FUSED_MLP={env.get('HALO_MUSE_GLIMMER_FUSED_MLP', 'unset')} "
                f"HALO_MUSE_GLIMMER_FUSED_NORM={env.get('HALO_MUSE_GLIMMER_FUSED_NORM', 'unset')} "
                f"HALO_MUSE_GLIMMER_GC_OFF_MAX_TOKENS={env.get('HALO_MUSE_GLIMMER_GC_OFF_MAX_TOKENS', 'unset')}",
                flush=True,
            )
            t0 = time.monotonic()
            proc = subprocess.run(
                cmd, cwd=trees[side], env=env, text=True, stderr=subprocess.STDOUT, stdout=subprocess.PIPE, check=False
            )
            out = proc.stdout or ""
            for line in out.splitlines():
                if any(
                    k in line
                    for k in (
                        "=== PROFILE",
                        "steps_4_6_ms",
                        "losses_all=",
                        "[STEP1 POST-CLIP",
                        "frac=",
                        "[CUPTI",
                        "  --- ",
                        "exposed=",
                        "| calls=",
                        "GiB |",
                        "[VRAM LEDGER",
                        "Liger Kernel",
                        "Registered attention",
                        "AdamWBF16 optimizer",
                        "MuseGlimmerGC-OFF",
                    )
                ):
                    print(line, flush=True)
            wall = time.monotonic() - t0
            if proc.returncode != 0:
                oom = bool(OOM_PATTERN.search(out))
                print(f"<<< FINISHED {label} rc={proc.returncode} oom={oom} wall={wall:.1f}s", flush=True)
                _print_oom_lines(out)
                # An async CUDA error can print its message anywhere in the merged stream, outside the
                # traceback window — surface every symptom line unconditionally.
                for line in out.splitlines():
                    if any(
                        k in line
                        for k in (
                            "CUDA error",
                            "illegal memory",
                            "device-side assert",
                            "misaligned",
                            "Xid",
                            "uncorrectable",
                        )
                    ):
                        print("  --- CUDA-SYMP: " + line[:300], flush=True)
            else:
                print(f"<<< FINISHED {label} rc=0 wall={wall:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--worker":
        raise SystemExit(_run_worker(sys.argv[2:]))
    raise SystemExit(_run_driver(sys.argv[1], sys.argv[2]))

"""Unit tests for pipeline/sft_adapter_root.py (stdlib only; run: py ft_meta/pipeline/test_sft_adapter_root_units.py)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import sft_adapter_root as sar


def _ckpt(run_dir: Path, step: int, max_steps: int, *, complete: bool = True) -> Path:
    path = run_dir / f"checkpoint-{step}"
    path.mkdir(parents=True)
    (path / "adapter_config.json").write_bytes(json.dumps({"r": 64, "step": step}).encode())
    (path / "adapter_model.safetensors").write_bytes(b"W" + str(step).encode())
    if complete:
        (path / "trainer_state.json").write_text(json.dumps({"global_step": step, "max_steps": max_steps}))
    return path


class FinalAdapterTests(unittest.TestCase):
    def test_picks_highest_complete_checkpoint(self):
        with tempfile.TemporaryDirectory() as td:
            run = Path(td)
            _ckpt(run, 100, 200)
            _ckpt(run, 200, 200)
            _ckpt(run, 300, 300, complete=False)  # a save that never committed is never picked
            self.assertEqual(sar.pick_final_checkpoint(run).name, "checkpoint-200")

    def test_resolves_final_step_with_payload_sizes(self):
        with tempfile.TemporaryDirectory() as td:
            run = Path(td)
            _ckpt(run, 100, 200)
            _ckpt(run, 200, 200)
            (run / "README.md").write_text("TRL's run card at the root, not the adapter's")
            result = sar.resolve(run)
            self.assertTrue(result["ok"])
            self.assertEqual(result["exit"], 0)
            self.assertFalse(result["stale"])
            self.assertEqual(result["checkpoint"], "checkpoint-200")
            self.assertEqual((result["global_step"], result["max_steps"]), (200, 200))
            self.assertEqual(Path(result["adapter_dir"]), (run / "checkpoint-200").resolve())
            self.assertEqual(sorted(result["bytes"]), sorted(sar.REQUIRED))
            # nothing is ever copied: the root's README.md is untouched and no adapter files appear there
            self.assertFalse((run / "adapter_config.json").exists())
            self.assertFalse((run / "adapter_model.safetensors").exists())
            self.assertEqual((run / "README.md").read_text(), "TRL's run card at the root, not the adapter's")

    def test_stale_final_checkpoint_exits_4(self):
        with tempfile.TemporaryDirectory() as td:
            run = Path(td)
            _ckpt(run, 100, 200)
            result = sar.resolve(run)
            self.assertTrue(result["ok"])
            self.assertEqual(result["exit"], 4)
            self.assertTrue(result["stale"])
            self.assertEqual(result["global_step"], 100)

    def test_no_complete_checkpoint_exits_5(self):
        with tempfile.TemporaryDirectory() as td:
            run = Path(td)
            self.assertEqual(sar.resolve(run)["exit"], 5)
            _ckpt(run, 100, 200, complete=False)
            self.assertEqual(sar.resolve(run)["exit"], 5)

    def test_checkpoint_missing_weights_exits_5(self):
        with tempfile.TemporaryDirectory() as td:
            run = Path(td)
            (_ckpt(run, 100, 100) / "adapter_model.safetensors").unlink()
            result = sar.resolve(run)
            self.assertFalse(result["ok"])
            self.assertEqual(result["exit"], 5)

    def test_unreadable_state_exits_5(self):
        with tempfile.TemporaryDirectory() as td:
            run = Path(td)
            (_ckpt(run, 100, 100) / "trainer_state.json").write_text("not json")
            self.assertEqual(sar.resolve(run)["exit"], 5)

    def test_negative_max_steps_is_not_stale(self):
        with tempfile.TemporaryDirectory() as td:
            run = Path(td)
            _ckpt(run, 7, -1)
            self.assertEqual(sar.resolve(run)["exit"], 0)

    def test_list_cli(self):
        import contextlib
        import io

        with tempfile.TemporaryDirectory() as td:
            run = Path(td)
            _ckpt(run, 69, 138)
            _ckpt(run, 138, 138)
            _ckpt(run, 120, 138, complete=False)  # a save that never committed is not listed
            found = sar.list_checkpoints(run)
            self.assertEqual([c["checkpoint"] for c in found], ["checkpoint-69", "checkpoint-138"])  # lowest step first
            self.assertEqual(found[-1]["adapter_dir"], str((run / "checkpoint-138").resolve()))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = sar.main(["--run-dir", str(run), "--list"])
            self.assertEqual(rc, 0)
            payload = json.loads(out.getvalue().split("FINAL_ADAPTERS:", 1)[1])
            self.assertEqual([c["global_step"] for c in payload], [69, 138])
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc = sar.main(["--run-dir", str(run / "nope"), "--list"])
            self.assertEqual((rc, "FINAL_ADAPTER_FAILED" in err.getvalue()), (5, True))

    def test_list_refuses_print_dir_and_write_pointer(self):
        import contextlib
        import io

        with tempfile.TemporaryDirectory() as td:
            run = Path(td)
            _ckpt(run, 69, 69)
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as raised:
                with contextlib.redirect_stdout(out):
                    sar.main(["--run-dir", str(run), "--list", "--print-dir"])
            self.assertEqual(raised.exception.code, 2)  # argparse: mutually exclusive
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc = sar.main(["--run-dir", str(run), "--list", "--write-pointer"])
            self.assertEqual(rc, 2)
            self.assertIn("--list cannot be combined", err.getvalue())
            self.assertFalse((run / sar.POINTER).exists())

    def test_cli_print_dir_and_pointer(self):
        import contextlib
        import io

        with tempfile.TemporaryDirectory() as td:
            run = Path(td)
            _ckpt(run, 100, 100)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = sar.main(["--run-dir", str(run), "--print-dir"])
            self.assertEqual(rc, 0)
            self.assertEqual(Path(out.getvalue().strip()), (run / "checkpoint-100").resolve())
            self.assertFalse((run / sar.POINTER).exists())
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = sar.main(["--run-dir", str(run), "--write-pointer"])
            self.assertEqual(rc, 0)
            self.assertTrue(out.getvalue().startswith("FINAL_ADAPTER: {"))
            pointer = json.loads((run / sar.POINTER).read_text(encoding="utf-8"))
            self.assertEqual((pointer["global_step"], pointer["max_steps"], pointer["checkpoint"]), (100, 100, "checkpoint-100"))
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc = sar.main(["--run-dir", str(run / "nope"), "--print-dir"])
            self.assertEqual(rc, 5)
            self.assertIn("FINAL_ADAPTER_FAILED", err.getvalue())


if __name__ == "__main__":
    unittest.main(verbosity=2)

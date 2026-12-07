import contextlib, hashlib, http.server, io, json, os, pathlib, shutil, socket, subprocess, sys, tempfile, threading, time, types, unittest
from unittest import mock
import yaml
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import eval_model_cli, eval_ops, run_grpo_full

SIZE = run_grpo_full.EXPECTED_SIZE
CKPTS = ("checkpoint-25", "checkpoint-50", "checkpoint-75")


def committed(*ckpts, tmp=()):
    f = {f"{c}/model.safetensors": SIZE for c in ckpts}
    f.update({f"{c}/tokenizer.json": 11000000 for c in ckpts})
    f.update({t: SIZE for t in tmp})
    return f


class GrpoPipelineTests(unittest.TestCase):
    def _mock_list(self, warm_ok=True, out_files=None):
        def fn(pfx):
            if "light-v2/checkpoint-12" in pfx:
                return {"model.safetensors": SIZE, "tokenizer.json": 11000000} if warm_ok else {"model.safetensors": 123}
            return dict(out_files or {})
        return fn

    def _hooks(self, events, list_seq, wait_stage="COMPLETED", wait_raises=False, logs_raise_first=True, inspect=None):
        t = {"v": 0.0}

        def fake_time():
            t["v"] += 1.0
            return t["v"]

        def fake_run(**kw):
            jid = "srv00001" if "vllm" in kw["name"] else "trn00001"
            events.append(f"run:{jid}")
            return types.SimpleNamespace(id=jid, url=f"http://{jid}")

        def fake_inspect(job_id):
            if inspect:
                return inspect(job_id)
            return types.SimpleNamespace(status=types.SimpleNamespace(stage="RUNNING"))

        n = {"srv": 0}

        def fake_logs(job_id):
            if job_id == "srv00001":
                n["srv"] += 1
                if logs_raise_first and n["srv"] == 1:
                    raise RuntimeError("SCHEDULING: logs not available yet")  # the real SDK in the first seconds
                return ["INFO: Application startup complete."]
            return ["step 75 done"]

        it = iter(list_seq)

        def fake_list(pfx):
            events.append("poll")
            x = next(it)
            if isinstance(x, Exception):
                raise x
            return x

        def fake_wait(job_id, timeout):
            events.append(f"wait:{job_id}")
            if wait_raises:
                raise RuntimeError("boom")
            return types.SimpleNamespace(status=types.SimpleNamespace(stage=wait_stage), durations={"running_secs": 10})

        return {"run_job": fake_run, "inspect_job": fake_inspect, "fetch_job_logs": fake_logs,
                "cancel_job": lambda job_id: events.append(f"cancel:{job_id}"), "wait_for_job": fake_wait,
                "sync_job_volume": lambda s, m, **kw: f"vol:{m}", "list_fn": fake_list, "time": fake_time, "sleep": lambda _: None}

    # ---- preflight ----------------------------------------------------------------------------------------
    def test_preflight_passes_all_three_hardened_configs(self):
        for arm in ("det", "base_det"):
            args = run_grpo_full.parse_args(["--arm", arm, "--dry-run"])
            plan = run_grpo_full.preflight_and_build(run_grpo_full.ARMS[arm], args, self._mock_list())
            self.assertNotIn("--generation-config", plan["server_spec"]["command"])  # training server = Halo's recipe flags
            self.assertEqual(plan["server_spec"]["env"]["HF_HOME"], "/outputs/hf")
            self.assertNotIn("_", plan["group"])
            self.assertNotIn("_", plan["server_spec"]["name"])
            self.assertNotIn("_", plan["trainer_spec"]["name"])
            self.assertEqual(plan["trainer_spec"]["env"]["HALO_DATASET_NUM_PROC"], "1")
            self.assertEqual(plan["expected_ckpts"], list(CKPTS))
            self.assertNotIn("secrets", plan["trainer_spec"])
            self.assertEqual(plan["model_path"], yaml.safe_load(run_grpo_full.ARMS[arm].read_text(encoding="utf-8"))["model_name_or_path"])
        self.assertEqual(run_grpo_full.preflight_and_build(run_grpo_full.ARMS["det"], run_grpo_full.parse_args(["--arm", "det"]), self._mock_list())["warm_prefix"],
                         "checkpoints/sft-qwen3-4b-ops-light-v2/checkpoint-12/")
        self.assertIsNone(run_grpo_full.preflight_and_build(run_grpo_full.ARMS["base_det"], run_grpo_full.parse_args(["--arm", "base_det"]), self._mock_list())["warm_prefix"])
        old = os.environ.get("WHITECIRCLE_API_KEY")
        os.environ["WHITECIRCLE_API_KEY"] = "wc-mock-test"
        try:
            args = run_grpo_full.parse_args(["--arm", "hybrid", "--allow-whitecircle", "--dry-run"])
            plan = run_grpo_full.preflight_and_build(run_grpo_full.ARMS["hybrid"], args, self._mock_list())
            self.assertIn("WHITECIRCLE_API_KEY", plan["trainer_spec"]["secrets"])
            self.assertNotIn("WHITECIRCLE_API_KEY", plan["trainer_spec"]["env"])
        finally:
            if old is None:
                os.environ.pop("WHITECIRCLE_API_KEY", None)
            else:
                os.environ["WHITECIRCLE_API_KEY"] = old

    def test_preflight_refuses_defects(self):
        args_det = run_grpo_full.parse_args(["--arm", "det"])
        with self.assertRaises(AssertionError):
            run_grpo_full.preflight_and_build(run_grpo_full.ARMS["det"], args_det, self._mock_list(out_files={"log/run.log": 100}))
        with self.assertRaises(AssertionError):
            run_grpo_full.preflight_and_build(run_grpo_full.ARMS["det"], args_det, self._mock_list(warm_ok=False))
        args_hyb = run_grpo_full.parse_args(["--arm", "hybrid"])
        with self.assertRaises(AssertionError):
            run_grpo_full.preflight_and_build(run_grpo_full.ARMS["hybrid"], args_hyb, self._mock_list())

    def test_preflight_refuses_a_format_regex_that_rejects_known_good_targets(self):
        """A doubled quote in cited_evidence (\"E\\d{2}\"\"{0,3}) scored every 2+-citation completion as a format failure
        for a whole paid run. The preflight must refuse any pattern that does not accept the SFT targets."""
        base = yaml.safe_load(run_grpo_full.ARMS["det"].read_text(encoding="utf-8"))
        args = run_grpo_full.parse_args(["--arm", "det", "--dry-run"])
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / "grpo_qwen3_4b_ops_det.yaml"
            cfg = json.loads(json.dumps(base)); cfg["rewards"][1]["pattern"] = base["rewards"][1]["pattern"].replace('"E\\d{2}"(?:', '"E\\d{2}""(?:')
            p.write_text(yaml.safe_dump(cfg), encoding="utf-8")
            with self.assertRaisesRegex(AssertionError, "format pattern accepts only"):
                run_grpo_full.preflight_and_build(p, args, self._mock_list())
            run_grpo_full.preflight_and_build(run_grpo_full.ARMS["det"], args, self._mock_list())   # the real one passes

    def test_preflight_accepts_versioned_grpo_datasets_only(self):
        """The launcher's dataset assertion once read `endswith("grpo_train_v2.jsonl")`; a v3 set would have been
        refused by the preflight itself. Now: any grpo_train_vN.jsonl, nothing else."""
        base = yaml.safe_load(run_grpo_full.ARMS["det"].read_text(encoding="utf-8"))
        args = run_grpo_full.parse_args(["--arm", "det", "--dry-run"])
        with tempfile.TemporaryDirectory() as tmp:
            for ds, ok in (("grpo_train_v2.jsonl", True), ("grpo_train_v3.jsonl", True), ("grpo_train_v10.jsonl", True),
                           ("sft_train.jsonl", False), ("grpo_train.jsonl", False), ("eval_ood_120.jsonl", False)):
                cfg = json.loads(json.dumps(base)); cfg["dataset"] = f"/pipeline/data/{ds}"
                p = pathlib.Path(tmp) / "grpo_qwen3_4b_ops_det.yaml"; p.write_text(yaml.safe_dump(cfg), encoding="utf-8")
                if ok:
                    self.assertEqual(run_grpo_full.preflight_and_build(p, args, self._mock_list())["tag"], "det")
                else:
                    with self.assertRaises(AssertionError, msg=f"{ds} must be refused"):
                        run_grpo_full.preflight_and_build(p, args, self._mock_list())

    def test_preflight_mirrors_halo_refusals_not_design_choices(self):
        """Halo refuses these at launch (grpo_rules.py:124-157); the launcher refuses them at $0. Dropping the floor or
        the balance is the config's decision and must still launch."""
        base = yaml.safe_load(run_grpo_full.ARMS["det"].read_text(encoding="utf-8"))
        args = run_grpo_full.parse_args(["--arm", "det", "--dry-run"])

        def check(mutate, expect_refusal):
            cfg = json.loads(json.dumps(base))
            mutate(cfg)
            with tempfile.TemporaryDirectory() as tmp:
                p = pathlib.Path(tmp) / "grpo_qwen3_4b_ops_det.yaml"
                p.write_text(yaml.safe_dump(cfg), encoding="utf-8")
                if expect_refusal:
                    with self.assertRaises(AssertionError, msg=f"expected a refusal for {mutate}"):
                        run_grpo_full.preflight_and_build(p, args, self._mock_list())
                else:
                    plan = run_grpo_full.preflight_and_build(p, args, self._mock_list())
                    self.assertEqual(plan["tag"], "det")

        check(lambda c: c.__setitem__("scale_rewards", "none"), True)            # inert floor
        check(lambda c: c.__setitem__("off_policy_mask_threshold", 0.5), True)   # off-policy mask under balance
        check(lambda c: c.__setitem__("top_entropy_quantile", 0.2), True)        # entropy mask under balance
        check(lambda c: c.__setitem__("loss_type", "grpo"), True)                # not a token-sum loss
        check(lambda c: c.__setitem__("balance_token_mass", False), False)       # the config's call
        check(lambda c: c.__setitem__("scale_rewards_std_floor", 0), False)      # the config's call
        check(lambda c: None, False)

    # ---- bucket listing and the commit verifier ----------------------------------------------------------
    def test_list_bucket_files_retries_transient_empty(self):
        class F:
            def __init__(self, path, size):
                self.path, self.size, self.type = path, size, "file"

        calls = {"n": 0}

        def tree(bucket, **kw):
            calls["n"] += 1
            return [] if calls["n"] < 3 else [F("checkpoints/x/checkpoint-75/model.safetensors", SIZE)]

        with mock.patch.object(run_grpo_full, "BucketFile", F), mock.patch("time.sleep") as sl:
            out = run_grpo_full.list_bucket_files(types.SimpleNamespace(list_bucket_tree=tree), "checkpoints/x/")
        self.assertEqual(out, {"checkpoint-75/model.safetensors": SIZE})
        self.assertEqual((calls["n"], sl.call_count), (3, 2))
        with mock.patch("time.sleep") as sl:  # a genuinely empty prefix stays empty and stops after the retries
            self.assertEqual(run_grpo_full.list_bucket_files(types.SimpleNamespace(list_bucket_tree=lambda bucket, **kw: []), "checkpoints/none/"), {})
            self.assertEqual(sl.call_count, 2)

    def test_check_all_commit_requires_every_checkpoint(self):
        ok, per, files, tmps = run_grpo_full.check_all_commit(lambda p: committed(*CKPTS, tmp=("checkpoint-25/.tmpOld",)), "checkpoints/x/", CKPTS)
        self.assertTrue(ok)
        self.assertEqual(per, {c: True for c in CKPTS})
        self.assertEqual(tmps, ["checkpoint-25/.tmpOld"])  # a leftover .tmp beside a committed checkpoint is informational
        ok, per, _, _ = run_grpo_full.check_all_commit(lambda p: committed("checkpoint-75"), "checkpoints/x/", CKPTS)
        self.assertFalse(ok)
        self.assertEqual(per, {"checkpoint-25": False, "checkpoint-50": False, "checkpoint-75": True})
        ok, _, _, _ = run_grpo_full.check_all_commit(lambda p: {**committed("checkpoint-75"), "checkpoint-75/model.safetensors": SIZE - 1}, "checkpoints/x/", CKPTS)
        self.assertFalse(ok)  # one byte short is not committed

    def test_verifier_self_test(self):
        def lfn(pfx):
            if pfx == run_grpo_full.SELFTEST_COMMITTED[0]:
                return committed(run_grpo_full.SELFTEST_COMMITTED[1])
            return {"checkpoint-25/.tmplzYCBb": SIZE, "checkpoint-25/config.json": 1597}
        with contextlib.redirect_stdout(io.StringIO()) as so:
            st = run_grpo_full.verifier_self_test(lfn)
        self.assertEqual((st["positive_committed"], st["negative_not_committed"]), (True, True))
        self.assertIn("self-test OK", so.getvalue())

        def recovered(pfx):  # the smoke checkpoint was recovered: the negative case is void, not a failure
            return committed("checkpoint-25") if pfx == run_grpo_full.SELFTEST_UNCOMMITTED[0] else committed("checkpoint-12")
        with contextlib.redirect_stdout(io.StringIO()) as so:
            st = run_grpo_full.verifier_self_test(recovered)
        self.assertFalse(st["negative_not_committed"])
        self.assertIn("NEGATIVE case void", so.getvalue())
        with self.assertRaises(AssertionError):
            run_grpo_full.verifier_self_test(lambda pfx: {})  # positive case not committed -> do not launch

    # ---- orchestration ------------------------------------------------------------------------------------
    def test_orchestrate_survives_transient_errors_and_cancels_only_after_commit(self):
        events = []
        args = run_grpo_full.parse_args(["--arm", "det", "--poll-s", "0"])
        plan = run_grpo_full.preflight_and_build(run_grpo_full.ARMS["det"], args, self._mock_list())
        # poll 1: listing error; poll 2: only a .tmp; poll 3: all three checkpoints committed
        hooks = self._hooks(events, [RuntimeError("transient listing error"), {"checkpoint-75/.tmpX": SIZE}, committed(*CKPTS)])
        old = run_grpo_full.STAGE_DIR
        with tempfile.TemporaryDirectory() as tmp:
            run_grpo_full.STAGE_DIR = pathlib.Path(tmp) / "stage"
            try:
                args.log_dir = tmp
                res = run_grpo_full.orchestrate(plan, args, hooks)
            finally:
                run_grpo_full.STAGE_DIR = old
            self.assertTrue(res["committed"])
            self.assertLess(events.index("poll:") if "poll:" in events else events.index("poll"), events.index("cancel:srv00001"))
            self.assertEqual(events[-1], "cancel:srv00001")
            self.assertEqual(sorted(pathlib.Path(res["logs"][k]["path"]).name for k in res["logs"]),
                             ["grpo_det_server_srv00001.log", "grpo_det_trainer_trn00001.log"])
            stage = pathlib.Path(tmp) / "stage"
            self.assertTrue((stage / "configs" / "grpo_qwen3_4b_ops_det.yaml").is_file())
            self.assertTrue((stage / "data" / "grpo_train_v2.jsonl").is_file())
            self.assertTrue((stage / "eval_ops.py").is_file())
            self.assertFalse((stage / "results").exists())
            self.assertFalse(list(stage.rglob("__pycache__")))
            self.assertEqual(res["staged_files"], sum(1 for p in stage.rglob("*") if p.is_file()))

    def test_orchestrate_requires_every_checkpoint_and_prints_recovery(self):
        events = []
        args = run_grpo_full.parse_args(["--arm", "det", "--poll-s", "0", "--upload-timeout-s", "3"])
        plan = run_grpo_full.preflight_and_build(run_grpo_full.ARMS["det"], args, self._mock_list())
        only75 = committed("checkpoint-75", tmp=("checkpoint-25/.tmpABC",))
        hooks = self._hooks(events, [only75] * 6, logs_raise_first=False)
        err = io.StringIO()
        old = run_grpo_full.STAGE_DIR
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stderr(err):
            run_grpo_full.STAGE_DIR = pathlib.Path(tmp) / "stage"
            try:
                args.log_dir = tmp
                res = run_grpo_full.orchestrate(plan, args, hooks)
            finally:
                run_grpo_full.STAGE_DIR = old
        self.assertFalse(res["committed"])
        self.assertEqual(res["stage"], "COMPLETED")
        self.assertLess(events.count("poll"), 6)  # stopped at the timeout, not at the end of the fake sequence
        self.assertEqual(events[-1], "cancel:srv00001")  # and only then cancelled the server
        txt = err.getvalue()
        self.assertIn(f"hf buckets cp hf://buckets/{run_grpo_full.BUCKET}/{plan['out_prefix']}checkpoint-25/.tmpABC "
                      f"hf://buckets/{run_grpo_full.BUCKET}/{plan['out_prefix']}checkpoint-25/model.safetensors", txt)
        self.assertIn("no .tmp object under checkpoint-50/", txt)
        self.assertIn("light-v2/checkpoint-12", txt)  # where the tokenizer files come from

    def test_orchestrate_error_path_cancels_server_and_keeps_logs(self):
        events = []
        args = run_grpo_full.parse_args(["--arm", "det", "--poll-s", "0"])
        plan = run_grpo_full.preflight_and_build(run_grpo_full.ARMS["det"], args, self._mock_list())
        hooks = self._hooks(events, [], wait_raises=True, logs_raise_first=False)
        old = run_grpo_full.STAGE_DIR
        with tempfile.TemporaryDirectory() as tmp:
            run_grpo_full.STAGE_DIR = pathlib.Path(tmp) / "stage"
            try:
                args.log_dir = tmp
                with self.assertRaises(RuntimeError):
                    run_grpo_full.orchestrate(plan, args, hooks)
            finally:
                run_grpo_full.STAGE_DIR = old
            self.assertIn("cancel:srv00001", events)
            kept = sorted(p.name for p in pathlib.Path(tmp).glob("grpo_det_*_*.log"))
            self.assertEqual(kept, ["grpo_det_server_srv00001.log", "grpo_det_trainer_trn00001.log"])

    def test_resume_refuses_foreign_server(self):
        plan = run_grpo_full.preflight_and_build(run_grpo_full.ARMS["det"], run_grpo_full.parse_args(["--arm", "det"]), self._mock_list())

        def srv(group, aliases, model):
            def f(job_id):
                return types.SimpleNamespace(status=types.SimpleNamespace(stage="RUNNING"), network=types.SimpleNamespace(group=group, aliases=aliases),
                                             command=["vllm", "serve", model, "--port", "8000"])
            return f

        for inspect, needle in ((srv("ops-grpo-smoke-v2", ["vllm"], plan["model_path"]), "network group"),
                                (srv(plan["group"], ["api"], plan["model_path"]), "aliases"),
                                (srv(plan["group"], [], plan["model_path"]), "aliases"),            # no alias claimed
                                (srv(None, ["vllm"], plan["model_path"]), "network group"),         # started without network_group=
                                (srv(plan["group"], ["vllm"], "/outputs/checkpoints/other"), "needs")):
            events = []
            args = run_grpo_full.parse_args(["--arm", "det", "--poll-s", "0", "--server-job-id", "srv00001"])
            with self.assertRaisesRegex(RuntimeError, needle):
                run_grpo_full.orchestrate(plan, args, self._hooks(events, [], inspect=inspect, logs_raise_first=False))
            self.assertFalse([e for e in events if e.startswith("run:")])  # nothing submitted
        # a server that already reached a terminal stage (DELETED here) is refused by the readiness loop, by the enum
        events = []
        args = run_grpo_full.parse_args(["--arm", "det", "--poll-s", "0", "--server-job-id", "srv00001"])
        gone = types.SimpleNamespace(status=types.SimpleNamespace(stage=run_grpo_full.JobStage.DELETED),
                                     network=types.SimpleNamespace(group=plan["group"], aliases=["vllm"]),
                                     command=["vllm", "serve", plan["model_path"]])
        hooks = self._hooks(events, [], inspect=lambda job_id: gone, logs_raise_first=False)
        hooks["fetch_job_logs"] = lambda job_id: [""]  # no readiness marker in a dead server's log
        with tempfile.TemporaryDirectory() as tmp:  # the finally still saves logs: keep them out of pipeline/results/
            args.log_dir = tmp
            with self.assertRaisesRegex(RuntimeError, "terminated early: DELETED"):
                run_grpo_full.orchestrate(plan, args, hooks)
        self.assertIn("cancel:srv00001", events)  # and the server cancel still ran
        events = []
        args = run_grpo_full.parse_args(["--arm", "det", "--poll-s", "0", "--server-job-id", "srv00001"])
        old = run_grpo_full.STAGE_DIR
        with tempfile.TemporaryDirectory() as tmp:
            run_grpo_full.STAGE_DIR = pathlib.Path(tmp) / "stage"
            try:
                args.log_dir = tmp
                res = run_grpo_full.orchestrate(plan, args, self._hooks(events, [committed(*CKPTS)], inspect=srv(plan["group"], ["vllm"], plan["model_path"]), logs_raise_first=False))
            finally:
                run_grpo_full.STAGE_DIR = old
        self.assertTrue(res["committed"])
        self.assertNotIn("run:srv00001", events)  # the running server is reused, not resubmitted
        self.assertIn("run:trn00001", events)

    # ---- credentials, account gate --------------------------------------------------------------------------
    def test_build_hooks_binds_one_token_to_every_call(self):
        h = run_grpo_full.build_hooks("hf_test_token", lambda p: {})
        for name in ("run_job", "inspect_job", "fetch_job_logs", "cancel_job", "wait_for_job", "sync_job_volume"):
            self.assertIs(h[name].func, getattr(run_grpo_full, name))
            self.assertEqual(h[name].keywords, {"token": "hf_test_token"})
        self.assertEqual(h["sleep"](0), None)

    def test_active_jobs_filter(self):
        """Stages come from the installed JobStage (SCHEDULING/RUNNING live; COMPLETED/CANCELED/ERROR/DELETED terminal);
        an unknown raw stage or a missing status counts as live, never as finished."""
        J = run_grpo_full.JobStage
        jobs = [types.SimpleNamespace(id="run", status=types.SimpleNamespace(stage=J.RUNNING), docker_image="x"),
                types.SimpleNamespace(id="sch", status=types.SimpleNamespace(stage=J.SCHEDULING), docker_image="x"),
                types.SimpleNamespace(id="done", status=types.SimpleNamespace(stage=J.COMPLETED), docker_image="x"),
                types.SimpleNamespace(id="del", status=types.SimpleNamespace(stage=J.DELETED), docker_image="x"),
                types.SimpleNamespace(id="unk", status=types.SimpleNamespace(stage="queued"), docker_image=None),
                types.SimpleNamespace(id="nostatus", status=None, docker_image=None)]
        act = run_grpo_full.active_jobs(types.SimpleNamespace(list_jobs=lambda: jobs))
        self.assertEqual([j["id"] for j in act], ["run", "sch", "unk", "nostatus"])
        self.assertEqual([j["stage"] for j in act], ["RUNNING", "SCHEDULING", "QUEUED", "<no status>"])

    def test_stage_name_and_live_sets_come_from_the_installed_enum(self):
        J = run_grpo_full.JobStage
        self.assertEqual(run_grpo_full.stage_name(J.RUNNING), "RUNNING")  # str(JobStage.RUNNING) is 'JobStage.RUNNING'
        self.assertEqual(run_grpo_full.TERMINAL_STAGES, tuple(s.value for s in run_grpo_full.TERMINAL_JOB_STAGES))
        self.assertIn("SCHEDULING", [s.value for s in J])
        self.assertTrue(run_grpo_full.is_live(J.SCHEDULING))
        self.assertTrue(run_grpo_full.is_live("PENDING"))  # unknown to this SDK: assume live
        self.assertTrue(run_grpo_full.is_live(None))
        for t in run_grpo_full.TERMINAL_JOB_STAGES:
            self.assertFalse(run_grpo_full.is_live(t))

    # ---- eval_model_cli ------------------------------------------------------------------------------------
    def test_run_suffix_and_planned_runs(self):
        self.assertEqual(eval_model_cli.run_suffix(0.7, 3), "t07_3seed")
        self.assertEqual(eval_model_cli.run_suffix(0.7, 2), "t07_2seed")
        self.assertEqual(eval_model_cli.run_suffix(1.0, 3), "t10_3seed")
        self.assertEqual(eval_model_cli.run_suffix(0.0, 1), "t00_greedy")
        self.assertEqual(eval_model_cli.run_suffix(0.0, 2), "t00_2seed")
        self.assertEqual([r[0] for r in eval_model_cli.planned_runs("ops", (42, 137), 0.7, False)], ["t07_2seed", "t00_greedy"])
        self.assertEqual([r[0] for r in eval_model_cli.planned_runs("ops", (42, 137, 2026), 1.0, True)], ["t10_3seed"])
        self.assertEqual([r[0] for r in eval_model_cli.planned_runs("canary", (42, 137, 2026), 0.7, False)], ["t00_greedy"])

    def test_is_local_path_and_sharded_preflight(self):
        self.assertFalse(eval_model_cli.is_local_path("Qwen/Qwen3-4B-Instruct-2507"))
        self.assertTrue(eval_model_cli.is_local_path("/outputs/checkpoints/x"))
        self.assertTrue(eval_model_cli.is_local_path("C:\\ckpt"))
        self.assertTrue(eval_model_cli.is_local_path("../ckpt"))
        self.assertTrue(eval_model_cli.is_local_path("checkpoints/grpo/x"))
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / "ckpt"
            p.mkdir()
            self.assertTrue(eval_model_cli.is_local_path(str(p)))
            for f in ("config.json", "tokenizer.json", "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"):
                (p / f).write_text("x", encoding="utf-8")
            eval_model_cli.preflight_arms([("a", str(p))])  # a sharded checkpoint is valid
            (p / "model-00002-of-00002.safetensors").unlink()
            eval_model_cli.preflight_arms([("a", str(p))])
            (p / "tokenizer.json").unlink()
            with self.assertRaises(AssertionError):
                eval_model_cli.preflight_arms([("a", str(p))])  # the Dec 1 light-eval failure, caught before any GPU start
            (p / "model-00001-of-00002.safetensors").unlink()
            with self.assertRaises(AssertionError):
                eval_model_cli.preflight_arms([("a", str(p))])

    def test_terminate_reaps_the_process(self):
        proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        t0 = time.time()
        eval_model_cli._terminate(proc)
        self.assertIsNotNone(proc.poll())
        self.assertLess(time.time() - t0, 25)

    def test_start_vllm_fails_loud_without_vllm(self):
        with mock.patch("shutil.which", return_value=None), mock.patch("importlib.util.find_spec", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "vllm-0.32.0-1.3.0"):
                eval_model_cli.start_vllm("Qwen/Qwen3-4B-Instruct-2507", "base", pathlib.Path(tempfile.gettempdir()) / "x.log", 8000)

    def test_wait_port_free(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
            s.listen(1)
            t0 = time.time()
            self.assertFalse(eval_model_cli._wait_port_free(port, 1.5))  # bound: gives up at the timeout, not before
            self.assertGreaterEqual(time.time() - t0, 1.5)
        self.assertTrue(eval_model_cli._wait_port_free(port, 10))  # released

    def _serve_data(self, td, files, sha_override=None, rows_override=None):
        """Serve copies of real suite files over plain HTTP (no auth), with a published sha256.json -- the judges'
        conditions: anonymous, stdlib, nothing installed."""
        src = run_grpo_full.PIPE / "data"
        srv_dir = td / "served"; srv_dir.mkdir()
        sha = {}
        for fn in files:
            lines = [l for l in (src / fn).read_text(encoding="utf-8").splitlines() if l.strip()]
            if rows_override and fn in rows_override:
                lines = lines[:rows_override[fn]]
            (srv_dir / fn).write_text("\n".join(lines) + "\n", encoding="utf-8")
            sha[fn] = hashlib.sha256((srv_dir / fn).read_bytes()).hexdigest()
        if sha_override:
            sha.update(sha_override)
        (srv_dir / "sha256.json").write_text(json.dumps(sha), encoding="utf-8")
        handler = lambda *a, **k: http.server.SimpleHTTPRequestHandler(*a, directory=str(srv_dir), **k)
        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        return httpd, f"http://127.0.0.1:{httpd.server_port}/"

    def _mock_vllm(self, td, suites):
        """A mock OpenAI endpoint that returns each item's oracle completion for model 'tuned' (pass 1.0)."""
        by = {}
        for fn in suites:
            for l in (run_grpo_full.PIPE / "data" / fn).read_text(encoding="utf-8").splitlines():
                if l.strip():
                    it = json.loads(l)
                    key = it["prompt"][-1]["content"] if isinstance(it.get("prompt"), list) else it["prompt"]
                    by[key] = it.get("oracle_completion") or it.get("params", {}).get("expected", "OK")
        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a): pass
            def do_GET(self):
                if self.path.endswith("/models"):
                    self.send_response(200); self.end_headers()
                    self.wfile.write(json.dumps({"data": [{"id": "tuned"}]}).encode())
                else:
                    self.send_response(404); self.end_headers()
            def do_POST(self):
                req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                txt = by.get(req["messages"][-1]["content"], "ok") if req["model"] == "tuned" else "wrong"
                self.send_response(200); self.end_headers()
                self.wfile.write(json.dumps({"choices": [{"message": {"content": txt}}]}).encode())
        vllm = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=vllm.serve_forever, daemon=True).start()
        return vllm, f"http://127.0.0.1:{vllm.server_port}/v1"

    def test_launcher_bare_call_never_submits(self):
        """Until 2026-12-02 run_grpo_full.py had only --dry-run, so a bare call was LIVE and a bare wrapper call
        believed to be dry launched a ~$1.8 job. Bare and --dry-run must never reach orchestrate; only --submit may."""
        cfg = run_grpo_full.ARMS["det"]
        calls = []
        def fake_orchestrate(plan, args, hooks):
            calls.append(args.submit); return {"stage": "COMPLETED", "committed": True, "logs": {}, "staged_files": 0}
        with mock.patch.object(run_grpo_full, "load_hf_token", return_value="hf_test_token"), \
             mock.patch.object(run_grpo_full, "HfApi", return_value=types.SimpleNamespace()), \
             mock.patch.object(run_grpo_full, "list_bucket_files", return_value={}), \
             mock.patch.object(run_grpo_full, "active_jobs", return_value=[]), \
             mock.patch.object(run_grpo_full, "preflight_and_build", return_value={"tag": "det", "group": "g", "out_prefix": "p/", "expected_ckpts": ["checkpoint-25"], "has_wc": False, "trainer_spec": {}, "server_spec": {}}), \
             mock.patch.object(run_grpo_full, "verifier_self_test", return_value={"positive_committed": True, "negative_not_committed": True}), \
             mock.patch.object(run_grpo_full, "build_hooks", return_value={}), \
             mock.patch.object(run_grpo_full, "orchestrate", side_effect=fake_orchestrate), \
             contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(run_grpo_full.main(["--config", str(cfg)]), 0)                       # bare: dry
            self.assertEqual(run_grpo_full.main(["--config", str(cfg), "--dry-run"]), 0)          # explicit dry
            self.assertEqual(calls, [], "a bare or --dry-run call must never launch")
            self.assertEqual(run_grpo_full.main(["--config", str(cfg), "--submit", "--dry-run"]), 2)   # refused
            self.assertEqual(run_grpo_full.main(["--config", str(cfg), "--submit"]), 0)          # the word
            self.assertEqual(calls, [True], "only --submit launches")

    def test_hub_upload_model_plan_default(self):
        """The model-repo packet: nothing happens without --go; an incomplete checkpoint, a bad card or an occupied repo
        is refused before any mutation; under --go exactly the listed files are uploaded with the card as README.md and
        every file's Hub identity is compared; --public passes only with license apache-2.0 and the base model."""
        import hashlib, shutil
        hub_dir = run_grpo_full.PIPE.parent / "hub"
        if not (hub_dir / "hub_upload_model.py").is_file():
            self.skipTest("operator-only sibling hub/hub_upload_model.py not bundled in ops_evidence_v1")
        sys.path.insert(0, str(hub_dir))
        import hub_upload_model as U
        from huggingface_hub import BucketFile
        ck = "checkpoints/grpo-det-smoke-light12-v2/checkpoint-25/"
        ents = {"model.safetensors": 8000, "tokenizer.json": 500, "config.json": 100, "generation_config.json": 20, "tokenizer_config.json": 30, "chat_template.jinja": 40, "README.md": 21, "trainer_state.json": 60, ".tmpLEFTOVER": 8044982080}
        calls, state = [], {"files": dict(ents), "repo_files": 0, "license": "apache-2.0", "base_model": U.BASE_MODEL}

        class FakeApi:
            def __init__(self, token=None): self.token = token
            def list_bucket_tree(self, b, prefix, recursive): return [BucketFile(type="file", path=prefix + k, size=v, xetHash=None) for k, v in state["files"].items()]   # API-shaped kwargs, per _buckets.py
            def repo_info(self, repo, repo_type):
                if not state["repo_files"]: raise RuntimeError("404")
                return types.SimpleNamespace(private=state.get("private", True), card_data={"license": state["license"], "base_model": state["base_model"]})
            def list_repo_files(self, repo, repo_type): return list(range(state["repo_files"]))
            def _validate_yaml(self, *a, **k): pass
            def download_bucket_files(self, b, files, raise_on_missing_files=False, token=None):
                for e, dst in files:
                    pathlib.Path(dst).parent.mkdir(parents=True, exist_ok=True); pathlib.Path(dst).write_bytes(b"x" * e.size)
            def create_repo(self, repo, **k): calls.append(("create_repo", repo, k.get("private")))
            def upload_folder(self, **k):
                staged = sorted(p.name for p in pathlib.Path(k["folder_path"]).iterdir())
                calls.append(("upload_folder", staged)); state["staged"] = {p.name: p for p in pathlib.Path(k["folder_path"]).iterdir()}
                state["repo_files"] = len(staged); return types.SimpleNamespace(commit_url="u", oid="0123456789abcdef")
            def list_repo_tree(self, repo, recursive, expand, repo_type, token):
                return [types.SimpleNamespace(path=n, lfs={"sha256": hashlib.sha256(p.read_bytes()).hexdigest()}, blob_id=None) for n, p in state["staged"].items()]
            def update_repo_settings(self, repo, **k): calls.append(("update_repo_settings", k.get("private"))); state["private"] = k.get("private")

        card = run_grpo_full.PIPE.parent / "hub" / "model_README_ckpt25.md"
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as st:
            st.enter_context(mock.patch.object(U, "STAGE_ROOT", pathlib.Path(tmp) / "stage"))
            st.enter_context(mock.patch.object(U, "HfApi", FakeApi))
            st.enter_context(mock.patch.object(U.R, "load_hf_token", return_value="hf_test_token"))
            buf = io.StringIO()
            run = lambda *a: U.main(list(a))
            # bare call: plan only, no mutation
            with contextlib.redirect_stdout(buf):
                self.assertEqual(run("--repo", "u/m"), 0)
            s = buf.getvalue(); self.assertIn("nothing done; add --go", s); self.assertIn("[plan] u/m <-", s)
            self.assertEqual(calls, [])
            # refusals, all before any mutation
            state["files"].pop("tokenizer.json")
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(run("--repo", "u/m", "--go"), 2)
            self.assertIn("lacks ['tokenizer.json']", err.getvalue())
            state["files"]["tokenizer.json"] = 500
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(run("--repo", "u/m", "--go", "--card", str(pathlib.Path(tmp) / "nope.md")), 2)
            self.assertIn("card missing", err.getvalue())
            self.assertEqual(calls, [])
            # --go: staged, uploaded, every identity compared
            with contextlib.redirect_stdout(buf):
                self.assertEqual(run("--repo", "u/m", "--go", "--card", str(card)), 0)
            s = buf.getvalue(); self.assertIn("identity mismatches: none", s); self.assertIn("repo is PRIVATE", s)
            self.assertEqual([c[0] for c in calls], ["create_repo", "upload_folder"]); self.assertTrue(calls[0][2] is True)
            staged = calls[1][1]
            self.assertIn("HALO_CHECKPOINT_README.md", staged)
            self.assertEqual(pathlib.Path(state["staged"]["README.md"]).read_bytes(), card.read_bytes())
            self.assertEqual(pathlib.Path(state["staged"]["HALO_CHECKPOINT_README.md"]).stat().st_size, 21)
            self.assertEqual(sorted(staged), sorted([*[k for k in state["files"] if not k.startswith(".")], "HALO_CHECKPOINT_README.md"]))
            self.assertNotIn(".tmpLEFTOVER", staged)                                  # the bucket's temp object is never staged
            self.assertIn("hidden objects left out: ['.tmpLEFTOVER']", s)
            # --public: passes with the mandated card; fails without the license tag
            calls.clear()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(run("--repo", "u/m", "--go", "--public", "--overwrite", "--card", str(card)), 0)
            self.assertEqual([c[0] for c in calls], ["create_repo", "upload_folder", "update_repo_settings"]); self.assertTrue(calls[2][1] is False)
            self.assertIn("[download] staging dir already holds", buf.getvalue())      # the second run reused the staging dir
            state["license"] = None
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(run("--repo", "u/m", "--go", "--public", "--overwrite", "--card", str(card)), 4)

    def test_modal_eval_rungs_with_fake_modal(self):
        """The Modal staircase against a fake app: the plan never calls Modal; a missing secret / Hub model is refused; rung 1
        execs `true` and terminates; rung 3 is capped at 120 s; rung 4 runs ckpt25 alone with seed 42; rung 5 fetches, execs the
        eval under the image's python3 at the paths where fetch wrote, pulls the outputs as a tar stream, verifies the
        manifest, summarizes and runs the pre-registered acceptance (the HF rows reproduce themselves -> PASS; v3 is shown
        with ckpt25's rows -> the rule says FAIL, informational)."""
        import run_modal_eval as M, hashlib, shutil, tarfile
        self.assertTrue(M.MODAL.is_file(), f"modal CLI path wrong: {M.MODAL}")
        ck = {"ckpt25": "checkpoints/grpo-det-smoke-light12-v2/checkpoint-25/", "v3": "checkpoints/grpo-det-v3-light12-v2/checkpoint-25/"}
        files = {"model.safetensors": 8000, "tokenizer.json": 500, "config.json": 100, "generation_config.json": 20, "tokenizer_config.json": 30, "chat_template.jinja": 40, ".tmpX": 8044982080}
        state = {"secret": False, "hub_ok": True, "remote": [], "sandbox": [], "out": {}}
        from huggingface_hub import BucketFile
        REPORT = ("== vllm import under the image python3 ==\nvllm 0.32.0 under python 3.12.3 /usr/bin/python3\n"
                  "== env names ==\nPATH HOME HF_HOME\n== end report ==\n")
        GPUREP = "== gpu ==\nNVIDIA H200 141GB\n== torch/cuda ==\ntorch 2.13.0 cuda_available True device NVIDIA H200\n== end gpu report ==\n"

        class FakeApi:
            def __init__(self, token=None): self.token = token
            def list_bucket_tree(self, b, prefix, recursive): return [BucketFile(type="file", path=prefix + k, size=v, xetHash=None) for k, v in files.items()] if prefix in ck.values() else []
            def model_info(self, repo, **k):
                if not state["hub_ok"]: raise RuntimeError("401")
                return types.SimpleNamespace(gated=None, sha="cdbee75f17c01a7cc4")

        def fake_cli(*a):
            if a == ("profile", "list"): return 0, " | Profile | Workspace |\n | * rooster-cogburn77 | rooster-cogburn77 |\n"
            if a == ("secret", "list", "--json"): return 0, json.dumps([{"name": "huggingface-secret"}] if state["secret"] else [{"name": "other-secret"}])
            raise AssertionError(a)

        class Boom:
            def __enter__(self): raise RuntimeError("InvalidError('Function disk request out of bounds')")
            def __exit__(self, *a): return False

        class FakeProc:
            def __init__(self, out, rc=0): self.stdout = types.SimpleNamespace(read=lambda: out); self.stderr = types.SimpleNamespace(read=lambda: b"" if isinstance(out, bytes) else ""); self.rc = rc
            def wait(self): return self.rc

        class FakeSandbox:
            def __init__(self, **kw): self.kw = kw; state["sandbox"].append(kw); self.terminated = False
            def exec(self, *cmd, timeout=None, env=None, text=True, **kw):
                state["remote"].append(("exec", cmd, timeout)); c = cmd[-1]
                if c == "true": return FakeProc(b"ok" if not text else "ok")
                if "== end gpu report ==" in c: return FakeProc(GPUREP.encode() if not text else GPUREP)
                if "== end report ==" in c: return FakeProc(REPORT.encode() if not text else REPORT)
                if "eval_model_cli.py" in c:
                    names = [x.split("=")[0] for x in c.split(" --arm ")[1:]]
                    suites = c.split("--suites ")[1].split()[0].split(","); seeds = c.split("--seeds ")[1].split()[0]
                    ref = run_grpo_full.PIPE / "results" / "ckpt25_vs_base_h200"; state["out"] = {}
                    for n in names:
                        for t in suites:
                            for suf in ("t07_3seed", "t00_greedy"):
                                p = ref / f"{n if n in ('base', 'ckpt25') else 'ckpt25'}_{t}_{suf}_rows.jsonl"
                                if p.exists(): state["out"][f"{n}_{t}_{suf.replace('3seed', f'{len(seeds.split(','))}seed')}_rows.jsonl"] = p.read_bytes()
                    state["out"]["MANIFEST.json"] = json.dumps({k: {"bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()} for k, b in state["out"].items()}).encode()
                    log = "[data] fetched 3 files anonymously from https://huggingface.co/datasets/RoosterCogburn77/ops-evidence-v1/resolve/main/ and verified each against the published sha256\n"
                    return FakeProc(log.encode() if not text else log)
                if "tar -cf - ." in c:
                    buf = io.BytesIO()
                    with tarfile.open(fileobj=buf, mode="w") as tf:
                        dot = tarfile.TarInfo("."); dot.type = tarfile.DIRTYPE; tf.addfile(dot)   # real `tar -cf - .` emits the `.` directory entry
                        for k, b in state["out"].items():
                            ti = tarfile.TarInfo(k); ti.size = len(b); tf.addfile(ti, io.BytesIO(b))
                    return FakeProc(buf.getvalue() if not text else buf.getvalue().decode())
                raise AssertionError(c[:80])
            def terminate(self): self.terminated = True

        fake_mod = types.ModuleType("modal_eval_app"); fake_mod.MOUNT, fake_mod.CKPT_DIR, fake_mod.APP_NAME = "/vol", "ckpt", "ops-evidence-eval"
        fake_mod.ENV_REPORT = 'echo "== end report =="'
        fake_mod.app = types.SimpleNamespace(run=lambda: contextlib.nullcontext() if not state.get("boom") else Boom())
        def fake_fetch(n, p):
            state["remote"].append(("fetch", n, p)); return {"files": {k: v for k, v in files.items() if not k.startswith(".")}, "downloaded": 6, "mismatch": [], "skipped": [".tmpX"], "hub": "2.5.0", "python": "3.14"}
        fake_mod.fetch = types.SimpleNamespace(remote=fake_fetch)
        fake_mod.open_sandbox = lambda **kw: FakeSandbox(**kw)
        def fake_exec_out(sbx, cmd, timeout=600, env=None, text=True):
            p = sbx.exec("bash", "-lc", cmd, timeout=timeout, env=env, text=text); out, err = p.stdout.read(), p.stderr.read(); return out, err, p.wait()
        fake_mod.exec_out = fake_exec_out
        pub = {fn: hashlib.sha256(b"data").hexdigest() for _, fn, _ in M.E.ALL_SUITES}
        fake_anon = lambda url, timeout=120: json.dumps(pub).encode() if url.endswith("sha256.json") else b"data"
        orig_tok = run_grpo_full.load_hf_token
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as st:
            td = pathlib.Path(tmp); (td / "data").mkdir()
            for t in ("ood120", "real30", "cf40", "canary100"): shutil.copy2(run_grpo_full.PIPE / "data" / next(f for tag, f, _ in M.E.ALL_SUITES if tag == t), td / "data" / next(f for tag, f, _ in M.E.ALL_SUITES if tag == t))
            st.enter_context(mock.patch.object(M, "PIPE", td)); st.enter_context(mock.patch.object(M, "modal_cli", fake_cli)); st.enter_context(mock.patch.object(M, "HfApi", FakeApi))
            st.enter_context(mock.patch.object(M, "image_public", lambda: None)); st.enter_context(mock.patch.object(M, "anonymous", fake_anon)); st.enter_context(mock.patch.dict(sys.modules, {"modal_eval_app": fake_mod}))
            run_grpo_full.load_hf_token = lambda: "hf_test_token_for_mock_only_123456"
            try:
                out, err = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err): rc = M.main(["--rung", "5", "--out", "t1"])
                self.assertEqual(rc, 2); self.assertIn("huggingface-secret` missing", err.getvalue()); self.assertEqual(state["remote"], [])
                state["secret"] = True
                with contextlib.redirect_stdout(out): rc = M.main(["--rung", "5", "--out", "t1"])
                self.assertEqual(rc, 0); self.assertIn("nothing ran; add --go --rung N", out.getvalue()); self.assertEqual(state["remote"], [])
                with contextlib.redirect_stdout(io.StringIO()): rc = M.main(["--go", "--rung", "1"])
                self.assertEqual(rc, 0); self.assertEqual(state["remote"], [("exec", ("bash", "-lc", "true"), 60)])
                self.assertNotIn("secrets", state["sandbox"][0]); self.assertFalse(state["sandbox"][0]["volumes"]); self.assertEqual(state["sandbox"][0]["timeout"], 120)
                state["hub_ok"] = False
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err): rc = M.main(["--go", "--rung", "5", "--out", "t2"])
                self.assertEqual(rc, 2); self.assertIn("hub model Qwen/Qwen3-4B-Instruct-2507: RuntimeError", err.getvalue())
                state["hub_ok"] = True
                out = io.StringIO()
                with contextlib.redirect_stdout(out): rc = M.main(["--go", "--rung", "5", "--out", "t3", "--suites", "ood120,real30,cf40,canary100"])   # canary100: greedy-only, rows keyed by `kind`
                s = out.getvalue(); self.assertEqual(rc, 0, s[-900:])
                self.assertEqual([c[:2] for c in state["remote"] if c[0] == "fetch"], [("fetch", "ckpt25"), ("fetch", "v3")])
                ev = next(c for c in state["remote"] if c[0] == "exec" and "eval_model_cli.py" in c[1][-1])[1][-1]
                self.assertIn("--arm base=Qwen/Qwen3-4B-Instruct-2507 --arm ckpt25=/vol/ckpt/ckpt25 --arm v3=/vol/ckpt/v3", ev); self.assertIn("--suites ood120,real30,cf40,canary100 --seeds 42,137,2026", ev)
                self.assertIn("HF_HOME=/vol/hf python3 /pipeline/eval_model_cli.py", ev); self.assertIn("--compare-against base", ev)
                self.assertIn("[PASS] reproduce HF H200: base ood120_t07_3seed 0.5611 vs 0.5611 (delta +0.0000", s); self.assertIn("[rule] v3:", s); self.assertIn("-> FAIL", s)
                self.assertIn("[paired] ckpt25 -> v3 ood120 t07: 0.9194 -> 0.9194 | delta +0.0000", s); self.assertNotIn("[FAIL]", s)
                self.assertTrue((td / "results" / "modal_H200_t3" / "MANIFEST.json").is_file()); self.assertTrue((td / "results" / "modal_H200_t3" / "_env_report.txt").is_file())
                state["sandbox"].clear()
                with contextlib.redirect_stdout(io.StringIO()): rc = M.main(["--go", "--rung", "3"])
                self.assertEqual(rc, 0); self.assertEqual(state["sandbox"][0]["gpu"], "H200"); self.assertEqual(state["sandbox"][0]["timeout"], 120); self.assertFalse(state["sandbox"][0]["volumes"])
                with contextlib.redirect_stdout(io.StringIO()): rc = M.main(["--go", "--rung", "4", "--out", "t4"])
                self.assertEqual(rc, 0)
                ev = [c for c in state["remote"] if c[0] == "exec" and "eval_model_cli.py" in c[1][-1]][-1][1][-1]
                self.assertIn("--arm ckpt25=/vol/ckpt/ckpt25 --suites ood120 --seeds 42 ", ev); self.assertIn("--compare-against ckpt25", ev)
            finally:
                run_grpo_full.load_hf_token = orig_tok

    def test_modal_app_runs_the_image_through_a_sandbox(self):
        """The REAL module: the only Python function is fetch() on Modal's slim image; the eval image is used through a Sandbox
        and exec (Halo's path, modal_sandbox.py:220/226). Measured with docker on 2026-12-02: the image has no `python`, only
        python3 = 3.12.3 with vLLM 0.32.0, while this workstation's client is 3.14. No secret reaches the sandbox."""
        import modal_eval_app as A
        src = pathlib.Path(A.__file__).read_text(encoding="utf-8")
        self.assertEqual((A.MOUNT, A.CKPT_DIR), ("/vol", "ckpt"))
        self.assertEqual(src.count("@app.function("), 1, "fetch() must be the only Python function in an image")
        self.assertEqual(src.count("volumes={MOUNT: VOL}"), 2); self.assertNotIn('"/ckpt', src); self.assertNotIn("ephemeral_disk=", src)
        ev = src[src.index("EVAL_IMAGE = ("):]
        self.assertIn(".entrypoint([])", ev); self.assertLess(ev.index(".entrypoint([])"), ev.index(".add_local_file("))
        block = lambda fn: src[src.index(f"def {fn}"):src.index(f"def {fn}") + 900]
        self.assertIn('"sleep", "infinity"', block("open_sandbox")); self.assertNotIn("secrets=", block("open_sandbox"))
        self.assertIn('"bash", "-lc"', block("exec_out")); self.assertNotIn("secrets=", block("exec_out"))
        self.assertIn("HF_TOKEN", block("fetch"))

    def test_modal_secret_carries_the_hf_token_alone(self):
        """scripts/modal_secret.py: plan mode touches nothing; --go passes HF_TOKEN through a temp JSON to
        `modal secret create huggingface-secret --from-json ... --force`, deletes the file, and never prints the value."""
        scr_dir = run_grpo_full.PIPE.parent / "scripts"
        if not (scr_dir / "modal_secret.py").is_file():
            self.skipTest("operator-only sibling scripts/modal_secret.py not bundled in ops_evidence_v1")
        sys.path.insert(0, str(scr_dir))
        import modal_secret as S
        calls, state = [], {"list": [{"name": "other-secret"}]}
        def fake_cli(*a):
            calls.append(a)
            if a == ("profile", "list"): return 0, " | Profile | Workspace |\n | * rooster | rooster |\n"
            if a == ("secret", "list", "--json"): return 0, json.dumps(state["list"])      # the human table truncates names to `huggingface-secr…`
            if a[:2] == ("secret", "create"):
                p = pathlib.Path(a[a.index("--from-json") + 1]); self.assertEqual(json.loads(p.read_text(encoding="utf-8")), {"HF_TOKEN": "hf_test_token_for_mock_only_123456"}); state["list"] = [{"name": "huggingface-secret", "created_at": "today"}]; return 0, "Created secret"
            raise AssertionError(a)
        with mock.patch.object(S, "modal_cli", fake_cli), mock.patch.object(S.R, "load_hf_token", return_value="hf_test_token_for_mock_only_123456"):
            out = io.StringIO()
            with contextlib.redirect_stdout(out): self.assertEqual(S.main([]), 0)
            self.assertEqual(calls, [("profile", "list"), ("secret", "list", "--json")]); self.assertIn("PLAN (nothing done without --go)", out.getvalue())
            self.assertNotIn("hf_test_token_for_mock_only_123456", out.getvalue())
            out = io.StringIO()
            with contextlib.redirect_stdout(out): self.assertEqual(S.main(["--go"]), 0)
            create = next(c for c in calls if c[:2] == ("secret", "create"))
            self.assertEqual(create[2], "huggingface-secret"); self.assertIn("--from-json", create); self.assertIn("--force", create)
            self.assertFalse(pathlib.Path(create[create.index("--from-json") + 1]).exists(), "the temp JSON must be deleted"); self.assertIn("temp JSON deleted: True", out.getvalue())
            self.assertNotIn("hf_test_token_for_mock_only_123456", out.getvalue()); self.assertIn("readback] `huggingface-secret` in `modal secret list --json`: True", out.getvalue())

    def test_judge_path_imports_without_huggingface_hub(self):
        """finetune.eval_command runs with no token and nothing installed; both modules must import with the hub absent."""
        code = ("import builtins,sys\nr=builtins.__import__\n"
                "def b(n,*a,**k):\n  if n.startswith('huggingface_hub'): raise ImportError('blocked')\n  return r(n,*a,**k)\n"
                "builtins.__import__=b\nsys.path.insert(0,sys.argv[1])\nimport eval_ops, eval_model_cli\n"
                "assert not [m for m in sys.modules if m.split('.')[0] in ('huggingface_hub','yaml','numpy','requests')]\nprint('OK')")
        p = subprocess.run([sys.executable, "-c", code, str(run_grpo_full.PIPE)], capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("OK", p.stdout)

    def test_eval_cli_fetches_data_anonymously_and_verifies_sha256(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = pathlib.Path(tmp)
            httpd, base = self._serve_data(td, ["eval_canary_100.jsonl"])
            vllm, vbase = self._mock_vllm(td, ["eval_canary_100.jsonl"])
            try:
                out = td / "out"
                rc = eval_model_cli.main(["--arm", "tuned=tuned", "--base-url", vbase, "--out-dir", str(out), "--suites", "canary100",
                                          "--data-dir", str(td / "absent"), "--data-url", base, "--data-sha256", base + "sha256.json", "--settle-s", "0"])
                self.assertEqual(rc, 0)
                self.assertTrue((out / "tuned_canary100_t00_greedy_rows.jsonl").is_file())
                self.assertFalse((td / "absent").exists())          # never written: the fetch goes to a temp dir
            finally:
                httpd.shutdown(); httpd.server_close(); vllm.shutdown(); vllm.server_close()

    def test_eval_cli_refuses_sha_mismatch_before_scoring(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = pathlib.Path(tmp)
            httpd, base = self._serve_data(td, ["eval_canary_100.jsonl"], sha_override={"eval_canary_100.jsonl": "0" * 64})
            vllm, vbase = self._mock_vllm(td, ["eval_canary_100.jsonl"])
            try:
                out = td / "out"
                with self.assertRaisesRegex(AssertionError, "refusing to score"):
                    eval_model_cli.main(["--arm", "tuned=tuned", "--base-url", vbase, "--out-dir", str(out), "--suites", "canary100",
                                         "--data-dir", str(td / "absent"), "--data-url", base, "--data-sha256", base + "sha256.json", "--settle-s", "0"])
                self.assertFalse(list(out.glob("*_rows.jsonl")) if out.is_dir() else False, "no rows may be written")
            finally:
                httpd.shutdown(); httpd.server_close(); vllm.shutdown(); vllm.server_close()

    def test_eval_cli_refuses_a_suite_with_the_wrong_row_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = pathlib.Path(tmp)
            httpd, base = self._serve_data(td, ["eval_canary_100.jsonl"], rows_override={"eval_canary_100.jsonl": 5})
            vllm, vbase = self._mock_vllm(td, ["eval_canary_100.jsonl"])
            try:
                out = td / "out"
                with self.assertRaisesRegex(AssertionError, "expected 100"):
                    eval_model_cli.main(["--arm", "tuned=tuned", "--base-url", vbase, "--out-dir", str(out), "--suites", "canary100",
                                         "--data-dir", str(td / "absent"), "--data-url", base, "--data-sha256", base + "sha256.json", "--settle-s", "0"])
            finally:
                httpd.shutdown(); httpd.server_close(); vllm.shutdown(); vllm.server_close()

    def test_eval_model_cli_mock_http_and_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = pathlib.Path(tmp)
            dd, od = td / "data", td / "out"
            dd.mkdir()
            # Full-count suites only: since 2026-12-02 the CLI refuses a suite whose row count differs from the published
            # one (a partial download must stop the run), so the cheap suites stand in for ood120 here.
            for fn in ("eval_perturbed_60.jsonl", "eval_canary_100.jsonl", "grpo_train_v2.jsonl"):
                shutil.copy2(run_grpo_full.PIPE / "data" / fn, dd / fn)
            real = [json.loads(l) for l in (dd / "eval_perturbed_60.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            can = [json.loads(l) for l in (dd / "eval_canary_100.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            by_p = {x["prompt"]: x["oracle_completion"] for x in real}
            by_c = {x["prompt"]: x["params"].get("expected", "OK") for x in can}
            wire = []

            class H(http.server.BaseHTTPRequestHandler):
                def log_message(self, *a):
                    pass

                def do_POST(self):
                    req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                    wire.append((req["model"], req["temperature"], req["top_p"], req["top_k"]))
                    u = req["messages"][-1]["content"]
                    txt = (by_p.get(u) or by_c.get(u) or "ok") if req["model"] == "tuned" else "wrong"
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(json.dumps({"choices": [{"message": {"content": txt}}]}).encode())

            srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            common = ["--data-dir", str(dd), "--out-dir", str(od), "--base-url", f"http://127.0.0.1:{srv.server_port}/v1",
                      "--suites", "pert60,canary100", "--top-k", "20", "--settle-s", "0"]
            try:
                with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                    eval_model_cli.main(["--arm", "base=base", "--compare-against", "nope", *common])  # ref must be an arm
                rc = eval_model_cli.main([
                    "--arm", "base=base", "--arm", "tuned=tuned", "--seeds", "42,137", "--probe-g2", "--compare-against", "base", *common])
                self.assertEqual(rc, 0)
                man = json.loads((od / "MANIFEST.json").read_text(encoding="utf-8"))
                self.assertIn("comparison_base_vs_tuned.json", man)
                for fn, meta in man.items():
                    b = (od / fn).read_bytes()
                    self.assertEqual(len(b), meta["bytes"])
                    self.assertEqual(hashlib.sha256(b).hexdigest(), meta["sha256"])
                self.assertIn(("tuned", 0.7, 0.95, 20), wire)
                self.assertIn(("tuned", 0.0, 1.0, -1), wire)
                self.assertIn(("tuned", 1.0, 1.0, -1), wire)  # the probe: training temperature, top_k off, stated
                self.assertTrue((od / "tuned_pert60_t07_2seed_rows.jsonl").is_file())  # two seeds: the filename says two
                self.assertFalse((od / "tuned_pert60_t07_3seed_rows.jsonl").exists())
                self.assertTrue((od / "tuned_canary100_t00_greedy_rows.jsonl").is_file())
                pr = [json.loads(l) for l in (od / "tuned_grpo_n8_g2_t10_topkoff_rows.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
                self.assertEqual(len(pr), 120)                                     # 20 prompts per cell, six cells
                self.assertTrue(all("completions" in r for r in pr))
                ps = json.loads((od / "tuned_grpo_n8_g2_t10_topkoff_probe.json").read_text(encoding="utf-8"))
                self.assertEqual((ps["top_k"], ps["n_prompts"], len(ps["by_cell"])), (-1, 120, 6))
                self.assertEqual(json.loads((od / "SUMMARY.json").read_text(encoding="utf-8"))["conditions"]["seeds"], [42, 137])
            finally:
                srv.shutdown()
                srv.server_close()


    def test_eval_cli_nested_sha256_schema_auto_model_and_default_data_dir_ignored(self):
        """Real pipeline/data/sha256.json uses nested dicts; omitting --data-dir with --data-url must still fetch anonymously."""
        with tempfile.TemporaryDirectory() as tmp:
            td = pathlib.Path(tmp)
            srv_dir = td / "srv"; srv_dir.mkdir()
            fn = "eval_canary_100.jsonl"
            shutil.copy2(run_grpo_full.PIPE / "data" / fn, srv_dir / fn)
            b = (srv_dir / fn).read_bytes()
            nested = {fn: {"sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b), "rows": 100}}
            (srv_dir / "sha256.json").write_text(json.dumps(nested), encoding="utf-8")
            handler = lambda *a, **k: http.server.SimpleHTTPRequestHandler(*a, directory=str(srv_dir), **k)
            httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            base = f"http://127.0.0.1:{httpd.server_port}/"
            vllm, vbase = self._mock_vllm(td, [fn])
            try:
                out = td / "out"
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = eval_model_cli.main([
                        "--arm", "tuned=auto", "--base-url", vbase, "--out-dir", str(out),
                        "--suites", "canary100", "--data-url", base, "--data-sha256", base + "sha256.json", "--settle-s", "0"
                    ])
                self.assertEqual(rc, 0)
                s = buf.getvalue()
                self.assertIn("[data] fetched 1 files anonymously", s)
                self.assertIn("[data] source: fetched", s)
                self.assertIn("served model id resolved", s)
            finally:
                httpd.shutdown(); httpd.server_close(); vllm.shutdown(); vllm.server_close()

    def test_eval_cli_falls_back_to_data_url_on_partial_local_checkout(self):
        """A clean repo checkout has pipeline/data/ with canary only; eval_ood/pert60 must fall back to --data-url."""
        with tempfile.TemporaryDirectory() as tmp:
            td = pathlib.Path(tmp)
            partial = td / "partial_data"; partial.mkdir()
            shutil.copy2(run_grpo_full.PIPE / "data" / "eval_canary_100.jsonl", partial / "eval_canary_100.jsonl")
            httpd, base = self._serve_data(td, ["eval_perturbed_60.jsonl", "eval_canary_100.jsonl"])
            vllm, vbase = self._mock_vllm(td, ["eval_perturbed_60.jsonl", "eval_canary_100.jsonl"])
            try:
                out = td / "out"
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = eval_model_cli.main([
                        "--arm", "tuned=auto", "--base-url", vbase, "--out-dir", str(out),
                        "--data-dir", str(partial), "--data-url", base, "--data-sha256", base + "sha256.json",
                        "--suites", "pert60,canary100", "--skip-greedy", "--seeds", "42", "--settle-s", "0"
                    ])
                self.assertEqual(rc, 0)
                self.assertIn("[data] source: fetched", buf.getvalue())
            finally:
                httpd.shutdown(); httpd.server_close(); vllm.shutdown(); vllm.server_close()

    def test_eval_cli_nested_sha256_mismatch_refuses(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = pathlib.Path(tmp)
            srv_dir = td / "srv"; srv_dir.mkdir()
            fn = "eval_canary_100.jsonl"
            shutil.copy2(run_grpo_full.PIPE / "data" / fn, srv_dir / fn)
            nested = {fn: {"sha256": "0" * 64, "bytes": 1, "rows": 100}}
            (srv_dir / "sha256.json").write_text(json.dumps(nested), encoding="utf-8")
            handler = lambda *a, **k: http.server.SimpleHTTPRequestHandler(*a, directory=str(srv_dir), **k)
            httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            base = f"http://127.0.0.1:{httpd.server_port}/"
            vllm, vbase = self._mock_vllm(td, [fn])
            try:
                out = td / "out"
                with self.assertRaisesRegex(AssertionError, "refusing to score"):
                    eval_model_cli.main([
                        "--arm", "tuned=auto", "--base-url", vbase, "--out-dir", str(out),
                        "--suites", "canary100", "--data-url", base, "--data-sha256", base + "sha256.json", "--settle-s", "0"
                    ])
                self.assertFalse(list(out.glob("*_rows.jsonl")) if out.is_dir() else False)
            finally:
                httpd.shutdown(); httpd.server_close(); vllm.shutdown(); vllm.server_close()

    def test_run_judge_smoke_dry_run_and_bash_guards(self):
        import run_judge_smoke as RJS
        with tempfile.TemporaryDirectory() as tmp:
            td = pathlib.Path(tmp)
            srv_dir = td / "srv"; srv_dir.mkdir()
            fn = "eval_ood_120.jsonl"
            shutil.copy2(run_grpo_full.PIPE / "data" / fn, srv_dir / fn)
            b = (srv_dir / fn).read_bytes()
            nested = {fn: {"sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b), "rows": 120}}
            (srv_dir / "sha256.json").write_text(json.dumps(nested), encoding="utf-8")
            handler = lambda *a, **k: http.server.SimpleHTTPRequestHandler(*a, directory=str(srv_dir), **k)
            httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            base = f"http://127.0.0.1:{httpd.server_port}/"
            orig_tok, orig_lbf, orig_act = RJS.R.load_hf_token, RJS.R.list_bucket_files, RJS.R.active_jobs
            try:
                RJS.R.load_hf_token = lambda: "hf_dummy_token_for_mock_only_123456"
                RJS.R.list_bucket_files = lambda api, pfx: (
                    {"model.safetensors": 8044982080, "tokenizer.json": 11422650, "config.json": 1597}
                    if "checkpoint-25" in pfx else {}
                )
                RJS.R.active_jobs = lambda api: []
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = RJS.main(["--data-url", base, "--suites", "ood120"])
                self.assertEqual(rc, 0, buf.getvalue())
                s = buf.getvalue()
                self.assertIn("120/120 rows, sha256 matches", s)
                self.assertIn("mkdir -p /outputs/eval/judge_smoke", s)
                self.assertLess(s.index("mkdir -p /outputs/eval/judge_smoke"), s.index("> /outputs/eval/judge_smoke/vllm.log"))
                self.assertIn("VPID=$!", s)
                self.assertIn("kill -0 $VPID", s)
                self.assertIn("--arm tuned=auto", s)
                self.assertNotIn("--data-dir /pipeline/data", s)
            finally:
                RJS.R.load_hf_token, RJS.R.list_bucket_files, RJS.R.active_jobs = orig_tok, orig_lbf, orig_act
                httpd.shutdown(); httpd.server_close()


if __name__ == "__main__":
    unittest.main(verbosity=2)

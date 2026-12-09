"""ft-meta lane: what a judge's run does with the PUBLIC adapter, short of the GPU. $0, read-only, ANONYMOUS.

    docker run --rm -v <checkout>/ft_meta:/ft_meta:ro -w /tmp --entrypoint python3 \\
        public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 -B /ft_meta/pipeline/check_adapter_public_load.py

Inside the pinned serve image, with no token in the environment (it refuses to run when one is set):
  1. the base model's config.json at the pinned revision, read with no token;
  2. the LoRAConfig the engine builds for the serve line of jobs/eval_public.sh (vllm/engine/arg_utils.py), its
     lora_dtype "auto" resolved by the engine's own LoRAConfig.verify_with_model_config;
  3. the worker's adapter-loading sequence (vllm/lora/worker_manager.py, WorkerLoARAManager._load_adapter), step by step,
     on CPU: get_adapter_absolute_path on the Hub repo id, PEFTHelper.from_local_dir, validate_legal, then
     LoRAModel.from_local_checkpoint with the model class's own rename mapper and packed mapping;
  4. the reasoning tokenizer the evaluator loads (pipeline/eval_model_cli.py), anonymously at the pinned revision;
  5. negative controls, a rank budget of 32 and a wrong expected-module set, so no check passes vacuously.
NOT checked here, because it needs a GPU: attaching the adapter to the base model's layers and serving it. That is the
lane's live serve check, held for the operator's go. Two things this build only does with the model on a GPU are taken
from the lane's records instead and labelled so in the output: the supported LoRA modules (the live serve jobs), and the
served dtype (the checkpoint's own, read from config.json).
Exit 0 = every check holds; 1 = one does not, or the check could not run. The adapter's snapshot (about 760 MB) is
downloaded under /tmp/ft_meta_adapter_check, which is removed at the end. Nothing is written inside the checkout.
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

TOKEN_VARS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_API_TOKEN")
if any(os.environ.get(name) for name in TOKEN_VARS):  # this check is about a judge, who has no token
    raise SystemExit("REFUSED: this check must run anonymously; unset " + ", ".join(n for n in TOKEN_VARS if os.environ.get(n)))
if os.path.isdir("RoosterCogburn77") or os.path.isdir("meta-models"):
    raise SystemExit("REFUSED: a local folder shadows a repo id in this directory; run from an empty directory")
HF_HOME = "/tmp/ft_meta_adapter_check"
shutil.rmtree(HF_HOME, ignore_errors=True)
os.environ["HF_HOME"] = HF_HOME
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
print("environment: every token variable unset | HF_HOME", HF_HOME, "| cwd", os.getcwd())

import collections
import dataclasses
import hashlib
import importlib
import json
import re
import time

LANE = Path(__file__).resolve().parents[1]  # the ft_meta folder: the lane
sys.path.insert(0, str(LANE / "pipeline"))
import prepare_public_eval_data as prep  # noqa: E402  (its fetch reads and sends no credential)

ADAPTER, MODEL, REVISION = "RoosterCogburn77/ft-meta-adapter", "meta-models/Muse-Glimmer-30B", "1297fd7dfeac4598948a5d15886968435c81c2b7"
problems: list[str] = []


def need(ok: bool, what: str) -> None:
    print(("ok    " if ok else "FAIL  ") + what, flush=True)
    if not ok:
        problems.append(what)


def sha(fp: str) -> str:
    h = hashlib.sha256()
    with open(fp, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


# ---- 1. the base model's config, anonymous ---------------------------------------------------------------------------
print("=== 1. the base model at the pinned revision, read with no token ===")
try:
    base_cfg = json.loads(prep.fetch(f"https://huggingface.co/{MODEL}/resolve/{REVISION}/config.json"))
except Exception as exc:
    print(f"FAIL  the base model's config.json is not readable anonymously: {type(exc).__name__}: {str(exc)[:200]}")
    raise SystemExit(1)
text_cfg = base_cfg.get("text_config", base_cfg)
arch = (base_cfg.get("architectures") or ["?"])[0]
print(f"config.json: architectures {base_cfg.get('architectures')} | model_type {base_cfg.get('model_type')} | layers {text_cfg.get('num_hidden_layers')} | hidden {text_cfg.get('hidden_size')} | intermediate {text_cfg.get('intermediate_size')} | vocab {text_cfg.get('vocab_size')} | max_position_embeddings {text_cfg.get('max_position_embeddings')}")

# ---- 2. vLLM's argument parser on the wrapper's serve flags, and the LoRAConfig the engine derives ------------------
print("=== 2. the LoRAConfig the engine builds for the wrapper's serve line ===")
from vllm.engine.arg_utils import EngineArgs  # noqa: E402

LoRAConfig = None
for mod_name in ("vllm.config", "vllm.config.lora", "vllm.lora.utils", "vllm.lora.peft_helper", "vllm.lora.config"):  # wherever this build keeps it
    try:
        module = importlib.import_module(mod_name)
    except ModuleNotFoundError:
        continue
    if hasattr(module, "LoRAConfig"):
        LoRAConfig = getattr(module, "LoRAConfig")
        print(f"LoRAConfig imported from {mod_name}")
        break
assert LoRAConfig is not None, "LoRAConfig not found in this build"
FIELD_NAMES = ("max_lora_rank", "max_loras", "default_mm_loras", "fully_sharded_loras", "lora_dtype", "lora_target_modules", "enable_tower_connector_lora", "specialize_active_lora", "enable_mixed_moe_lora_format", "enable_moe_shared_loras", "max_lora_cls_labels", "max_cpu_loras")
engine_fields = {f.name: f for f in dataclasses.fields(EngineArgs) if f.name in FIELD_NAMES}


def default_of(field):
    if field.default is not dataclasses.MISSING:
        return field.default
    return field.default_factory() if field.default_factory is not dataclasses.MISSING else None


engine_defaults = {name: default_of(engine_fields[name]) for name in FIELD_NAMES if name in engine_fields}
print(f"EngineArgs defaults for the LoRA fields, as the engine reads them: {engine_defaults} | not a field of EngineArgs: {[n for n in FIELD_NAMES if n not in engine_fields]}")
lora_kwargs = dict(engine_defaults)
lora_kwargs["max_cpu_loras"] = lora_kwargs.get("max_cpu_loras") or None
lora_kwargs["max_lora_rank"] = 64  # the serve line's --max-lora-rank 64; nothing else on the line touches LoRAConfig
lora_config = LoRAConfig(**{k: v for k, v in lora_kwargs.items() if k in {f.name for f in dataclasses.fields(LoRAConfig)}})
print(f"LoRAConfig as the engine builds it for this line: max_lora_rank {lora_config.max_lora_rank} | max_loras {lora_config.max_loras} | lora_dtype {lora_config.lora_dtype} | fully_sharded_loras {lora_config.fully_sharded_loras}")

# ---- 3. the worker's adapter-loading sequence, step for step, on CPU ------------------------------------------------
print("=== 3. WorkerLoRAManager._load_adapter, step for step (lora/worker_manager.py 108-151), on CPU ===")
from vllm.lora.lora_model import LoRAModel  # noqa: E402
from vllm.lora.peft_helper import PEFTHelper  # noqa: E402
from vllm.lora.utils import get_adapter_absolute_path  # noqa: E402
from vllm.model_executor.models.muse_glimmer import MuseGlimmerForCausalLM  # noqa: E402
from vllm.model_executor.models.registry import ModelRegistry  # noqa: E402

lookup = None
for mod_name in ("vllm.lora.model_manager", "vllm.model_executor.models.registry", "vllm.model_executor.models.utils", "vllm.model_executor.adapters"):
    module = importlib.import_module(mod_name)
    if hasattr(module, "get_supported_lora_modules"):
        lookup, where = getattr(module, "get_supported_lora_modules"), mod_name
        break
need(lookup is not None, "vLLM's get_supported_lora_modules is importable")
need(arch in ModelRegistry.get_supported_archs(), f"vLLM supports the base architecture {arch}")
model_cls = None
for name in ("resolve_model_cls", "_try_load_model_cls", "_try_inspect_model_cls"):
    fn = getattr(ModelRegistry, name, None)
    if fn is None:
        continue
    try:
        out = fn(arch)
    except Exception as exc:  # noqa: BLE001
        print(f"     {name} -> {type(exc).__name__}: {str(exc)[:120]}")
        continue
    for cand in (out if isinstance(out, (tuple, list)) else (out,)):
        if isinstance(cand, type):
            model_cls = cand
    if model_cls is not None:
        print(f"     the registry maps {arch} to {model_cls.__module__}.{model_cls.__name__} (through {name})")
        break
need(model_cls is MuseGlimmerForCausalLM, f"the registry maps {arch} to vLLM's MuseGlimmerForCausalLM (got {model_cls})")
import inspect  # noqa: E402

print("vLLM's rule for the supported modules (it walks the BUILT model's layers, so it cannot run without the 30B model):")
print("   " + "\n   ".join(inspect.getsource(lookup).splitlines()[-9:]))
# The set is therefore the one the lane's live serve jobs recorded this adapter landing on (ft_meta/README.md, Traps):
# qkv_proj, o_proj, gate_up_proj, down_proj. The packed ones unpack through the class's own mapping, as the worker's loop
# does; and a wrong set makes from_local_checkpoint raise, which the control below shows.
supported = ["qkv_proj", "o_proj", "gate_up_proj", "down_proj"]
packed = model_cls.packed_modules_mapping
need(packed == {"qkv_proj": ["q_proj", "k_proj", "v_proj"], "gate_up_proj": ["gate_proj", "up_proj"]}, f"the class's packed mapping unpacks qkv_proj and gate_up_proj exactly as expected: {packed}")
expected: set[str] = set()
for module in supported:  # the worker's own loop
    if module in packed:
        expected.update(packed[module])
    else:
        expected.add(module)
    if module == "experts":
        expected.add(module)
print(f"supported LoRA modules {sorted(supported)} (recorded by the live jobs) | expected, unpacked: {sorted(expected)}")

t0 = time.time()
lora_path = get_adapter_absolute_path(ADAPTER)
need(os.path.isdir(lora_path), f"get_adapter_absolute_path resolves the repo id to a local directory in {time.time() - t0:.0f}s: {lora_path}")
if not os.path.isdir(lora_path):
    raise SystemExit(1)
RECORDED = {"adapter_model.safetensors": 766881192, "tokenizer.json": 28129897, "chat_template.jinja": 10774, "tokenizer_config.json": 79986, "adapter_config.json": 1278, "processor_config.json": 1140}
files = sorted(n for n in os.listdir(lora_path) if os.path.isfile(os.path.join(lora_path, n)))
need(all(os.path.getsize(os.path.join(lora_path, n)) == s for n, s in RECORDED.items()) and not (set(RECORDED) - set(files)), f"the snapshot holds the six recorded files at their recorded sizes (files present: {len(files)})")
need(sha(os.path.join(lora_path, "adapter_model.safetensors")) == "3dc1151bc33c351de70fe1255d84ecbd9a8723abb22d049ef3159be893ddaa0d", "adapter_model.safetensors is byte-identical to the bucket's checkpoint-154 (sha256 3dc1151b...)")
need(open(os.path.join(lora_path, "chat_template.jinja"), "rb").read() == open(LANE / "muse-glimmer-reasoning-effort.jinja", "rb").read(), "the adapter's chat_template.jinja is byte-identical to the lane's pinned copy")

import safetensors  # noqa: E402
import yaml  # noqa: E402

with safetensors.safe_open(os.path.join(lora_path, "adapter_model.safetensors"), framework="pt") as f:  # the read at lora_model.py:289
    keys = list(f.keys())
    shapes = {k: tuple(f.get_slice(k).get_shape()) for k in keys}
a = {k: v for k, v in shapes.items() if k.endswith("lora_A.weight")}
b = {k: v for k, v in shapes.items() if k.endswith("lora_B.weight")}
need({k.replace("lora_A", "lora_B") for k in a} == set(b) and not (set(shapes) - set(a) - set(b)), f"every lora_A tensor has its lora_B partner and nothing else is in the file ({len(a)} pairs)")
need({v[0] for v in a.values()} == {64} and {v[1] for v in b.values()} == {64}, f"every A is [64, *] and every B is [*, 64] (rank 64)")
layers_in_file = len({int(re.search(r"layers\.(\d+)\.", k).group(1)) for k in a})
need(layers_in_file == text_cfg.get("num_hidden_layers"), f"the adapter covers every one of the base's {text_cfg.get('num_hidden_layers')} decoder layers ({layers_in_file})")
projs = collections.Counter(re.search(r"\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)\.lora_A", k).group(1) for k in a)
need(len(projs) == 7 and set(projs.values()) == {layers_in_file}, f"seven projections on every layer: {dict(sorted(projs.items()))}")

recipe = yaml.safe_load(open(LANE / "configs" / "offline_grpo_lora_1gpu.yaml", encoding="utf-8"))
helper = PEFTHelper.from_local_dir(lora_path, text_cfg.get("max_position_embeddings"))
cfg = json.load(open(os.path.join(lora_path, "adapter_config.json")))
need(cfg.get("base_model_name_or_path") == MODEL and cfg.get("revision") == REVISION, "adapter_config.json names the served base repo and the pinned revision")
need(cfg.get("r") == recipe["lora_r"] and cfg.get("lora_alpha") == recipe["lora_alpha"] and cfg.get("target_modules") == recipe["lora_target_modules"], "the adapter's rank, alpha and target regex are the lane's recipe")
print(f"PEFTHelper reads the config: r={helper.r} lora_alpha={helper.lora_alpha} bias={getattr(helper, 'bias', None)} rank_pattern={getattr(helper, 'rank_pattern', None)} modules_to_save={getattr(helper, 'modules_to_save', None)}")
helper.validate_legal(lora_config)  # raises when the adapter does not fit the engine's LoRA config
print(f"ok    validate_legal passes against the LoRAConfig of the wrapper's serve line (rank {helper.r} within max_lora_rank {lora_config.max_lora_rank})")
try:
    helper.validate_legal(dataclasses.replace(lora_config, max_lora_rank=32))
    need(False, "NEGATIVE CONTROL: a max_lora_rank of 32 must refuse a rank-64 adapter")
except Exception as exc:  # noqa: BLE001
    print(f"ok    NEGATIVE CONTROL, a max_lora_rank of 32 refuses it: {type(exc).__name__}: {str(exc).strip()[:150]}")

print(f"the worker passes text_config.max_position_embeddings to PEFTHelper (worker_manager.py 67-69): {text_cfg.get('max_position_embeddings')}")
import pathlib  # noqa: E402

import types  # noqa: E402

import torch  # noqa: E402

base_dtype = base_cfg.get("torch_dtype") or base_cfg.get("dtype") or text_cfg.get("torch_dtype") or text_cfg.get("dtype")
print(f"the base checkpoint's dtype, from its config.json: {base_dtype}")
# config/lora.py:138-141 reads `if self.lora_dtype in (None, "auto"): self.lora_dtype = model_config.dtype`. The ModelConfig
# of the served base cannot be built on this GPU-less container, so the engine's own method is called with an object that
# carries exactly what that rule reads: the served dtype (ModelConfig's "auto" is the checkpoint's own dtype).
served_dtype = getattr(torch, base_dtype)
normalizer = None
for name, member in vars(LoRAConfig).items():
    try:
        if callable(member) and "self.lora_dtype = model_config.dtype" in inspect.getsource(member):
            normalizer = member
    except (OSError, TypeError):
        continue
print("the engine's method that resolves it:", f"{LoRAConfig.__name__}.{normalizer.__name__}" if normalizer else "NOT FOUND")
if normalizer is not None:
    print("   " + " | ".join(l.strip() for l in inspect.getsource(normalizer).splitlines()[-5:] if l.strip()))
    try:
        returned = normalizer(lora_config, types.SimpleNamespace(dtype=served_dtype))
        lora_config = returned if isinstance(returned, LoRAConfig) else lora_config
        print(f"ok    lora_dtype after the engine's own method, given the served dtype: {lora_config.lora_dtype}")
    except Exception as exc:  # noqa: BLE001
        print(f"      the engine's method wanted more of the model config than its dtype ({type(exc).__name__}: {str(exc)[:120]})")
        lora_config.lora_dtype = served_dtype
        print(f"      so lora_dtype 'auto' is set by hand, as that rule does: {lora_config.lora_dtype}")
else:
    lora_config.lora_dtype = served_dtype
    print(f"lora_dtype 'auto' set by hand: {lora_config.lora_dtype}")
need(lora_config.lora_dtype == served_dtype, f"lora_dtype for this serve line is the served model's dtype ({served_dtype})")

t0 = time.time()
lora = LoRAModel.from_local_checkpoint(
    lora_path, expected, peft_helper=helper, lora_model_id=1, device="cpu", dtype=lora_config.lora_dtype,
    model_vocab_size=text_cfg.get("vocab_size"), weights_mapper=model_cls.hf_to_vllm_mapper.get_rename_mapper(),
    skip_prefixes=None, moe_ep_spec=None,
)
layer_weights = list(lora.loras.values())  # LoRAModel.loras: dict[str, LoRALayerWeights] (lora_model.py:85)
need(not lora.modules_to_save, f"no modules_to_save tensors came with it ({len(lora.modules_to_save)})")
suffixes = collections.Counter(re.sub(r".*\.layers\.\d+\.", "", w.module_name) for w in layer_weights)
need(len(layer_weights) == len(a), f"from_local_checkpoint builds {len(layer_weights)} LoRA layers in {time.time() - t0:.0f}s, one per A/B pair")
placed = {re.sub(r"\.layers\.\d+\.", ".layers.N.", w.module_name) for w in layer_weights}
need({s.rsplit(".", 1)[-1] for s in suffixes} == expected and placed == {f"model.layers.N.{part}" for part in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")}, f"every layer carries one of the worker's expected module names, renamed by the model's own mapper to model.layers.N.<projection> (unpacked here: qkv_proj and gate_up_proj are formed when the manager attaches them to the model, the GPU step): {dict(sorted(suffixes.items()))}")
need({w.rank for w in layer_weights} == {64} and {round(float(w.scaling), 6) for w in layer_weights} == {round(recipe["lora_alpha"] / recipe["lora_r"], 6)}, f"rank 64 and scaling alpha/r = {round(recipe['lora_alpha'] / recipe['lora_r'], 6)} on every layer")
print(f"     sample: {layer_weights[0].module_name} | lora_a {tuple(layer_weights[0].lora_a.shape)} {layer_weights[0].lora_a.dtype} | lora_b {tuple(layer_weights[0].lora_b.shape)}")
try:
    LoRAModel.from_local_checkpoint(lora_path, {"down_proj"}, peft_helper=helper, lora_model_id=2, device="cpu", weights_mapper=model_cls.hf_to_vllm_mapper.get_rename_mapper())
    need(False, "NEGATIVE CONTROL: a wrong expected-module set must be refused")
except ValueError as exc:
    print(f"ok    NEGATIVE CONTROL, a wrong expected-module set is refused: {str(exc).strip()[:170]}")

# ---- 4. the evaluator's reasoning tokenizer at the pinned revision ----------------------------------------------------
print("=== 4. the evaluator's reasoning tokenizer (eval_model_cli.py 497-500), with no token ===")
from transformers import AutoTokenizer  # noqa: E402

t0 = time.time()
try:
    reasoning_tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    print(f"ok    AutoTokenizer.from_pretrained loads anonymously at the pinned revision in {time.time() - t0:.0f}s: {type(reasoning_tokenizer).__name__}, vocab {len(reasoning_tokenizer)}")
except Exception as exc:  # noqa: BLE001
    need(False, f"AutoTokenizer.from_pretrained at the pinned revision, anonymous: {type(exc).__name__}: {str(exc)[:200]}")

print("ADAPTER_LOAD_CHECK_OK" if not problems else f"ADAPTER_LOAD_CHECK_PROBLEMS {problems}")

shutil.rmtree(HF_HOME, ignore_errors=True)
print(f"the snapshot cache {HF_HOME} is removed | nothing was written under {LANE}")
raise SystemExit(1 if problems else 0)
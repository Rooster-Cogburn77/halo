"""The in-process generation engine: transformers' generate on the Inkling-2-Mini release, with or without a LoRA adapter.

No Halo rollout server serves Inkling-2-Mini (agent-docs/infrastructure/rollout-servers.md: it "lists no backend, so no
engine serves it"), so evaluation decodes in-process. This module needs the Halo image (torch, transformers 5.24.1,
peft 0.22.0) and has never run on the workstation that wrote it. It first ran on an instance on Dec 8, 18:03 CT, and
decoded with `skip_special_tokens=True`: that erased the boundary between the model's thinking and its answer, and
scored a model that had answered right on 114 of 120 canaries at zero. The turn is now read by reply_channels.py, with
its special tokens kept, and each decode is recorded (the thinking, its tokens, whether the cap cut it).
"""

from __future__ import annotations

import torch
from peft import PeftModel
from transformers import AutoTokenizer, Inkling2LoopForConditionalGeneration

from ft_inkling.reply_channels import check_tokenizer, read_generation

PAD = "<|endoftext|>"


class Engine:
    """What eval_model_cli.py asks of an engine: prompts for cases, and replies for prompts.

    `reasoning_effort` is the chat template's own thinking-effort level; unset, the template emits its default (0.9).
    After each `generate`, `traces` holds one record per prompt: the thinking, the tokens, the cap's reach.
    """

    def __init__(
        self, model: str, adapter: str | None = None, *, max_batch_size: int = 16, reasoning_effort: str | None = None
    ):
        name, _, revision = model.partition("@")  # `<repo>` or `<repo>@<revision>`: the pin the config trains on
        self.tokenizer = AutoTokenizer.from_pretrained(name, revision=revision or None)
        check_tokenizer(self.tokenizer)  # the channel markers the replies are read by are this release's own
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = PAD  # the release's tokenizer names no pad token, and batches left-pad
        self.tokenizer.padding_side = "left"
        self.network = Inkling2LoopForConditionalGeneration.from_pretrained(
            name, revision=revision or None, dtype=torch.bfloat16
        )
        if adapter:
            self.network = PeftModel.from_pretrained(self.network, adapter)
        self.network.to("cuda").eval()
        self.max_batch_size = max_batch_size
        self.reasoning_effort = reasoning_effort
        self.traces: list[dict] = []

    def prompts(self, cases: list[dict]) -> list[str]:
        effort = {"reasoning_effort": self.reasoning_effort} if self.reasoning_effort else {}
        return [
            self.tokenizer.apply_chat_template(case["messages"], tokenize=False, add_generation_prompt=True, **effort)
            for case in cases
        ]

    @torch.no_grad()
    def generate(self, prompts: list[str], *, seed: int | None, max_new_tokens: int) -> list[str]:
        encoded = self.tokenizer(prompts, return_tensors="pt", padding=True).to(self.network.device)
        options = {
            "max_new_tokens": max_new_tokens,
            "do_sample": seed is not None,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        if seed is not None:
            torch.manual_seed(seed)
            options.update(temperature=0.7, top_p=0.95)
        produced = self.network.generate(**encoded, **options)
        new = produced[:, encoded["input_ids"].shape[1] :].tolist()
        # Special tokens are kept: they are the boundary between the thinking and the answer.
        raw = self.tokenizer.batch_decode(new, skip_special_tokens=False)
        self.traces = [
            read_generation(ids, text, max_new_tokens=max_new_tokens, eos_id=self.tokenizer.eos_token_id)
            for ids, text in zip(new, raw, strict=True)
        ]
        return [trace["reply"] for trace in self.traces]

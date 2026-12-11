# PRE-REGISTRATION, ROUND 2: ft-inkling's thinking-preserving SFT claim

Written 2026-12-09, before any Round-2 spend. Round 1 (`ft_inkling/RESULTS.md`) measured base `63/76 = 0.828947` against
its SFT adapter `61/76 = 0.802632` (delta −2.63 pp, exact McNemar p 0.814529): the adapter fixed the missing and
format classes and chose the wrong decision on 12 items where the base chose it wrong on 1, in 55-token replies with
no thinking. The cause is the targets: they held the canonical reply and nothing else. Round 2's targets hold the
rule-check trace too, built deterministically from `adjudicate_v1` at `$0`, and this file is the claim it is measured by.

## The claim

**Strict pass on `eval_seen`, base against the Round-2 SFT adapter, at effort `low`, greedy**, the same 76 items, cap
2,048, batch 8, scored by the exact verifier: the adapter's rate exceeds the base's `0.828947` by at least **+15 pp**
(adapter at or above `0.978947`, i.e. at least 75 of 76), with an exact McNemar p below 0.05. Nothing else is claimed;
`counterfactual` and `canary` are falsifiers, reported beside it.

- The minimum effect is the one the 76-item design resolves: at base `13/16`'s rate (`0.8125`) and +15 pp, power 0.80
  conservative, 0.88 structural (Round 1's arithmetic, `ft_inkling/PRE_REGISTRATION.md`), and at `0.828947` the same
  bar needs 75/76. A smaller effect is not claimed because the lane's budget buys 76 items, not the 199 a +10 pp claim
  would need.
- The hypothesis: with the decision's own checks in the target's thinking, SFT keeps the base's reasoning instead of
  collapsing it, so it fixes the format and missing classes **without** breaking the decision class.

## The thinking-preservation gate

The Round-2 adapter's own decode, on the same 76 items, must show `thinking_chars_median >= 100`: the target rows'
traces render at median 474 characters (proof below), and Run 1's adapter collapsed to 0. If the adapter's decode
holds less than 100 characters of thinking, the gate fails and the claim is not read — the run reports it as a
training failure, not a result.

## The falsifiers, in the same eval

- **canary per arm**: 60 items of arithmetic and word-count controls; the adapter's rate must not fall below the base's.
- **counterfactual twins flip rate**: ten whole pairs (20 items); a model that reads the facts flips with them, and the
  rate is reported for both arms.

## The budget, and why the trace sampling is free

- trace sampling: `$0`, deterministic on CPU (`ft_inkling/build_r2_thinking_sft.py`), 600 rows in seconds.
- train: 600 rows, 51 steps at the R1 config's row cap, the R1 SFT's measured `train_runtime` 491 s, about 8 minutes.
- eval: the trained arm's decode on the same 76 items plus the canary and twin pairs; the R2 adapter's replies carry a
  concise trace (median 474 characters of thinking) rather than the base's 1,468, so the decode is expected at or below
  the base's 41.5 s a case. The **base arm is Run 1's bundled verdicts** (same pin, the same 76 + 20 + 60 items and
  args: the pre-registration's own `0.828947`), not a re-decode — Run 1 measured the base arm at 4,582 s, which alone
  exceeds the HF Jobs job cap, while the trained arm measured 453 s and a deterministic greedy base is the same base.
- total: the job's hard cap is 2,700 s (`$3.75` worst case at `$5.00` an hour on HF Jobs 1x H200); train 491 s + trained
  decode 453 s + boot and the one snapshot download, measured, put the expected run near 1,400 s (`~$1.95`). No
  trace-sampling GPU pass at all. The lane's spend is parked at `$28.05` (over its `$25.00` cap); a Round-2 reservation
  needs the lead's and `[OP]`'s word, and the lane's cap exemption.

## Stop conditions, as numbers

- **STOP before training** if the trace rows fail any row check (600/600 rows, every canonical reply passing
  `verify()`, zero prompt overlap with every evaluation split) or the template proof (`R2_THINKING_PROOF` below) fails.
- **STOP before training** if the thinking gate cannot be met by the design: `thinking_chars_median` of the rows must
  be at least 100 (it is 474).
- **STOP the run** if the trainer refuses the config's keys or the SFT stage fails.
- **STOP and report** if the trained arm's decode makes the eval exceed the reservation's bound by more than 0.10.
- A result that is not significant under this pre-registration is reported as measured; it is not re-run to find one
  that is.

## What is proved, and what is not

Proved at `$0` inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`--pull never`, anonymous tokenizer, no token):
600/600 rows render a non-empty `<|content_thinking|>` channel (median 474 characters, minimum 391), a `<|content_text|>`
channel holding the `<answer>` block, whole-row tokens p50 598 / p90 623 / max 659 (at or below 4,096), and zero prompt
overlap with every evaluation split; the lane's `reply_channels` round-trip returns each row's trace and its canonical
reply; the config's keys are validated against Halo 1.3.0's `sft.py` in the same image. The **UNKNOWN**: whether Halo
1.3.0's SFT collator renders the assistant's `reasoning_content` into the training target's thinking channel (the chat
template does; the trainer's own collator is not read here). The first `$0` check before any Round-2 reservation is a
one-step SFT on four rows whose logged target token ids carry `<|content_thinking|>`; until that is read, the
pre-registration's gate stands unproven on the trainer's side.

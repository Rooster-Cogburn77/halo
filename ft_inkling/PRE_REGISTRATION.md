# PRE-REGISTRATION: ft-inkling's one claim

Written 2026-12-09 for the `ft-inkling` lane, before its one GPU run. The lead's work order of 23:34 CT asks for this
file and this claim; nothing here is edited after a result is seen. Every number below is from a measured source, named
beside it.

## The claim

**Strict pass on `eval_seen`, base against the SFT adapter, at effort `low`, greedy**, same cap and same batch for both
arms: the adapter's rate exceeds the base's by a paired difference whose exact McNemar p is below 0.05, with the twin and
canary falsifiers holding. Nothing else is claimed; the other splits are secondary and reported, not claimed.

- decoding: greedy (no seed), `--max-new-tokens 2048`, `batch 8`; cap chosen from smoke 3's measured p90 of new tokens
  (1,646 at effort low), so the cap sits above the 90th percentile with margin. Truncation is reported per arm.
- effort: `low` (the template's 0.2). The lead's ruling of 23:21 CT: the primary comparison runs at effort low because
  the measured seconds a case decide the budget by an order of magnitude; default effort is secondary.
- items: n = 76 per arm, every item of `eval_seen` (`SIZES["eval_seen"] = 76` in `adjudicate_v1.py` line 51).

## The minimum effect worth claiming, and the power

The pilot (smoke 3, effort low, 16 `eval_seen` items) measured the base at 13/16 = `0.8125` (`stage.log`'s decode,
`eval\smoke\low\summary.json`). The failures were format and missing-list failures, a class SFT is expected to fix; the
headroom on this split is 3/16 = 18.75 pp, so the smallest effect worth a claim is **+15 pp**, base `0.8125` -> adapter
`0.9625`: the adapter fixing at least 11 of the base's 14 failures at n = 76.

Power for the exact McNemar, two-sided, alpha 0.05, at p0 = 13/16, by exact computation: a simulation of the paired test
over 40,000 trials, and a normal approximation that agrees to the item (the numbers below).

- conservative model (the arms independent given their rates, so discordance is maximal): b = (1 - 0.8125) * 0.9625 =
  0.1805 and c = 0.8125 * (1 - 0.9625) = 0.0305 a case; D = 0.211 a case; z = 0.15 * sqrt(76) / sqrt(0.211) = 2.81;
  power 0.80 at n = 76 (0.79 at 74).
- structural model (the adapter fixes 88.7% of the failures, breaks 2% of the passes): power 0.88 at n = 76.
- For comparison: +10 pp needs n = 199 conservative (107 structural); +5 pp needs more than 400. Neither fits the budget,
  so +10 pp cannot be claimed here, and is not.

## The falsifiers, in the same eval

- **canary per arm**: the base's 60/60 (smoke 3) and the adapter's. A gain with the adapter's canary below the base's is
  a harness story, not a capability one.
- **counterfactual twins flip rate**: ten whole pairs (20 items; a pair is a case and its one-fact twin), base and
  adapter. The gold decision flips within each pair; a model that uses the facts flips with it. A gain with a moved twin
  rate is a harness story.
- the null adapter comes after the primary result, and only if the item pool allows.

## The budget, from the measured clock

54.2 s a case at effort `low` on `eval_seen` (867.7 s for 16 cases, smoke 3's `stage.log`); the canary at 3.2 s a case
(193.6 s for 60). Both arms on the claim's items, the canary and ten twin pairs, plus the SFT run and the boot:

    base 76 * 54.2 + trained 76 * 54.2 = 8,238 s
    canary 60 * 2 * 3.2 = 384 s
    twins 20 * 2 * 54.2 = 2,168 s
    SFT 600 s + boot 700 s + two model loads 120 s = 1,420 s
    total 12,210 s = 3.39 h = $12.75 at $3.76/h; 11,994 s = $12.53 before the SFT allowance

The lane's cap is $25.00, $10.07 spent, $14.93 left (`BUDGET_LEDGER.json`, track `ft-inkling`). Margin: $14.93 - $12.75 =
$2.18. The reservation's timeout covers 12,210 s plus the teardown.

## Stop conditions, as numbers

- **STOP before any reservation** if the ledger cannot hold $12.75 worst case with the buffer, or if another lane's
  reservation leaves less.
- **STOP before training** if stage0's truncation rate at the cap exceeds 0.10 (the cap is wrong: re-measure it, do not
  train), or if the base's `eval_seen` rate on 76 items falls outside [0.70, 0.90] (the pilot does not represent the
  split; the claim needs a new pilot before spend).
- **STOP the run** if the SFT stage fails its steps or the adapter's checkpoint is absent.
- **STOP and report, launching nothing further**, if the measured decode of the trained arm makes the eval exceed the
  reservation's 12,210 s by more than 0.10.
- A result that is not significant under this pre-registration is reported as measured; it is not re-run to find one
  that is.

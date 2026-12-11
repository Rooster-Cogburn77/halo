# SMOKE 3 FAILURES: every `eval_seen` failure, item by item

Effort `low`: 13/16 passed (3 failed). Effort `default`: 12/16 passed (4 failed). Canary: 60/60 at both efforts. The
source is the run's own `eval/smoke/{low,default}/verdicts.jsonl`, copied into the lane's `ft_inkling/runs/smoke-3-2038/`
(the runs the lead read at 23:21 CT); the gold is `adjudicate_v1.solve` on the same case ids.

The verifier is strict: one `<answer>` block holding exactly the canonical object, every field equal (`verify`). A
failure is classed by its reason and by what the reply would have to change.

## Effort `low` (3)

### `missing-5022` — class: format (a cap truncation, the reply empty)

- generation: `''` (0 characters) — the content channel holds nothing
- channel split: thinking 8,235 characters, reply 0 characters; the decode reached its 2,048-token cap inside the thinking
- gold: `Reason: escalate by R23.` / `<answer>{"decision": "escalate", "facts": [], "missing": ["verified"], "rule": "R23"}</answer>`
- verifier: `reason 'format'`, `detail '0 <answer> blocks'`
- the class SFT is expected to fix: the format class. The adapter is trained on the canonical reply, which is short and
  begins its answer without a long thinking block; the cap is also implicated here (see the cap note) and is the reason
  this item has no reply at all.

### `override-5011` — class: missing (the list is the deciding rule's, not every absent fact)

- generation: `R14 does not fire (risk_score 9). R45 cannot be checked (cart_items unknown). R15 fires (age 34), R49 fires (tenure_months 17). Escalate beats approve, and the fired escalate already decides the case.` / `<answer>{"decision": "escalate", "rule": "R15", "facts": ["age"], "missing": ["cart_items"]}</answer>`
- channel split: thinking 1,841 characters, reply 302 characters
- gold: `{"decision": "escalate", "facts": ["age"], "missing": [], "rule": "R15"}` — `cart_items` is absent from the facts
  but the deciding rule `R15` reads only `age`, which is present, so the canonical `missing` list is empty
- verifier: `reason 'missing'`, `detail "got ['cart_items'], expected []"`
- the class SFT is expected to fix: the missing class. The decision and the rule are right; the reply lists every absent
  fact instead of the deciding rule's absent reads. The canonical reply shows the exact list.

### `threshold-5048` — class: missing (same class as `override-5011`)

- generation: `R20 fires (amount >= 3000), R35 fires (verified is False), and deny beats escalate. R26 cannot be checked because tenure_months is missing, but that does not change the deny.` / `<answer>{"decision": "deny", "rule": "R35", "facts": ["verified"], "missing": ["tenure_months"]}</answer>`
- channel split: thinking 2,096 characters, reply 279 characters
- gold: `{"decision": "deny", "facts": ["verified"], "missing": [], "rule": "R35"}` — the deciding rule `R35` reads
  `verified` (present); `tenure_months` is absent but `R26` is not the deciding rule
- verifier: `reason 'missing'`, `detail "got ['tenure_months'], expected []"`
- the class SFT is expected to fix: the missing class, as above.

## Effort `default` (4)

### `missing-5022` — class: format (a cap truncation, the reply empty)

- generation: `''`; channel split: thinking 8,069 characters, reply 0 characters; the cap was reached inside the thinking
- gold: `{"decision": "escalate", "facts": [], "missing": ["verified"], "rule": "R23"}`
- verifier: `reason 'format'`, `detail '0 <answer> blocks'`
- the class SFT is expected to fix: the format class, as at effort low.

### `missing-5052` — class: format (a cap truncation, the reply empty)

- generation: `''`; channel split: thinking 7,792 characters, reply 0 characters; the cap was reached inside the thinking
- gold: `{"decision": "escalate", "facts": [], "missing": ["kyc_level"], "rule": "R44"}`
- verifier: `reason 'format'`, `detail '0 <answer> blocks'`
- the class SFT is expected to fix: the format class, as at effort low.

### `override-5011` — class: missing

- generation: `R14 does not fire (risk_score 9). R45 cannot be checked (cart_items missing). R15 fires (age 34), and R49 also fires (tenure_months 17); escalate beats approve.` / `<answer>{"decision": "escalate", "rule": "R15", "facts": ["age"], "missing": ["cart_items"]}</answer>`
- channel split: thinking 3,932 characters, reply 262 characters
- gold: `{"decision": "escalate", "facts": ["age"], "missing": [], "rule": "R15"}`
- verifier: `reason 'missing'`, `detail "got ['cart_items'], expected []"`
- the class SFT is expected to fix: the missing class, as above.

### `threshold-5048` — class: missing

- generation: `R20 fires escalate, R35 fires deny, and deny wins; R26 cannot be checked because tenure_months is missing.` / `<answer>{"decision": "deny", "rule": "R35", "facts": ["verified"], "missing": ["tenure_months"]}</answer>`
- channel split: thinking 3,192 characters, reply 212 characters
- gold: `{"decision": "deny", "facts": ["verified"], "missing": [], "rule": "R35"}`
- verifier: `reason 'missing'`, `detail "got ['tenure_months'], expected []"`
- the class SFT is expected to fix: the missing class, as above.

## What these say for the claim

No failure is a reasoning failure: on every item the base model chose the right decision and the right deciding rule
(`override-5011`, `threshold-5048`) or ran out of cap before answering (`missing-5022`, `missing-5052`). Both classes are
the classes an SFT on the canonical reply should fix, which is why the pre-registration's minimum effect is +15 pp: the
adapter must repair the format class and the missing class, not learn the task from nothing. The two empty replies also
name the cap as a stop condition: at 2,048 tokens the thinking alone can reach the cap, so stage0's truncation rate is
measured before any training (the pre-registration's stop at 0.10).

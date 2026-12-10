# calendar_exact_v1 pipeline

Generator, verifier, row converter and tests for Track 14 (`ft-gemma`): exact calendar
and time-zone arithmetic on Gemma 4 26B-A4B. Standard library only; no network, no installs.

## Files

| file | what it is |
|---|---|
| `calendar_exact.py` | the verifier. `verify(completion, item) -> 0 or 1`, `canonical(answer_type, text, enum=None)`, `visible_answer(completion)`, `ANSWER_TYPES`. Pure stdlib, deterministic, no execution of model output. |
| `generate_data.py` | the generator. Seeded, byte-identical on regeneration. Every gold is computed twice by independent solvers (`datetime` / `zoneinfo` on one side, ordinal and minute arithmetic on the other); a disagreement, a gold that fails `verify`, or a non-zero overlap raises and nothing is written. |
| `to_halo_rows.py` | converts an item JSONL into Halo SFT rows, one row per item, in input order (see `to_halo_rows`). |
| `test_calendar_exact.py` | standalone tests (no pytest). One `test <name> PASS\|FAIL\|SKIPPED` line per check, final line `SUMMARY failures=N`, exit code 0 or 1. |

### Verifier rule

1. The visible answer is everything after the LAST `<channel|>` marker; with no marker, the whole completion.
2. The answer line is the LAST line matching `^\s*ANSWER:\s*(.*?)\s*$` (keyword case-sensitive). None: 0.
3. Strict parse by `item["answer_type"]`, rendered to canonical form:
   `date` `YYYY-MM-DD` (real date), `datetime` `YYYY-MM-DDTHH:MM`, `instant`
   `YYYY-MM-DDTHH:MM:SSZ` (also `+00:00`), `int` digits only (optional leading `+`),
   `enum` one word, case-folded against `item["enum"]`.
4. Reward 1 iff the canonical rendering equals `item["gold"]`. No partial credit.

### Item schema (one JSON object per line, keys in this order)

`item_id` `<split>-<family>-<level>-<index:05d>`, `split`, `family`, `level`
(`simple` | `moderate` | `challenging`), `answer_type`, `gold` (canonical string),
`enum` (list, only for `enum`), `params` (the inputs the solvers consumed, see `params`),
`question` (the full user turn; it ends with the fixed instruction sentence of its answer
type), `reasoning` (numbered plain-text steps, `Step 1: ...`, one per line; becomes the
assistant's `reasoning_content`), `uniqueness_key` (family, template id, sorted entities,
sorted date atoms), `zones`, `holidays` (`YYYY-MM-DD`), `names`, `date_atoms`.

Splits and counts (full scale): `sft_train` 1200, `bon_prompts` 400, `calibration` 160,
`eval_seen` 120, `eval_ood` 60, `eval_canary` 60. `--scale small` divides every per-family
count by 5 (minimum 2) and is for tests.

Zero overlap holds by construction: disjoint year windows per split, five disjoint zone
pools, per-split holiday names and person names, and even days in `sft_train` versus odd
days in `bon_prompts` (they share the years 2001 to 2009). `OVERLAP_PROOF.json` then
gates, for every pair of splits, the intersection sizes of uniqueness keys, normalized
questions, question 8-grams, zones, holiday dates, date atoms and names at 0.

The 8-gram gate is stated exactly in the file's `ngram_definition`: whitespace-delimited
words of the question without its instruction sentence, dates kept whole. Under that
tokenization every 8-word window of a seen-family question holds a date, a zone, a person
name or the split letter of a holiday name that no other split's question holds, except
the whole eight-word question of the two date-answer variants `nth_weekday` and
`monday_of_week`, which fixes a result date that belongs to one split only.
`window_audit` in the file counts the windows and the generator raises if the statement
fails on the written data. The file also carries `reported_similarity` per pair, for
information only, on `re.findall(r"\w+")` tokens (so `2001-03-14` splits into three
words): the largest Jaccard similarity of two questions' word sets and of their 8-gram
sets, each with the two item ids. Splits do share template phrases under that tokenization,
never a whole question.

Outputs per run: six JSONL files (sorted by `item_id`, newline-terminated), `MANIFEST.json`
(generator and verifier sha256, arguments, Python version, tz database version, zone pools,
year windows, per-split row counts with sha256 and byte size, counts per family, level and
answer type) and `OVERLAP_PROOF.json`.

## params

Plain values only (strings, integers, lists of those): the inputs the two solvers
consumed, so a third solver re-derives every gold from `params` alone without parsing the
question. The test suite does exactly that for all sixteen families. A local time is a
wall clock without an offset, written `YYYY-MM-DDTHH:MM`.

| family | keys | gold |
|---|---|---|
| `duration_arith` | `start`, `operation` (`plus` or `minus`), `weeks`, `days`, `hours`, `minutes` | `start` plus or minus the compound duration |
| `business_days` | `start`, `n`, `holidays` | the n-th Monday-to-Friday day after `start` that is not in `holidays` |
| `tz_convert` | `local`, `from_zone`, `to_zone` | the same instant in `to_zone` |
| `weekday_nth` | `year`, `month`, `weekday`, `n`; or `date`, `weekday_names` | the n-th `weekday` of that month; or `weekday_names` at the ISO weekday of `date` (Monday is 0) |
| `iso_week` | `date`; or `iso_year`, `iso_week` | the ISO week number of `date`; or the Monday of that ISO week |
| `elapsed` | `start`, `start_zone`, `end`, `end_zone`, `unit` (`minutes`, `hours`, `days`) | whole units of 1, 60 or 1440 minutes between the two instants, floor |
| `recurrence` | `start`, `weekdays`, `k`, `holidays` | the k-th day on or after `start` that is a `weekdays` day and not in `holidays` |
| `meeting_slot` | `date`, `zone_a`, `window_a` (two `HH:MM`), `zone_b`, `window_b`, `slot_minutes`, `grid_minutes` | the earliest slot start in `zone_a`, on the grid, inside both windows |
| `day_count_conv` | `convention` (`ACT/365` or `30/360 US`), `start`, `end` | accrual days from `start` to `end` |
| `roll_conv` | `date`, `convention` (`Following` or `Modified Following`), `holidays` | the business day `date` rolls to |
| `epoch_conv` | `instant` (`YYYY-MM-DDTHH:MM:SSZ`); or `unix_seconds` | seconds since `1970-01-01T00:00:00Z`; or the UTC instant |
| `age_exact` | `birth_date`, `as_of` | whole months of age on `as_of` |
| `arith_word` | `template`, then the template's numbers (below) | the word problem's result |
| `round_format` | `template`, `halves_round` (`up`), then the template's numbers (below) | the rounded value |
| `unit_convert` | `template`, `value`, `from_unit`, `to_unit`, `units_per`; `two_step` adds `extra_value`, `extra_unit`, `extra_units_per` | `to_small`: `value x units_per`; `to_big`: `value / units_per` (exact); `two_step`: `value x units_per + extra_value x extra_units_per` |
| `select_list` | `template`, `values`, and `k` for the two k-th variants | `kth_smallest`: sorted `values` at `k - 1`; `kth_largest`: at `-k`; `sum_two_largest`: the sum of the two largest |

`arith_word` templates:

| `template` | keys | gold |
|---|---|---|
| `inventory` | `start`, `delivery`, `shipped`, `second_delivery` | `start + delivery - shipped + second_delivery` |
| `bus` | `start`, `board_first_stop`, `alight_first_stop`, `board_second_stop`, `alight_second_stop` | `start + board_first_stop - alight_first_stop + board_second_stop - alight_second_stop` |
| `shop_change` | `name`, `count`, `price`, `paid` | `paid - count x price` |
| `travel_legs` | `monday_km`, `tuesday_km`, `wednesday_less_km` | `monday_km + tuesday_km + monday_km - wednesday_less_km` |
| `tickets` | `adult_tickets`, `adult_price`, `child_tickets`, `child_price` | `adult_tickets x adult_price + child_tickets x child_price` |

`round_format` templates (a value in tenths is an integer: 127 is 12.7):

| `template` | keys | gold |
|---|---|---|
| `round_int` | `value`, `nearest` (10, 100 or 1000) | `value` rounded to the nearest `nearest`, a half rounds up |
| `round_sum` | `addends_in_tenths` | the sum of the addends, rounded to the nearest integer, a half rounds up |
| `round_product` | `factors_in_tenths` (two) | the product, rounded to the nearest integer, a half rounds up |

## to_halo_rows

```
{"messages": [{"role": "user", "content": <question>},
              {"role": "assistant", "content": "ANSWER: <gold>", "reasoning_content": <reasoning>}],
 "reasoning_effort": "medium"}
```

No system turn is written. The pinned template
(`jinja-templates/gemma4/gemma4-reasoning-effort.jinja`, lines 187-218) writes the effort
line itself from the `reasoning_effort` variable, with or without a system message, and
the SFT config passes the row's field through the kit's `reasoning_effort_field` setting:

```
conversation_field: messages
reasoning_effort_field: reasoning_effort
```

The tool refuses (exit code 2, a `REFUSED:` line on stderr, nothing written) when an
item's gold is not canonical, when its answer line does not verify, or when the output
would hold a different number of rows than the input holds items.

## Commands

Set `PYTHONDONTWRITEBYTECODE=1` or pass `-B` so no `__pycache__` appears in the checkout.
The tests write only under the current working directory (a temporary folder they remove).

Host without a time-zone database (partial): the three zone-dependent families
(`tz_convert`, `elapsed`, `meeting_slot`) are skipped, `MANIFEST.json` carries
`complete: false` and `skipped_families`, and the zone-dependent checks print
`SKIPPED (no tz database on this host)`. Never train on a partial folder.

```
set PYTHONDONTWRITEBYTECODE=1
cd /d <work>
py -B <checkout>\ft_gemma\pipeline\test_calendar_exact.py
py -B <checkout>\ft_gemma\pipeline\generate_data.py --out-dir <work>\calendar_exact_v1_host_partial
py -B <checkout>\ft_gemma\pipeline\to_halo_rows.py --items <work>\calendar_exact_v1\sft_train.jsonl --out <work>\sft_train_rows.jsonl
```

Pinned image (full), lane read-only, outputs under `<work>`:

```
docker run --rm -v "<checkout>\ft_gemma:/lane:ro" -v "<work>:/work" -w /work --entrypoint python3 public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 -B /lane/pipeline/test_calendar_exact.py
docker run --rm -v "<checkout>\ft_gemma:/lane:ro" -v "<work>:/work" -w /work --entrypoint python3 public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 -B /lane/pipeline/generate_data.py --out-dir /work/calendar_exact_v1
docker run --rm -v "<checkout>\ft_gemma:/lane:ro" -v "<work>:/work" -w /work --entrypoint python3 public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 -B /lane/pipeline/to_halo_rows.py --items /work/calendar_exact_v1/sft_train.jsonl --out /work/sft_train_rows.jsonl
```

Inside a shell of the image the same steps are:

```
python3 -B pipeline/test_calendar_exact.py
python3 -B pipeline/generate_data.py --out-dir <out-dir> [--scale small] [--seed 20260401]
python3 -B pipeline/to_halo_rows.py --items <out-dir>/sft_train.jsonl --out <rows.jsonl>
```

Before using a generated folder, check `MANIFEST.json`: `complete` must be `true`,
`generator_sha256` and `verifier_sha256` must match the files you ship, and
`OVERLAP_PROOF.json` must say `all_zero: true`.

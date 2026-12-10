#!/usr/bin/env python3
"""Standalone tests for ``calendar_exact.py``, ``generate_data.py`` and ``to_halo_rows.py`` (no pytest).

Run from any writable directory; it imports the three modules from its own folder
and writes only under the current working directory (a temporary folder that it
removes at the end). On a host without an IANA time-zone database the
zone-dependent checks print ``SKIPPED (no tz database on this host)`` and every
zone-free check still runs.

Output: one ``test <name> PASS|FAIL|SKIPPED ...`` line per check and a final
``SUMMARY failures=N``. Exit code 0 when nothing failed, else 1.
"""

import contextlib
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import date, datetime, timedelta, timezone
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import calendar_exact as ce  # noqa: E402
import generate_data as gd  # noqa: E402
import to_halo_rows as thr  # noqa: E402

try:
    import zoneinfo
    try:
        zoneinfo.ZoneInfo("Europe/Berlin")
        HAVE_TZ = True
    except Exception:
        HAVE_TZ = False
except ImportError:
    HAVE_TZ = False

SKIP_NOTE = "SKIPPED (no tz database on this host)"
PASSED = []
FAILED = []
SKIPPED = []


def check(name, fn, zone=False):
    if zone and not HAVE_TZ:
        print("test %s %s" % (name, SKIP_NOTE))
        SKIPPED.append(name)
        return
    try:
        detail = fn()
    except Exception as exc:  # noqa: BLE001
        print("test %s FAIL %s: %s" % (name, type(exc).__name__, exc))
        FAILED.append(name)
        return
    print("test %s PASS%s" % (name, (" " + detail) if detail else ""))
    PASSED.append(name)


def expect(condition, message):
    if not condition:
        raise AssertionError(message)


# ---------------------------------------------------------------------------
# Verifier fixtures
# ---------------------------------------------------------------------------

def item(answer_type, gold, enum=None):
    it = {"answer_type": answer_type, "gold": gold}
    if enum is not None:
        it["enum"] = enum
    return it


WEEK = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
DATE_ITEM = item("date", "2026-03-31")
DT_ITEM = item("datetime", "2026-03-29T09:30")
INSTANT_ITEM = item("instant", "2026-03-29T07:30:00Z")
INT_ITEM = item("int", "45")
ENUM_ITEM = item("enum", "Tuesday", WEEK)


def completion(value, thought=None):
    if thought is None:
        return "ANSWER: %s" % value
    return "<|channel>thought\n%s\n<channel|>ANSWER: %s" % (thought, value)


def score(comp, it, expected):
    got = ce.verify(comp, it)
    expect(got == expected, "%r against %r gave %d, expected %d" % (comp, it, got, expected))


# ---------------------------------------------------------------------------
# Verifier checks (zone-free)
# ---------------------------------------------------------------------------

def verifier_each_type_canonical():
    score(completion("2026-03-31"), DATE_ITEM, 1)
    score(completion("2026-03-29T09:30"), DT_ITEM, 1)
    score(completion("2026-03-29T07:30:00Z"), INSTANT_ITEM, 1)
    score(completion("45"), INT_ITEM, 1)
    score(completion("Tuesday"), ENUM_ITEM, 1)
    return None


def verifier_instant_accepts_z_and_utc_offset():
    score(completion("2026-03-29T07:30:00Z"), INSTANT_ITEM, 1)
    score(completion("2026-03-29T07:30:00+00:00"), INSTANT_ITEM, 1)
    score(completion("2026-03-29T07:30:00+01:00"), INSTANT_ITEM, 0)
    score(completion("2026-03-29T07:30:00-05:00"), INSTANT_ITEM, 0)
    score(completion("2026-03-29T07:30:00+0000"), INSTANT_ITEM, 0)
    score(completion("2026-03-29T07:30:00z"), INSTANT_ITEM, 0)
    score(completion("2024-02-29T00:00:00Z"), item("instant", "2024-02-29T00:00:00Z"), 1)
    score(completion("2023-02-29T00:00:00Z"), item("instant", "2023-02-29T00:00:00Z"), 0)
    return None


def verifier_int_plus_zeros_only():
    score(completion("45"), INT_ITEM, 1)
    score(completion("+45"), INT_ITEM, 1)
    score(completion("045"), INT_ITEM, 1)
    score(completion("46"), INT_ITEM, 0)
    score(completion("45.0"), INT_ITEM, 0)
    score(completion("1,234"), item("int", "1234"), 0)
    score(completion("45 days"), INT_ITEM, 0)
    score(completion("45%"), INT_ITEM, 0)
    score(completion("-45"), item("int", "-45"), 0)
    score(completion("4 5"), INT_ITEM, 0)
    return None


def verifier_channel_rule():
    score(completion("2026-03-31", "ANSWER: 2020-01-01\nthe year is 2020"), DATE_ITEM, 1)
    score("Reasoning first.\nANSWER: 2020-01-01\n<channel|>ANSWER: 2026-03-31", DATE_ITEM, 1)
    score("<channel|>ANSWER: 2020-01-01<channel|>ANSWER: 2026-03-31", DATE_ITEM, 1)
    score("<channel|>ANSWER: 2026-03-31<channel|>The date is 2020-01-01.", DATE_ITEM, 0)
    return None


def verifier_no_marker_whole_completion():
    score("Some reasoning.\nANSWER: 2026-03-31", DATE_ITEM, 1)
    score("ANSWER: 2026-03-31", DATE_ITEM, 1)
    score("The date is 2026-03-31.", DATE_ITEM, 0)
    return None


def verifier_answer_in_thought_channel_only():
    score("<|channel>thought\nANSWER: 2026-03-31\n<channel|>The date is clear.", DATE_ITEM, 0)
    score("<|channel>thought\nStep 1: done.\n<channel|>final\nANSWER: 2026-03-31", DATE_ITEM, 1)
    return None


def verifier_last_line_rule():
    score("ANSWER: 2020-01-01\nANSWER: 2026-03-31", DATE_ITEM, 1)
    score("ANSWER: 2026-03-31\nANSWER: 2020-01-01", DATE_ITEM, 0)
    score("ANSWER: 2026-03-31\nANSWER:", DATE_ITEM, 0)
    score("ANSWER: 2026-03-31\nanswer: 2020-01-01", DATE_ITEM, 1)
    return None


def verifier_rejects_bad_dates():
    score(completion("2024-02-30"), item("date", "2024-02-30"), 0)
    score(completion("2023-02-29"), item("date", "2023-02-29"), 0)
    score(completion("2024-02-29"), item("date", "2024-02-29"), 1)
    score(completion("2024-13-01"), item("date", "2024-13-01"), 0)
    score(completion("2024-00-10"), item("date", "2024-00-10"), 0)
    score(completion("2024-04-31"), item("date", "2024-04-31"), 0)
    score(completion("26-03-31"), item("date", "26-03-31"), 0)
    score(completion("2026-3-31"), item("date", "2026-3-31"), 0)
    return None


def verifier_rejects_bad_times():
    score(completion("2026-03-29T24:00"), item("datetime", "2026-03-29T24:00"), 0)
    score(completion("2026-03-29T09:60"), item("datetime", "2026-03-29T09:60"), 0)
    score(completion("2026-03-29T23:59"), item("datetime", "2026-03-29T23:59"), 1)
    score(completion("2026-03-29 09:30"), DT_ITEM, 0)
    score(completion("2026-03-29T09:30:00"), DT_ITEM, 0)
    score(completion("2026-03-29T07:30:60Z"), INSTANT_ITEM, 0)
    score(completion("2026-03-29 07:30:00Z"), INSTANT_ITEM, 0)
    return None


def verifier_rejects_lowercase_keyword_and_trailing_text():
    score("answer: 2026-03-31", DATE_ITEM, 0)
    score("Answer: 2026-03-31", DATE_ITEM, 0)
    score("ANSWERS: 2026-03-31", DATE_ITEM, 0)
    score("ANSWER 2026-03-31", DATE_ITEM, 0)
    score("ANSWER: 2026-03-31 (Tuesday)", DATE_ITEM, 0)
    score("ANSWER: 45 credits", INT_ITEM, 0)
    score("ANSWER: The answer is 45", INT_ITEM, 0)
    return None


def verifier_whitespace_tolerance():
    score("  ANSWER:   2026-03-31  \n", DATE_ITEM, 1)
    score("\tANSWER:\t45", INT_ITEM, 1)
    score("ANSWER: 2026-03-31\r\n", DATE_ITEM, 1)
    score("ANSWER: 2026-03-30", DATE_ITEM, 0)
    return None


def verifier_enum_casefold_and_closed_list():
    score(completion("tuesday"), ENUM_ITEM, 1)
    score(completion("TUESDAY"), ENUM_ITEM, 1)
    score(completion("Tuesday"), ENUM_ITEM, 1)
    score(completion("Tue"), ENUM_ITEM, 0)
    score(completion("Tuesday."), ENUM_ITEM, 0)
    score(completion("Tuesday "), ENUM_ITEM, 1)
    score(completion("Friday"), item("enum", "Friday", WEEK[:4]), 0)
    score(completion("Sunday"), item("enum", "Sunday", ["Sun"]), 0)
    score(completion("one two"), item("enum", "one two", ["one two", "x"]), 0)
    return None


def verifier_canonical_function():
    expect(ce.canonical("date", " 2026-03-31 ") == "2026-03-31", "date canonical")
    expect(ce.canonical("date", "2024-02-30") is None, "bad date")
    expect(ce.canonical("datetime", "2026-03-29T09:30") == "2026-03-29T09:30", "datetime canonical")
    expect(ce.canonical("datetime", "2026-03-29T24:00") is None, "24:00")
    expect(ce.canonical("instant", "2026-03-29T07:30:00+00:00") == "2026-03-29T07:30:00Z", "offset")
    expect(ce.canonical("instant", "2026-03-29T07:30:00+02:00") is None, "other offset")
    expect(ce.canonical("int", "+007") == "7", "int canonical")
    expect(ce.canonical("int", "7.0") is None, "decimal")
    expect(ce.canonical("enum", "WEDNESDAY", WEEK) == "Wednesday", "enum canonical")
    expect(ce.canonical("enum", "Never", WEEK) is None, "enum closed list")
    expect(ce.canonical("unknown", "x") is None, "unknown type")
    expect(ce.canonical("int", None) is None, "None value")
    return None


def verifier_visible_answer_function():
    expect(ce.visible_answer("a<channel|>b") == "b", "after last marker")
    expect(ce.visible_answer("a<channel|>b<channel|>c") == "c", "last of several")
    expect(ce.visible_answer("no marker") == "no marker", "no marker")
    return None


def verifier_answer_types_constant():
    expect(tuple(ce.ANSWER_TYPES) == ("date", "datetime", "instant", "int", "enum"), "ANSWER_TYPES")
    score(completion("45"), {"answer_type": "int", "gold": 45}, 1)
    return None


# ---------------------------------------------------------------------------
# Small generation (one run, shared by the checks below)
# ---------------------------------------------------------------------------

WORK = None
DATA = None
MANIFEST = None
ITEMS = {}
GEN_ERROR = None


def small_generation():
    global WORK, DATA, MANIFEST, ITEMS, GEN_ERROR
    WORK = tempfile.mkdtemp(prefix="ft_gemma_test_", dir=os.getcwd())
    DATA = os.path.join(WORK, "small")
    started = time.time()
    try:
        MANIFEST = gd.generate(DATA, "small", 20260401)
    except Exception as exc:  # noqa: BLE001
        GEN_ERROR = "%s: %s" % (type(exc).__name__, exc)
        raise
    for split in gd.SPLITS:
        rows = []
        with open(os.path.join(DATA, split + ".jsonl"), "r", encoding="utf-8", newline="") as handle:
            for line in handle:
                rows.append(json.loads(line))
        ITEMS[split] = rows
    return "rows=%d seconds=%.1f tz=%s complete=%s" % (
        MANIFEST["total_rows"], time.time() - started, MANIFEST["tz_database_version"], MANIFEST["complete"])


def ready():
    expect(GEN_ERROR is None, "small generation failed: %s" % GEN_ERROR)
    return MANIFEST, ITEMS


def wrong_value(it):
    kind, gold = it["answer_type"], it["gold"]
    if kind == "date":
        return (date.fromisoformat(gold) + timedelta(days=1)).isoformat()
    if kind == "datetime":
        return (datetime.fromisoformat(gold) + timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M")
    if kind == "instant":
        return (datetime.fromisoformat(gold[:-1]) + timedelta(seconds=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    if kind == "int":
        return str(int(gold) + 1)
    return [option for option in it["enum"] if option != gold][0]


def all_items():
    for split in gd.SPLITS:
        for it in ITEMS[split]:
            yield it


def golds_score_one_on_own_derivation():
    ready()
    count = 0
    for it in all_items():
        comp = "<|channel>thought\n%s\n<channel|>ANSWER: %s" % (it["reasoning"], it["gold"])
        expect(ce.verify(comp, it) == 1, "%s does not verify on its own derivation" % it["item_id"])
        count += 1
    return "items=%d" % count


def wrong_golds_score_zero():
    ready()
    for it in all_items():
        wrong = wrong_value(it)
        comp = "<|channel>thought\n%s\n<channel|>ANSWER: %s" % (it["reasoning"], wrong)
        expect(ce.verify(comp, it) == 0, "%s accepts the wrong value %s" % (it["item_id"], wrong))
    return None


def solver_agreement_recorded():
    manifest, items = ready()
    for split in gd.SPLITS:
        summary = manifest["splits"][split]
        expect(summary["solver_agreement"] == {"rows": len(items[split]), "agreed": len(items[split])},
               "solver agreement not recorded for %s" % split)
    return None


def expected_level_counts():
    return {split: gd.level_counts(split, "small") for split in gd.SPLITS}


def families_all_levels(splits, families):
    manifest, items = ready()
    expected = expected_level_counts()
    detail = []
    for split in splits:
        present = manifest["splits"][split]["skipped_families"]
        for family in families:
            expect(family not in present, "%s/%s missing" % (split, family))
            got = manifest["splits"][split]["family_level_counts"][family]
            expect(got == expected[split], "%s/%s level counts %s, expected %s" % (split, family, got, expected[split]))
            for level in gd.LEVELS:
                expect(expected[split][level] > 0, "%s/%s has no %s items" % (split, family, level))
        detail.append("%s=%d" % (split, len(items[split])))
    return " ".join(detail)


def seen_zone_free_families_all_levels():
    return families_all_levels(gd.ZONE_SPLITS[:4], ["duration_arith", "business_days", "weekday_nth", "iso_week", "recurrence"])


def seen_zone_families_all_levels():
    return families_all_levels(gd.ZONE_SPLITS[:4], ["tz_convert", "elapsed", "meeting_slot"])


def ood_families_only_in_eval_ood():
    manifest, items = ready()
    for split in gd.SPLITS:
        for it in items[split]:
            expect(not (split != "eval_ood" and it["family"] in gd.OOD_FAMILIES),
                   "%s carries the unseen family %s" % (it["item_id"], it["family"]))
            expect(not (split != "eval_ood" and it["split"] == "eval_ood"), "split field")
    got = manifest["splits"]["eval_ood"]["family_counts"]
    expect(sorted(got) == sorted(gd.OOD_FAMILIES), "eval_ood families %s" % sorted(got))
    expect(manifest["splits"]["eval_ood"]["family_level_counts"]["age_exact"] == gd.level_counts("eval_ood", "small"), "age levels")
    return "families=%s" % ",".join(sorted(got))


def canary_families_only_in_eval_canary():
    manifest, items = ready()
    for split in gd.SPLITS:
        for it in items[split]:
            if split == "eval_canary":
                expect(it["family"] in gd.CANARY_FAMILIES, "%s is not a canary" % it["item_id"])
                expect(it["date_atoms"] == [] and it["holidays"] == [] and it["zones"] == [], "%s carries dates" % it["item_id"])
            else:
                expect(it["family"] not in gd.CANARY_FAMILIES, "%s carries the canary family %s" % (it["item_id"], it["family"]))
    got = manifest["splits"]["eval_canary"]["family_counts"]
    expect(sorted(got) == sorted(gd.CANARY_FAMILIES), "eval_canary families %s" % sorted(got))
    expect(manifest["splits"]["eval_canary"]["family_level_counts"]["select_list"] == gd.level_counts("eval_canary", "small"), "levels")
    return "families=%s" % ",".join(sorted(got))


def questions_end_with_instruction():
    ready()
    for it in all_items():
        suffix = gd.INSTRUCTIONS[it["answer_type"]]
        expect(suffix.startswith(" End your reply with exactly one line of the form `ANSWER: "),
               "instruction sentence %r" % suffix)
        expect(it["question"].endswith(suffix), "%s does not end with its instruction" % it["item_id"])
    expect(len(set(gd.INSTRUCTIONS.values())) == len(gd.INSTRUCTIONS), "instruction sentences must differ per type")
    return None


def reasoning_has_two_steps():
    ready()
    pattern = re.compile(r"^Step (\d+): .+$")
    for it in all_items():
        lines = it["reasoning"].split("\n")
        expect(len(lines) >= 2, "%s has fewer than two reasoning lines" % it["item_id"])
        for index, line in enumerate(lines, 1):
            match = pattern.match(line)
            expect(match is not None and int(match.group(1)) == index, "%s reasoning line %r" % (it["item_id"], line))
    return None


def item_ids_consistent():
    ready()
    for split in gd.SPLITS:
        seen = set()
        highest = {}
        for it in ITEMS[split]:
            expect(it["item_id"] not in seen, "duplicate id %s" % it["item_id"])
            seen.add(it["item_id"])
            parts = it["item_id"].split("-")
            expect(len(parts) == 4 and parts[0] == it["split"] == split and parts[1] == it["family"] and parts[2] == it["level"],
                   "%s does not match its fields" % it["item_id"])
            expect(re.fullmatch(r"\d{5}", parts[3]) is not None, "%s index format" % it["item_id"])
            key = (it["family"], it["level"])
            highest[key] = max(highest.get(key, -1), int(parts[3]))
        for key, top in highest.items():
            expect(top == sum(1 for it in ITEMS[split] if (it["family"], it["level"]) == key) - 1,
                   "%s %s indices are not contiguous from 0" % (split, key))
        ids = [it["item_id"] for it in ITEMS[split]]
        expect(ids == sorted(ids), "%s is not sorted by item_id" % split)
    return None


def item_keys_exact_order():
    ready()
    for it in all_items():
        keys = list(it.keys())
        expected = [key for key in gd.ITEM_KEYS if key != "enum" or it["answer_type"] == "enum"]
        expect(keys == expected, "%s keys %s" % (it["item_id"], keys))
        expect(it["level"] in gd.LEVELS and it["answer_type"] in ce.ANSWER_TYPES, "%s enums" % it["item_id"])
        expect(isinstance(it["gold"], str) and ce.canonical(it["answer_type"], it["gold"], it.get("enum")) == it["gold"],
               "%s gold is not canonical" % it["item_id"])
        for field in ("zones", "holidays", "names", "date_atoms", "uniqueness_key"):
            expect(isinstance(it[field], list), "%s %s" % (it["item_id"], field))
        expect(len(it["uniqueness_key"]) == 4 and it["uniqueness_key"][0] == it["family"], "%s key shape" % it["item_id"])
        expect(it["date_atoms"] == sorted(set(it["date_atoms"])), "%s date atoms" % it["item_id"])
        expect(set(it["holidays"]) <= set(it["date_atoms"]), "%s holidays not in date atoms" % it["item_id"])
    return None


def zone_pools_disjoint():
    manifest, items = ready()
    pools = manifest["zone_pools"]
    expect(sorted(pools) == sorted(gd.ZONE_SPLITS), "pools %s" % sorted(pools))
    union = [zone for pool in pools.values() for zone in pool]
    expect(len(union) == len(set(union)) == manifest["zone_count"], "zone union has duplicates")
    expect(len(union) > 0, "no zones loaded")
    sizes = [len(pools[split]) for split in gd.ZONE_SPLITS]
    expect(max(sizes) - min(sizes) <= 1, "uneven pools %s" % sizes)
    for split in gd.SPLITS:
        for it in items[split]:
            for zone in it["zones"]:
                expect(zone in pools[split], "%s uses %s outside its pool" % (it["item_id"], zone))
    return "zones=%d sizes=%s" % (len(union), sizes)


def year_windows_respected():
    ready()
    for it in all_items():
        low, high = gd.YEAR_WINDOWS[it["split"]]
        for atom in it["date_atoms"]:
            year = int(atom[0:4])
            expect(low <= year <= high, "%s has %s outside %s" % (it["item_id"], atom, gd.YEAR_WINDOWS[it["split"]]))
            date.fromisoformat(atom)
    return None


def day_parity_respected():
    ready()
    counts = {"sft_train": 0, "bon_prompts": 0}
    for split, parity in gd.DAY_PARITY.items():
        for it in ITEMS[split]:
            for atom in it["date_atoms"]:
                expect(int(atom[8:10]) % 2 == parity, "%s breaks the day parity (%s)" % (it["item_id"], atom))
                counts[split] += 1
    return " ".join("%s=%d" % kv for kv in sorted(counts.items()))


def overlap_proof_all_zero():
    ready()
    with open(os.path.join(DATA, "OVERLAP_PROOF.json"), "r", encoding="utf-8") as handle:
        proof = json.load(handle)
    expect(proof["all_zero"] is True, "all_zero")
    expect(proof["pair_count"] == len(proof["pairs"]) == 15, "pair count %s" % len(proof["pairs"]))
    expect(sorted(proof["in_split_duplicate_keys"]) == sorted(gd.SPLITS), "duplicates map")
    expect(all(value == 0 for value in proof["in_split_duplicate_keys"].values()), "in-split duplicate keys")
    seen_pairs = set()
    for entry in proof["pairs"]:
        for field in ("uniqueness_keys", "normalized_questions", "question_8grams", "zones",
                      "holiday_dates", "date_atoms", "names"):
            expect(entry[field] == 0, "%s/%s %s = %s" % (entry["a"], entry["b"], field, entry[field]))
        seen_pairs.add((entry["a"], entry["b"]))
    expect(len(seen_pairs) == 15, "pairs repeated")
    return "pairs=15 fields=7 all zero"


def own_ngrams(text, n=8):
    words = text.lower().split()
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def overlap_proof_recomputed():
    ready()
    features = {}
    for split in gd.SPLITS:
        questions = {" ".join(it["question"].split()).lower() for it in ITEMS[split]}
        dates = {atom for it in ITEMS[split] for atom in it["date_atoms"]}
        grams = set()
        for it in ITEMS[split]:
            body = it["question"][: len(it["question"]) - len(gd.INSTRUCTIONS[it["answer_type"]])]
            grams |= own_ngrams(body)
        features[split] = (questions, dates, grams)
    checked = 0
    for i, first in enumerate(gd.SPLITS):
        for second in gd.SPLITS[i + 1:]:
            expect(not (features[first][0] & features[second][0]), "normalized questions collide: %s/%s" % (first, second))
            expect(not (features[first][1] & features[second][1]), "date atoms collide: %s/%s" % (first, second))
            expect(not (features[first][2] & features[second][2]), "8-grams collide: %s/%s" % (first, second))
            checked += 1
    for split in gd.SPLITS:
        keys = [json.dumps(it["uniqueness_key"], sort_keys=True) for it in ITEMS[split]]
        expect(len(keys) == len(set(keys)), "%s repeats a uniqueness key" % split)
        questions = [" ".join(it["question"].split()).lower() for it in ITEMS[split]]
        expect(len(questions) == len(set(questions)), "%s repeats a question" % split)
    return "pairs=%d recomputed questions, date atoms and 8-grams" % checked


def byte_identical_regeneration():
    ready()
    second = os.path.join(WORK, "small_again")
    gd.generate(second, "small", 20260401)
    names = sorted(os.listdir(DATA))
    expect(names == sorted(os.listdir(second)), "file lists differ")
    expect("MANIFEST.json" in names and "OVERLAP_PROOF.json" in names, "missing outputs")
    for name in names:
        with open(os.path.join(DATA, name), "rb") as handle:
            first_bytes = handle.read()
        with open(os.path.join(second, name), "rb") as handle:
            second_bytes = handle.read()
        expect(first_bytes == second_bytes, "%s differs on regeneration" % name)
    with open(os.path.join(second, "MANIFEST.json"), "r", encoding="utf-8") as handle:
        expect(json.load(handle) == MANIFEST, "MANIFEST differs")
    return "files=%d identical" % len(names)


def fail_loud_on_bad_solver():
    expect(GEN_ERROR is None, "small generation failed: %s" % GEN_ERROR)
    ctx = gd.Context(20260401, "small", HAVE_TZ)
    cases = [
        ("f1_solver_b", "sft_train", "duration_arith", "simple", lambda *args: datetime(2000, 1, 1)),
        ("g4_solver_b", "eval_ood", "age_exact", "simple", lambda *args: -1),
        ("c3_solver_b", "eval_canary", "unit_convert", "simple", lambda *args: 1),
        ("f5_week_solver_b", "calibration", "iso_week", "simple", lambda *args: 7),
    ]
    for attribute, split, family, level, bad in cases:
        original = getattr(gd, attribute)
        setattr(gd, attribute, bad)
        try:
            raised = None
            try:
                gd.make_item(ctx, split, family, level, 0)
            except gd.GeneratorError as exc:
                raised = exc
            expect(raised is not None, "a wrong %s did not raise" % attribute)
        finally:
            setattr(gd, attribute, original)
    return "patched solvers=%d" % len(cases)


def fail_loud_on_overlap():
    expect(GEN_ERROR is None, "small generation failed: %s" % GEN_ERROR)
    original = gd.compute_overlap_proof
    sample = {split: [{"item_id": "%s-sample" % split, "family": "x", "uniqueness_key": ["x", "y", [], []], "question": "q",
                       "answer_type": "int", "zones": [], "holidays": [], "date_atoms": [], "names": []}] for split in gd.SPLITS}
    proof = original(sample)
    expect(proof["all_zero"] is False, "identical items in two splits must fail the proof")
    expect(proof["pairs"][0]["reported_similarity"]["max_word_jaccard"] == 1.0
           and proof["pairs"][0]["reported_similarity"]["shared_whole_questions"] == 1,
           "identical questions must show a word Jaccard of 1 and one shared whole question")
    gd.compute_overlap_proof = lambda items: dict(original(items), all_zero=False)
    try:
        raised = None
        try:
            gd.generate(os.path.join(WORK, "overlap"), "small", 20260401)
        except gd.GeneratorError as exc:
            raised = exc
        expect(raised is not None, "a non-zero overlap did not raise")
        expect(not os.path.exists(os.path.join(WORK, "overlap")), "files were written despite a failed proof")
    finally:
        gd.compute_overlap_proof = original
    return None


def manifest_hashes_and_counts():
    manifest, items = ready()
    with open(os.path.join(HERE, "generate_data.py"), "rb") as handle:
        expect(manifest["generator_sha256"] == hashlib.sha256(handle.read()).hexdigest(), "generator sha256")
    with open(os.path.join(HERE, "calendar_exact.py"), "rb") as handle:
        expect(manifest["verifier_sha256"] == hashlib.sha256(handle.read()).hexdigest(), "verifier sha256")
    expect(manifest["python_version"] == platform_version(), "python version")
    expect(manifest["arguments"] == {"scale": "small", "seed": 20260401}, "arguments")
    expect(manifest["year_windows"] == {s: list(gd.YEAR_WINDOWS[s]) for s in gd.SPLITS}, "year windows")
    total = 0
    for split in gd.SPLITS:
        summary = manifest["splits"][split]
        path = os.path.join(DATA, summary["file"])
        with open(path, "rb") as handle:
            data = handle.read()
        expect(summary["sha256"] == hashlib.sha256(data).hexdigest(), "%s sha256" % split)
        expect(summary["bytes"] == len(data), "%s byte size" % split)
        expect(summary["rows"] == len(items[split]), "%s rows" % split)
        expect(summary["rows"] == sum(summary["family_counts"].values()) == sum(summary["level_counts"].values()),
               "%s count totals" % split)
        expect(summary["rows"] == sum(summary["answer_type_counts"].values()), "%s answer types" % split)
        total += summary["rows"]
    expect(manifest["total_rows"] == total, "total rows")
    return "rows=%d python=%s" % (total, manifest["python_version"])


def platform_version():
    import platform
    return platform.python_version()


def files_are_lf_sorted_jsonl():
    ready()
    for split in gd.SPLITS:
        with open(os.path.join(DATA, split + ".jsonl"), "rb") as handle:
            data = handle.read()
        expect(b"\r" not in data, "%s has CR bytes" % split)
        expect(data.endswith(b"\n") and not data.endswith(b"\n\n"), "%s newline" % split)
        expect(not data.startswith(b"\xef\xbb\xbf"), "%s BOM" % split)
        lines = data.decode("utf-8").split("\n")[:-1]
        ids = [json.loads(line)["item_id"] for line in lines]
        expect(ids == sorted(ids), "%s not sorted" % split)
        expect(len(ids) == len(set(ids)), "%s duplicate ids" % split)
    for name in ("MANIFEST.json", "OVERLAP_PROOF.json"):
        with open(os.path.join(DATA, name), "rb") as handle:
            expect(b"\r" not in handle.read(), "%s has CR bytes" % name)
    return None


def complete_flag_matches_host():
    manifest, items = ready()
    if HAVE_TZ:
        expect(manifest["complete"] is True and manifest["skipped_families"] == [], "complete run must skip nothing")
        for split in gd.ZONE_SPLITS[:4]:
            for family in ("tz_convert", "elapsed", "meeting_slot"):
                expect(family in manifest["splits"][split]["family_counts"], "%s/%s missing" % (split, family))
        return "complete tz=%s source=%r" % (manifest["tz_database_version"], manifest["tz_database_source_line"])
    expect(manifest["complete"] is False, "partial run must be marked incomplete")
    expect(sorted(manifest["skipped_families"]) == ["elapsed", "meeting_slot", "tz_convert"], "skipped families")
    expect(manifest["tz_database_version"] == "unknown", "tz version on a host without a database")
    for split in gd.SPLITS:
        for it in items[split]:
            expect(it["zones"] == [], "%s has zones without a database" % it["item_id"])
    return "partial as expected on this host"


# ---------------------------------------------------------------------------
# Zone-dependent re-verification (inside the image only)
# ---------------------------------------------------------------------------

def zone_recheck_tz_convert():
    manifest, items = ready()
    checked = levels = 0
    pattern_a = re.compile(r"^What is the date and time in (\S+) when it is (\d{4}-\d\d-\d\d) (\d\d:\d\d) in (\S+)\? End your reply")
    pattern_b = re.compile(r"^When it is (\d{4}-\d\d-\d\d) (\d\d:\d\d) in (\S+), what is the date and time in (\S+)\? End your reply")
    for split in gd.ZONE_SPLITS[:4]:
        for it in items[split]:
            if it["family"] != "tz_convert":
                continue
            match = pattern_a.match(it["question"])
            if match:
                zone_b, day, clock, zone_a = match.groups()
            else:
                match = pattern_b.match(it["question"])
                expect(match is not None, "%s question shape" % it["item_id"])
                day, clock, zone_a, zone_b = match.groups()
            naive = datetime.fromisoformat("%sT%s" % (day, clock))
            converted = naive.replace(tzinfo=zoneinfo.ZoneInfo(zone_a)).astimezone(zoneinfo.ZoneInfo(zone_b))
            expect(converted.strftime("%Y-%m-%dT%H:%M") == it["gold"], "%s gold %s" % (it["item_id"], it["gold"]))
            expect(it["zones"] == sorted([zone_a, zone_b]), "%s zones" % it["item_id"])
            checked += 1
            levels += it["level"] == "challenging"
    expect(checked > 0 and levels > 0, "no tz_convert items")
    return "items=%d challenging=%d" % (checked, levels)


def zone_recheck_elapsed():
    manifest, items = ready()
    checked = 0
    pattern = re.compile(r"^A call starts at (\d{4}-\d\d-\d\d) (\d\d:\d\d) in (\S+) and ends at (\d{4}-\d\d-\d\d) (\d\d:\d\d) "
                         r"in (\S+)\. How many full (minutes|hours|24-hour days) elapsed\? End your reply")
    unit_minutes = {"minutes": 1, "hours": 60, "24-hour days": 1440}
    for split in gd.ZONE_SPLITS[:4]:
        for it in items[split]:
            if it["family"] != "elapsed":
                continue
            match = pattern.match(it["question"])
            expect(match is not None, "%s question shape" % it["item_id"])
            day1, clock1, zone1, day2, clock2, zone2, unit = match.groups()
            first = datetime.fromisoformat("%sT%s" % (day1, clock1)).replace(tzinfo=zoneinfo.ZoneInfo(zone1))
            second = datetime.fromisoformat("%sT%s" % (day2, clock2)).replace(tzinfo=zoneinfo.ZoneInfo(zone2))
            minutes = int((second - first).total_seconds() // 60)
            expect(minutes > 0 and str(minutes // unit_minutes[unit]) == it["gold"], "%s gold %s" % (it["item_id"], it["gold"]))
            checked += 1
    expect(checked > 0, "no elapsed items")
    return "items=%d" % checked


def zone_recheck_meeting_slot():
    manifest, items = ready()
    checked = 0
    # the body continues after the second window; match the prefix only
    pattern = re.compile(r"^(\w+) and (\w+) meet on (\d{4}-\d\d-\d\d) for 60 minutes on the 30-minute grid\. "
                         r"\1 works (\d\d:\d\d) to (\d\d:\d\d) in (\S+)\. \2 works (\d\d:\d\d) to (\d\d:\d\d) in (\S+)\.")
    for split in gd.ZONE_SPLITS[:4]:
        for it in items[split]:
            if it["family"] != "meeting_slot":
                continue
            match = pattern.match(it["question"])
            expect(match is not None, "%s question shape" % it["item_id"])
            name_a, name_b, day, start_a, end_a, zone_a, start_b, end_b, zone_b = match.groups()
            expect(it["names"] == sorted([name_a, name_b]), "%s names" % it["item_id"])
            za, zb = zoneinfo.ZoneInfo(zone_a), zoneinfo.ZoneInfo(zone_b)
            base = date.fromisoformat(day)
            a_start = datetime.combine(base, datetime.strptime(start_a, "%H:%M").time())
            a_end = datetime.combine(base, datetime.strptime(end_a, "%H:%M").time())
            b_start = datetime.combine(base, datetime.strptime(start_b, "%H:%M").time())
            b_end = datetime.combine(base, datetime.strptime(end_b, "%H:%M").time())
            found = None
            slot = a_start
            while slot + timedelta(minutes=60) <= a_end:
                if slot.minute % 30 != 0:
                    slot += timedelta(minutes=10)
                    continue
                other = slot.replace(tzinfo=za).astimezone(zb).replace(tzinfo=None)
                if other.date() == base and b_start <= other and other + timedelta(minutes=60) <= b_end:
                    found = slot
                    break
                slot += timedelta(minutes=10)
            expect(found is not None, "%s has no slot" % it["item_id"])
            expect(found.strftime("%Y-%m-%dT%H:%M") == it["gold"], "%s gold %s, earliest slot %s" % (it["item_id"], it["gold"], found))
            checked += 1
    expect(checked > 0, "no meeting_slot items")
    return "items=%d" % checked


def zone_levels_vary():
    """Challenging tz_convert items sit closer to an offset change than simple ones."""
    manifest, items = ready()
    distances = {"simple": [], "moderate": [], "challenging": []}
    pattern_a = re.compile(r"^What is the date and time in (\S+) when it is (\d{4}-\d\d-\d\d) (\d\d:\d\d) in (\S+)\?")
    pattern_b = re.compile(r"^When it is (\d{4}-\d\d-\d\d) (\d\d:\d\d) in (\S+), what is the date and time in (\S+)\?")
    for split in gd.ZONE_SPLITS[:4]:
        for it in items[split]:
            if it["family"] != "tz_convert":
                continue
            match = pattern_a.match(it["question"])
            if match:
                zone_b, day, clock, zone_a = match.groups()
            else:
                match = pattern_b.match(it["question"])
                expect(match is not None, "%s question shape" % it["item_id"])
                day, clock, zone_a, zone_b = match.groups()
            instant = datetime.fromisoformat("%sT%s" % (day, clock)).replace(tzinfo=zoneinfo.ZoneInfo(zone_a))
            best = None
            for zone in (zone_a, zone_b):
                info = zoneinfo.ZoneInfo(zone)
                previous = instant.astimezone(info).utcoffset()
                for days in range(-370, 371):
                    current = (instant + timedelta(days=days)).astimezone(info).utcoffset()
                    if current != previous:
                        best = abs(days) if best is None else min(best, abs(days))
                    previous = current
            distances[it["level"]].append(best if best is not None else 999)
    expect(distances["simple"] and distances["moderate"] and distances["challenging"], "levels missing")
    simple_far = all(value >= 30 for value in distances["simple"])
    challenging_near = sum(1 for value in distances["challenging"] if value <= 3)
    expect(simple_far, "simple items within 30 days of an offset change: %s" % distances["simple"])
    expect(challenging_near > 0, "no challenging item within 3 days of an offset change")
    return "challenging within 3 days of a transition: %d of %d" % (challenging_near, len(distances["challenging"]))


# ---------------------------------------------------------------------------
# params: the structured inputs, read by a third solver that never sees the question
# ---------------------------------------------------------------------------

WEEK_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
ZONE_FAMILIES = ("tz_convert", "elapsed", "meeting_slot")


def plain(value):
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, str)):
        return True
    return isinstance(value, list) and all(isinstance(v, (int, str)) and not isinstance(v, bool) for v in value)


def item_params_present_and_plain():
    manifest, items = ready()
    families = set()
    for it in all_items():
        keys = list(it)
        expect("params" in keys, "%s has no params" % it["item_id"])
        expect(keys[keys.index("params") - 1] == ("enum" if it["answer_type"] == "enum" else "gold"),
               "%s: params is not right after enum" % it["item_id"])
        params = it["params"]
        expect(isinstance(params, dict) and params, "%s: params is empty" % it["item_id"])
        for key, value in params.items():
            expect(isinstance(key, str) and plain(value), "%s: params %r is not a plain value" % (it["item_id"], value))
        families.add(it["family"])
    present = {family for split in gd.SPLITS for family in manifest["splits"][split]["family_counts"]}
    expect(families == present, "params families %s, data families %s" % (sorted(families), sorted(present)))
    return "families=%d" % len(families)


def clock(text):
    hour, minute = (int(part) for part in text.split(":"))
    return hour, minute


def third_solver(family, p):
    """The gold from ``params`` alone, written here without the generator's code."""
    if family == "duration_arith":
        total = (p["weeks"] * 7 + p["days"]) * 1440 + p["hours"] * 60 + p["minutes"]
        end = datetime.fromisoformat(p["start"]) + timedelta(minutes=total if p["operation"] == "plus" else -total)
        return end.strftime("%Y-%m-%dT%H:%M")
    if family == "business_days":
        current, holidays, found = date.fromisoformat(p["start"]), {date.fromisoformat(h) for h in p["holidays"]}, 0
        while found < p["n"]:
            current += timedelta(days=1)
            if current.weekday() < 5 and current not in holidays:
                found += 1
        return current.isoformat()
    if family == "tz_convert":
        aware = datetime.fromisoformat(p["local"]).replace(tzinfo=zoneinfo.ZoneInfo(p["from_zone"]))
        return aware.astimezone(zoneinfo.ZoneInfo(p["to_zone"])).strftime("%Y-%m-%dT%H:%M")
    if family == "weekday_nth":
        if "date" in p:
            return p["weekday_names"][date.fromisoformat(p["date"]).weekday()]
        first = date(p["year"], p["month"], 1)
        reach = (WEEK_ORDER.index(p["weekday"]) - first.weekday()) % 7 + 7 * (p["n"] - 1)
        return (first + timedelta(days=reach)).isoformat()
    if family == "iso_week":
        if "date" in p:
            return str(date.fromisoformat(p["date"]).isocalendar()[1])
        return date.fromisocalendar(p["iso_year"], p["iso_week"], 1).isoformat()
    if family == "elapsed":
        start = datetime.fromisoformat(p["start"]).replace(tzinfo=zoneinfo.ZoneInfo(p["start_zone"]))
        end = datetime.fromisoformat(p["end"]).replace(tzinfo=zoneinfo.ZoneInfo(p["end_zone"]))
        return str(int((end - start).total_seconds()) // 60 // {"minutes": 1, "hours": 60, "days": 1440}[p["unit"]])
    if family == "recurrence":
        current, holidays, found = date.fromisoformat(p["start"]), {date.fromisoformat(h) for h in p["holidays"]}, 0
        wanted = {WEEK_ORDER.index(name) for name in p["weekdays"]}
        while True:
            if current.weekday() in wanted and current not in holidays:
                found += 1
                if found == p["k"]:
                    return current.isoformat()
            current += timedelta(days=1)
    if family == "meeting_slot":
        day = date.fromisoformat(p["date"])
        zone_a, zone_b = zoneinfo.ZoneInfo(p["zone_a"]), zoneinfo.ZoneInfo(p["zone_b"])
        a_start = datetime(day.year, day.month, day.day, *clock(p["window_a"][0]))
        a_end = datetime(day.year, day.month, day.day, *clock(p["window_a"][1]))
        b_start = datetime(day.year, day.month, day.day, *clock(p["window_b"][0]))
        b_end = datetime(day.year, day.month, day.day, *clock(p["window_b"][1]))
        current = a_start
        while current + timedelta(minutes=p["slot_minutes"]) <= a_end:
            if current.minute % p["grid_minutes"] == 0:
                there = current.replace(tzinfo=zone_a).astimezone(zone_b).replace(tzinfo=None)
                if there.date() == day and b_start <= there and there + timedelta(minutes=p["slot_minutes"]) <= b_end:
                    return current.strftime("%Y-%m-%dT%H:%M")
            current += timedelta(minutes=5)
        raise AssertionError("no slot for %r" % (p,))
    if family == "day_count_conv":
        start, end = date.fromisoformat(p["start"]), date.fromisoformat(p["end"])
        if p["convention"] == "ACT/365":
            return str((end - start).days)
        first_day, last_day = min(start.day, 30), (30 if end.day == 31 and start.day >= 30 else end.day)
        return str(360 * (end.year - start.year) + 30 * (end.month - start.month) + last_day - first_day)
    if family == "roll_conv":
        due, holidays = date.fromisoformat(p["date"]), {date.fromisoformat(h) for h in p["holidays"]}

        def business(day):
            return day.weekday() < 5 and day not in holidays

        forward = due
        while not business(forward):
            forward += timedelta(days=1)
        if p["convention"] == "Modified Following" and forward.month != due.month:
            backward = due
            while not business(backward):
                backward -= timedelta(days=1)
            return backward.isoformat()
        return forward.isoformat()
    if family == "epoch_conv":
        if "instant" in p:
            return str(int(datetime.fromisoformat(p["instant"].replace("Z", "+00:00")).timestamp()))
        return datetime.fromtimestamp(p["unix_seconds"], tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if family == "age_exact":
        born, now = date.fromisoformat(p["birth_date"]), date.fromisoformat(p["as_of"])
        return str((now.year - born.year) * 12 + now.month - born.month - (1 if now.day < born.day else 0))
    if family == "arith_word":
        kind = p["template"]
        if kind == "inventory":
            return str(p["start"] + p["delivery"] - p["shipped"] + p["second_delivery"])
        if kind == "bus":
            return str(p["start"] + p["board_first_stop"] - p["alight_first_stop"] + p["board_second_stop"] - p["alight_second_stop"])
        if kind == "shop_change":
            return str(p["paid"] - p["count"] * p["price"])
        if kind == "travel_legs":
            return str(p["monday_km"] + p["tuesday_km"] + p["monday_km"] - p["wednesday_less_km"])
        if kind == "tickets":
            return str(p["adult_tickets"] * p["adult_price"] + p["child_tickets"] * p["child_price"])
    if family == "round_format":
        if p["template"] == "round_int":
            return str((2 * p["value"] + p["nearest"]) // (2 * p["nearest"]) * p["nearest"])
        if p["template"] == "round_sum":
            exact = Fraction(sum(p["addends_in_tenths"]), 10)
        else:
            exact = Fraction(p["factors_in_tenths"][0] * p["factors_in_tenths"][1], 100)
        return str((2 * exact.numerator + exact.denominator) // (2 * exact.denominator))
    if family == "unit_convert":
        if p["template"] == "to_big":
            return str(p["value"] // p["units_per"])
        total = p["value"] * p["units_per"]
        if p["template"] == "two_step":
            total += p["extra_value"] * p["extra_units_per"]
        return str(total)
    if family == "select_list":
        ordered = sorted(p["values"])
        if p["template"] == "kth_smallest":
            return str(ordered[p["k"] - 1])
        if p["template"] == "kth_largest":
            return str(ordered[-p["k"]])
        return str(ordered[-1] + ordered[-2])
    raise AssertionError("no third solver for %s" % family)


def params_rederive_gold(families):
    manifest, items = ready()
    checked = 0
    for it in all_items():
        if it["family"] not in families:
            continue
        try:
            got = third_solver(it["family"], it["params"])
        except Exception as exc:  # noqa: BLE001
            raise AssertionError("%s: the third solver failed on its params: %s: %s" % (it["item_id"], type(exc).__name__, exc))
        expect(got == it["gold"], "%s: params give %r, the gold is %r" % (it["item_id"], got, it["gold"]))
        checked += 1
    expect(checked > 0, "nothing to check")
    return "items=%d families=%d" % (checked, len(families))


def params_rederive_gold_zone_free():
    return params_rederive_gold(set(gd.SEEN_FAMILIES + gd.OOD_FAMILIES + gd.CANARY_FAMILIES) - set(ZONE_FAMILIES))


def params_rederive_gold_zones():
    return params_rederive_gold(set(ZONE_FAMILIES))


# ---------------------------------------------------------------------------
# The proof file's exact 8-gram statement and its tokenizer-independent numbers
# ---------------------------------------------------------------------------

def load_proof():
    ready()
    with open(os.path.join(DATA, "OVERLAP_PROOF.json"), "r", encoding="utf-8") as handle:
        return json.load(handle)


def regex_tokens(text):
    return re.findall(r"\w+", text.lower())


def body_of(it):
    return it["question"][: len(it["question"]) - len(gd.INSTRUCTIONS[it["answer_type"]])]


def key_of(word):
    return re.sub(r"[^a-z0-9/'+-]", "", word.lower())


def ngram_definition_window_audit():
    manifest, items = ready()
    proof = load_proof()
    definition = proof["ngram_definition"]
    for phrase in ("whitespace-delimited words, dates kept whole", 're.findall(r"\\w+")', "nth_weekday",
                   "monday_of_week", "reported_similarity is information, not a gate",
                   "even days in sft_train, odd days in bon_prompts"):
        expect(phrase in definition, "ngram_definition lacks %r" % phrase)
    held = {split: {key_of(word) for it in items[split] for word in body_of(it).lower().split()} for split in gd.SPLITS}
    recount = {}
    for split in gd.SPLITS:
        others = set().union(*(held[other] for other in gd.SPLITS if other != split))
        entry = {"seen_family_questions": 0, "eight_word_windows": 0, "windows_with_exclusive_token": 0,
                 "whole_question_date_windows": 0}
        for it in items[split]:
            if it["family"] not in gd.SEEN_FAMILIES:
                continue
            entry["seen_family_questions"] += 1
            words = [key_of(word) for word in body_of(it).lower().split()]
            people = [name for name in it["names"] if " " not in name]
            anchors = {key_of(a) for a in it["date_atoms"]} | {key_of(z) for z in it["zones"]}
            anchors |= {key_of(n) for n in people} | {key_of(n + "'s") for n in people} | {gd.SPLIT_LETTER[split].lower()}
            for i in range(len(words) - 7):
                window = words[i:i + 8]
                entry["eight_word_windows"] += 1
                if any(word in anchors and word not in others for word in window):
                    entry["windows_with_exclusive_token"] += 1
                    continue
                expect(i == 0 and len(words) == 8 and it["uniqueness_key"][1] in ("nth_weekday", "monday_of_week")
                       and it["answer_type"] == "date" and len(words[-1]) == 4 and words[-1].isdigit()
                       and gd.YEAR_WINDOWS[it["split"]][0] <= int(it["gold"][:4]) <= gd.YEAR_WINDOWS[it["split"]][1]
                       and (it["split"] not in gd.DAY_PARITY or int(it["gold"][8:10]) % 2 == gd.DAY_PARITY[it["split"]]),
                       "%s: the window %r holds no token exclusive to %s" % (it["item_id"], " ".join(window), split))
                entry["whole_question_date_windows"] += 1
        recount[split] = entry
    expect(proof["window_audit"] == recount, "window_audit differs: file %s, recomputed %s" % (proof["window_audit"], recount))
    windows = sum(entry["eight_word_windows"] for entry in recount.values())
    exclusive = sum(entry["windows_with_exclusive_token"] for entry in recount.values())
    return "windows=%d with_exclusive_token=%d whole_question_date_windows=%d" % (windows, exclusive, windows - exclusive)


def overlap_proof_reported_similarity():
    manifest, items = ready()
    proof = load_proof()
    expect(proof["pair_count"] == len(proof["pairs"]) == 15, "pair count")
    fields = ["max_word_jaccard", "max_word_jaccard_items", "max_8gram_jaccard", "max_8gram_jaccard_items",
              "shared_8gram_windows", "shared_words", "shared_whole_questions"]
    features = {}
    for split in gd.SPLITS:
        rows = []
        for it in items[split]:
            words = regex_tokens(body_of(it))
            rows.append((it["item_id"], frozenset(words), frozenset(tuple(words[i:i + 8]) for i in range(len(words) - 7))))
        features[split] = rows
    parts = []
    for entry in proof["pairs"]:
        first, second = entry["a"], entry["b"]
        reported = entry["reported_similarity"]
        expect(list(reported) == fields, "%s/%s: reported_similarity fields %s" % (first, second, list(reported)))
        best_words, best_grams = (-1.0, None, None), (-1.0, None, None)
        for id_a, words_a, grams_a in features[first]:
            for id_b, words_b, grams_b in features[second]:
                common = len(words_a & words_b)
                score = common / (len(words_a) + len(words_b) - common)
                if score > best_words[0]:
                    best_words = (score, id_a, id_b)
                if grams_a and grams_b:
                    common = len(grams_a & grams_b)
                    score = common / (len(grams_a) + len(grams_b) - common)
                    if score > best_grams[0]:
                        best_grams = (score, id_a, id_b)
        expect(reported["max_word_jaccard"] == best_words[0] and reported["max_word_jaccard_items"] == list(best_words[1:]),
               "%s/%s: max word Jaccard %s %s, recomputed %s" % (first, second, reported["max_word_jaccard"], reported["max_word_jaccard_items"], best_words))
        expect(reported["max_8gram_jaccard"] == (best_grams[0] if best_grams[0] >= 0 else None)
               and reported["max_8gram_jaccard_items"] == (list(best_grams[1:]) if best_grams[0] >= 0 else None),
               "%s/%s: max 8-gram Jaccard %s %s, recomputed %s" % (first, second, reported["max_8gram_jaccard"], reported["max_8gram_jaccard_items"], best_grams))
        grams = {split: {gram for _id, _words, row_grams in features[split] for gram in row_grams} for split in (first, second)}
        words = {split: {word for _id, row_words, _grams in features[split] for word in row_words} for split in (first, second)}
        expect(reported["shared_8gram_windows"] == len(grams[first] & grams[second]), "%s/%s: shared 8-gram windows" % (first, second))
        expect(reported["shared_words"] == len(words[first] & words[second]), "%s/%s: shared words" % (first, second))
        expect(reported["shared_whole_questions"] == 0, "%s/%s share a whole question" % (first, second))
        expect(0.0 <= reported["max_word_jaccard"] <= 1.0, "range")
        parts.append("%s/%s words=%.4f 8grams=%s shared8=%d" % (
            first, second, reported["max_word_jaccard"],
            ("%.4f" % reported["max_8gram_jaccard"]) if reported["max_8gram_jaccard"] is not None else "n/a",
            reported["shared_8gram_windows"]))
    return "; ".join(parts)


# ---------------------------------------------------------------------------
# to_halo_rows.py
# ---------------------------------------------------------------------------

def write_jsonl(path, rows):
    with open(path, "wb") as handle:
        handle.write("".join(json.dumps(row) + "\n" for row in rows).encode("utf-8"))


def run_to_halo(source, target):
    return subprocess.run([sys.executable, "-B", os.path.join(HERE, "to_halo_rows.py"), "--items", source, "--out", target],
                          capture_output=True, text=True)


def to_halo_rows_conversion():
    manifest, items = ready()
    chosen = []
    for kind in ce.ANSWER_TYPES:
        chosen += [it for it in all_items() if it["answer_type"] == kind][:1]
    source = os.path.join(WORK, "to_halo_items.jsonl")
    target = os.path.join(WORK, "to_halo_rows.jsonl")
    write_jsonl(source, chosen)
    proc = run_to_halo(source, target)
    expect(proc.returncode == 0, "exit %s: %s" % (proc.returncode, proc.stderr))
    with open(target, "rb") as handle:
        data = handle.read()
    expect(data.endswith(b"\n") and b"\r" not in data, "line endings")
    rows = [json.loads(line) for line in data.decode("utf-8").split("\n")[:-1]]
    expect(len(rows) == len(chosen), "row count %d for %d items" % (len(rows), len(chosen)))
    for it, row in zip(chosen, rows):
        expect(row == {"messages": [{"role": "user", "content": it["question"]},
                                    {"role": "assistant", "content": "ANSWER: %s" % it["gold"], "reasoning_content": it["reasoning"]}],
                         "reasoning_effort": "medium"}, "%s: row shape" % it["item_id"])
        expect(list(row) == ["messages", "reasoning_effort"], "key order")
        expect([list(message) for message in row["messages"]] == [["role", "content"], ["role", "content", "reasoning_content"]],
               "message key order")
        expect(ce.verify(row["messages"][1]["content"], it) == 1, "the answer line does not verify")
    expect([row["messages"][0]["content"] for row in rows] == [it["question"] for it in chosen], "input order")
    summary = json.loads(proc.stdout.strip().splitlines()[-1])
    expect(summary["item_rows"] == summary["sft_rows"] == len(chosen), "summary counts")
    expect(summary["sha256"] == hashlib.sha256(data).hexdigest() and summary["bytes"] == len(data), "summary hash")
    expect(summary["reasoning_effort"] == "medium", "summary field")
    total = 0
    for split in gd.SPLITS:
        out = os.path.join(WORK, "to_halo_%s.jsonl" % split)
        summary = thr.convert(os.path.join(DATA, "%s.jsonl" % split), out)
        with open(out, "rb") as handle:
            lines = handle.read().count(b"\n")
        expect(summary["sft_rows"] == len(items[split]) == lines, "%s: %s rows for %s items" % (split, lines, len(items[split])))
        total += lines
    return "converted=%d splits=6 answer_types=%d" % (total, len(chosen))


def to_halo_rows_refuses_non_canonical_gold():
    manifest, items = ready()
    good = next(it for it in all_items() if it["family"] == "duration_arith")
    cases = [("date", {"gold": "2024-02-30"}), ("date", {"gold": "2024-2-03"}), ("int", {"gold": "045"}), ("int", {"gold": "+7"})]
    for index, (kind, patch) in enumerate(cases):
        base = next(it for it in all_items() if it["answer_type"] == kind)
        source = os.path.join(WORK, "refuse_gold_%d.jsonl" % index)
        target = os.path.join(WORK, "refuse_gold_out.jsonl")
        write_jsonl(source, [good, dict(base, **patch)])
        proc = run_to_halo(source, target)
        expect(proc.returncode == 2, "exit %s for %s" % (proc.returncode, patch))
        expect("REFUSED" in proc.stderr and "canonical" in proc.stderr, "stderr %r" % proc.stderr)
        expect(not os.path.exists(target) and not os.path.exists(target + ".tmp"), "written despite the refusal")
    keep = os.path.join(WORK, "keep.jsonl")
    with open(keep, "wb") as handle:
        handle.write(b"keep\n")
    source = os.path.join(WORK, "refuse_gold_keep.jsonl")
    write_jsonl(source, [dict(good, gold="not a date")])
    proc = run_to_halo(source, keep)
    with open(keep, "rb") as handle:
        kept = handle.read()
    expect(proc.returncode == 2 and kept == b"keep\n", "an existing output was changed (%s)" % kept)
    return "cases=%d" % (len(cases) + 1)


def to_halo_rows_refuses_row_count_mismatch():
    manifest, items = ready()
    chosen = list(all_items())[:3]
    source = os.path.join(WORK, "mismatch_items.jsonl")
    target = os.path.join(WORK, "mismatch_out.jsonl")
    write_jsonl(source, chosen)
    original = thr.row_of
    calls = []

    def dropping(item):
        calls.append(1)
        return None if len(calls) == 2 else original(item)

    thr.row_of = dropping
    buffer = io.StringIO()
    try:
        with contextlib.redirect_stderr(buffer):
            code = thr.main(["--items", source, "--out", target])
        expect(code == 2, "exit code %s" % code)
        expect("REFUSED" in buffer.getvalue() and "2 rows for 3 items" in buffer.getvalue(), "stderr %r" % buffer.getvalue())
        expect(not os.path.exists(target) and not os.path.exists(target + ".tmp"), "written despite the row count mismatch")
    finally:
        thr.row_of = original
    silent = dict(chosen[0])
    del silent["reasoning"]
    write_jsonl(source, [chosen[1], silent, chosen[2]])
    proc = run_to_halo(source, target)
    expect(proc.returncode == 2 and "rows for" in proc.stderr, "exit %s, stderr %r" % (proc.returncode, proc.stderr))
    expect(not os.path.exists(target), "written despite the row count mismatch")
    write_jsonl(source, chosen)
    proc = run_to_halo(source, target)
    expect(proc.returncode == 0 and os.path.exists(target), "the unpatched tool refused three good items")
    return None


def main():
    order = [
        ("verifier_each_type_canonical", verifier_each_type_canonical, False),
        ("verifier_instant_accepts_z_and_utc_offset", verifier_instant_accepts_z_and_utc_offset, False),
        ("verifier_int_plus_zeros_only", verifier_int_plus_zeros_only, False),
        ("verifier_channel_rule", verifier_channel_rule, False),
        ("verifier_no_marker_whole_completion", verifier_no_marker_whole_completion, False),
        ("verifier_answer_in_thought_channel_only", verifier_answer_in_thought_channel_only, False),
        ("verifier_last_line_rule", verifier_last_line_rule, False),
        ("verifier_rejects_bad_dates", verifier_rejects_bad_dates, False),
        ("verifier_rejects_bad_times", verifier_rejects_bad_times, False),
        ("verifier_rejects_lowercase_keyword_and_trailing_text", verifier_rejects_lowercase_keyword_and_trailing_text, False),
        ("verifier_whitespace_tolerance", verifier_whitespace_tolerance, False),
        ("verifier_enum_casefold_and_closed_list", verifier_enum_casefold_and_closed_list, False),
        ("verifier_canonical_function", verifier_canonical_function, False),
        ("verifier_visible_answer_function", verifier_visible_answer_function, False),
        ("verifier_answer_types_constant", verifier_answer_types_constant, False),
        ("small_generation", small_generation, False),
        ("golds_score_one_on_own_derivation", golds_score_one_on_own_derivation, False),
        ("wrong_golds_score_zero", wrong_golds_score_zero, False),
        ("solver_agreement_recorded", solver_agreement_recorded, False),
        ("seen_zone_free_families_all_levels", seen_zone_free_families_all_levels, False),
        ("seen_zone_families_all_levels", seen_zone_families_all_levels, True),
        ("ood_families_only_in_eval_ood", ood_families_only_in_eval_ood, False),
        ("canary_families_only_in_eval_canary", canary_families_only_in_eval_canary, False),
        ("questions_end_with_instruction", questions_end_with_instruction, False),
        ("reasoning_has_two_steps", reasoning_has_two_steps, False),
        ("item_ids_consistent", item_ids_consistent, False),
        ("item_keys_exact_order", item_keys_exact_order, False),
        ("item_params_present_and_plain", item_params_present_and_plain, False),
        ("params_rederive_gold_zone_free", params_rederive_gold_zone_free, False),
        ("params_rederive_gold_zones", params_rederive_gold_zones, True),
        ("zone_pools_disjoint", zone_pools_disjoint, True),
        ("year_windows_respected", year_windows_respected, False),
        ("day_parity_respected", day_parity_respected, False),
        ("overlap_proof_all_zero", overlap_proof_all_zero, False),
        ("overlap_proof_recomputed", overlap_proof_recomputed, False),
        ("ngram_definition_window_audit", ngram_definition_window_audit, False),
        ("overlap_proof_reported_similarity", overlap_proof_reported_similarity, False),
        ("manifest_hashes_and_counts", manifest_hashes_and_counts, False),
        ("files_are_lf_sorted_jsonl", files_are_lf_sorted_jsonl, False),
        ("complete_flag_matches_host", complete_flag_matches_host, False),
        ("to_halo_rows_conversion", to_halo_rows_conversion, False),
        ("to_halo_rows_refuses_non_canonical_gold", to_halo_rows_refuses_non_canonical_gold, False),
        ("to_halo_rows_refuses_row_count_mismatch", to_halo_rows_refuses_row_count_mismatch, False),
        ("byte_identical_regeneration", byte_identical_regeneration, False),
        ("fail_loud_on_bad_solver", fail_loud_on_bad_solver, False),
        ("fail_loud_on_overlap", fail_loud_on_overlap, False),
        ("zone_recheck_tz_convert", zone_recheck_tz_convert, True),
        ("zone_recheck_elapsed", zone_recheck_elapsed, True),
        ("zone_recheck_meeting_slot", zone_recheck_meeting_slot, True),
        ("zone_levels_vary", zone_levels_vary, True),
    ]
    for name, fn, zone in order:
        check(name, fn, zone)
    if WORK and os.path.isdir(WORK):
        shutil.rmtree(WORK, ignore_errors=True)
    print("RESULT passed=%d skipped=%d" % (len(PASSED), len(SKIPPED)))
    print("SUMMARY failures=%d" % len(FAILED))
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())

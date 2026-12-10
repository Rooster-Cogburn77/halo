#!/usr/bin/env python3
"""Seeded, byte-identical data generator for the ``calendar_exact_v1`` task.

Standard library only. Writes, into ``--out-dir``:

  sft_train.jsonl  bon_prompts.jsonl  calibration.jsonl
  eval_seen.jsonl  eval_ood.jsonl     eval_canary.jsonl
  MANIFEST.json    OVERLAP_PROOF.json

Every gold is computed twice by independent solvers (``datetime`` and
``zoneinfo`` on one side, ordinal and minute arithmetic on the other). A
disagreement, a gold that fails ``calendar_exact.verify`` on its own derivation,
or a non-zero overlap between two splits raises ``GeneratorError``; nothing
half-proven is written. Every item carries ``params``, the plain inputs its
solvers consumed (the schema per family is in README.md under ``params``), so a
third solver can re-derive the gold without parsing the question.

``OVERLAP_PROOF.json`` gates seven intersections per split pair at zero and
adds ``reported_similarity`` for information only, on ``re.findall(r"\\w+")``
tokens; ``ngram_definition`` in that file states exactly what the 8-gram gate
covers and ``window_audit`` checks that statement on the written data.

Usage:
  python3 generate_data.py --out-dir DIR [--scale {full,small}] [--seed INT]

``--scale small`` divides every split's per-family count by 5 (minimum 2) and is
for tests only. On a host without an IANA time-zone database the three
zone-dependent families (tz_convert, elapsed, meeting_slot) are skipped, the
manifest is marked ``complete: false`` and lists them under ``skipped_families``.
Run the full generation inside the pinned image.
"""

from __future__ import annotations

import argparse
import calendar
import hashlib
import json
import os
import platform
import random
import re
import sys
from datetime import date, datetime, time, timedelta, timezone
from time import perf_counter
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from calendar_exact import verify  # noqa: E402

try:
    import zoneinfo
except ImportError:  # pragma: no cover
    zoneinfo = None


class GeneratorError(RuntimeError):
    """A proof failed: solver disagreement, a gold that does not verify, or overlap."""


TASK = "calendar_exact_v1"
SPLITS = ("sft_train", "bon_prompts", "calibration", "eval_seen", "eval_ood", "eval_canary")
LEVELS = ("simple", "moderate", "challenging")
YEAR_WINDOWS = {
    "sft_train": (2001, 2009),
    "bon_prompts": (2001, 2009),
    "calibration": (1991, 1999),
    "eval_seen": (2011, 2019),
    "eval_ood": (2020, 2025),
    "eval_canary": (1985, 1989),
}
ZONE_SPLITS = ("sft_train", "bon_prompts", "calibration", "eval_seen", "eval_ood")
# sft_train and bon_prompts share the year window, so they never share a date:
# every date atom of one split has an even day of month, of the other an odd one.
DAY_PARITY = {"sft_train": 0, "bon_prompts": 1}
SEEN_FAMILIES = ("duration_arith", "business_days", "tz_convert", "weekday_nth",
                 "iso_week", "elapsed", "recurrence", "meeting_slot")
OOD_FAMILIES = ("day_count_conv", "roll_conv", "epoch_conv", "age_exact")
CANARY_FAMILIES = ("arith_word", "round_format", "unit_convert", "select_list")
SPLIT_FAMILIES = {
    "sft_train": SEEN_FAMILIES,
    "bon_prompts": SEEN_FAMILIES,
    "calibration": SEEN_FAMILIES,
    "eval_seen": SEEN_FAMILIES,
    "eval_ood": OOD_FAMILIES,
    "eval_canary": CANARY_FAMILIES,
}
ZONE_FAMILIES = frozenset(("tz_convert", "elapsed", "meeting_slot"))
BASE_PER_FAMILY = {
    "sft_train": 150,  # 50 per level and family
    "bon_prompts": 50,
    "calibration": 20,
    "eval_seen": 25,  # 200 items: 8 families x 25 (order of Dec 9, 13:54 CT, deliverable 3)
    "eval_ood": 50,   # 200 items: 4 families x 50
    "eval_canary": 15,
}
INSTRUCTIONS = {
    "date": " End your reply with exactly one line of the form `ANSWER: YYYY-MM-DD`.",
    "datetime": " End your reply with exactly one line of the form `ANSWER: YYYY-MM-DDTHH:MM`.",
    "instant": " End your reply with exactly one line of the form `ANSWER: YYYY-MM-DDTHH:MM:SSZ`.",
    "int": " End your reply with exactly one line of the form `ANSWER: <integer>`.",
    "enum": " End your reply with exactly one line of the form `ANSWER: <one word from the list>`.",
}
ITEM_KEYS = ("item_id", "split", "family", "level", "answer_type", "gold", "enum", "params",
             "question", "reasoning", "uniqueness_key", "zones", "holidays", "names",
             "date_atoms")
SPLIT_LETTER = {"sft_train": "T", "bon_prompts": "B", "calibration": "C",
                "eval_seen": "E", "eval_ood": "O", "eval_canary": "K"}
# Fictional given names, disjoint per split.
PERSON_NAMES = {
    "sft_train": ("Ada", "Bruno", "Clara", "Dmitri", "Elena", "Farid", "Greta", "Hugo",
                  "Ines", "Jonas", "Kira", "Leon", "Marta", "Nikolai", "Olga", "Pavel",
                  "Rosa", "Stefan", "Tanya", "Viktor"),
    "bon_prompts": ("Amelia", "Benson", "Coralie", "Darius", "Esther", "Felix", "Giselle",
                    "Hector", "Isabel", "Jerome", "Katya", "Lorenzo", "Mirabel", "Nathan",
                    "Ophelia", "Piotr", "Renata", "Simon", "Thea", "Vincent"),
    "calibration": ("Anouk", "Bjorn", "Celeste", "Dario", "Freya", "Gunnar", "Helga",
                    "Ivo", "Jasmin", "Karel", "Liesel", "Magnus", "Nils", "Odette", "Piet",
                    "Quirin", "Rasmus", "Sigrid", "Tobias", "Ulla"),
    "eval_seen": ("Anika", "Bastian", "Celine", "Deepak", "Elin", "Fumiko", "Gita",
                  "Hiroshi", "Indira", "Jin", "Keiko", "Lakshmi", "Mei", "Nikhil",
                  "Oksana", "Priya", "Ravi", "Sanjay", "Tessa", "Wren"),
    "eval_ood": ("Alba", "Cormac", "Delphine", "Emre", "Fatima", "Gilles", "Hana",
                 "Idris", "Jasmijn", "Kofi", "Leila", "Matteo", "Nadia", "Omar",
                 "Paloma", "Rami", "Sofia", "Tariq", "Yasmin", "Zoe"),
    "eval_canary": ("Astrid", "Bram", "Casey", "Dalia", "Eden", "Finley", "Gwen",
                    "Hollis", "Ira", "Jules", "Kaya", "Loren", "Marisol", "Noel",
                    "Opal", "Porter", "Quinn", "Reese", "Sage", "Talia"),
}
HOLIDAY_WORDS = ("Founding Day", "Unity Day", "Harvest Festival", "Lantern Day",
                 "River Day", "Pioneer Day", "Reunion Day", "Museum Day",
                 "Orchard Day", "Summit Day", "Harbor Day", "Meadow Day")
WEEKDAY_NAMES = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
WEEKDAY_SHORT = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
MONTH_NAMES = ("January", "February", "March", "April", "May", "June", "July",
               "August", "September", "October", "November", "December")
MONTHS_31 = (1, 3, 5, 7, 8, 10, 12)
MONTHS_30 = (4, 6, 9, 11)
MONTHS_NOT_FEB = (1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)
UTC = timezone.utc
EPOCH_ORDINAL = date(1970, 1, 1).toordinal()
MAX_ATTEMPTS = 400
UNIT_MINUTES = {"minutes": 1, "hours": 60, "days": 1440}
F8_WINDOWS = ((8, 16), (9, 17), (10, 18), (7, 15), (11, 19), (13, 21), (14, 22),
              (6, 14), (9, 16), (10, 17), (12, 20))
F7_CONFIG = {"simple": (2, 4, 1, 2, 0, 0), "moderate": (5, 8, 2, 3, 1, 2),
             "challenging": (9, 15, 3, 4, 2, 4)}
F2_CONFIG = {"simple": ((3, 6), (6, 8), (0, 0)), "moderate": ((7, 15), (8, 10), (1, 2)),
             "challenging": ((16, 40), (10, 14), (3, 6))}
# (big unit, small unit, small units per big unit)
C3_PAIRS = (("metres", "centimetres", 100), ("kilograms", "grams", 1000),
            ("KiB", "bytes", 1024), ("MiB", "KiB", 1024), ("hours", "seconds", 3600))


# ---------------------------------------------------------------------------
# Small formatting helpers
# ---------------------------------------------------------------------------

def fmt_date(d):
    return "%04d-%02d-%02d" % (d.year, d.month, d.day)


def fmt_dt(dt):
    return fmt_date(dt.date()) + "T%02d:%02d" % (dt.hour, dt.minute)


def fmt_instant(dt):
    return fmt_date(dt.date()) + "T%02d:%02d:%02dZ" % (dt.hour, dt.minute, dt.second)


def fmt_local(dt):
    return fmt_date(dt.date()) + " %02d:%02d" % (dt.hour, dt.minute)


def hm(dt):
    return "%02d:%02d" % (dt.hour, dt.minute)


def fmt_offset(minutes):
    sign = "+" if minutes >= 0 else "-"
    minutes = abs(minutes)
    return "%s%02d:%02d" % (sign, minutes // 60, minutes % 60)


def month_name(month):
    return MONTH_NAMES[month - 1]


def month_len(year, month):
    return calendar.monthrange(year, month)[1]


def is_leap(year):
    return calendar.isleap(year)


def in_window(d, window):
    return window[0] <= d.year <= window[1]


def window_bounds(window):
    return date(window[0], 1, 1), date(window[1], 12, 31)


def ordinal_word(n):
    if 10 <= n % 100 <= 20:
        suffix = "th"
    elif n % 10 == 1:
        suffix = "st"
    elif n % 10 == 2:
        suffix = "nd"
    elif n % 10 == 3:
        suffix = "rd"
    else:
        suffix = "th"
    return "%d%s" % (n, suffix)


def plural(n, word):
    return "1 %s" % word if n == 1 else "%d %ss" % (n, word)


def join_and(parts):
    parts = [p for p in parts if p]
    if not parts:
        return ""
    if len(parts) == 1:
        return parts[0]
    return ", ".join(parts[:-1]) + " and " + parts[-1]


def duration_text(weeks, days, hours, minutes):
    """Comma list without 'and' so a three-unit duration stays inside the anchor budget."""
    parts = []
    if weeks:
        parts.append(plural(weeks, "week"))
    if days:
        parts.append(plural(days, "day"))
    if hours:
        parts.append(plural(hours, "hour"))
    if minutes:
        parts.append(plural(minutes, "minute"))
    return ", ".join(parts)


def seed_int(key):
    return int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest(), "big")


def normalize_text(text):
    return " ".join(text.split()).lower()


def body_ngrams(body, n=8):
    words = normalize_text(body).split(" ")
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def adjust_parity(d, parity):
    if parity is None or d.day % 2 == parity:
        return d
    if d.day < month_len(d.year, d.month):
        return d.replace(day=d.day + 1)
    return d.replace(day=d.day - 1)


def parity_ok(dates, parity):
    return parity is None or all(d.day % 2 == parity for d in dates)


def sample_date(rng, window, parity=None, pred=None, tries=400):
    for _ in range(tries):
        year = rng.randint(window[0], window[1])
        ordinal = rng.randint(date(year, 1, 1).toordinal(), date(year, 12, 31).toordinal())
        d = adjust_parity(date.fromordinal(ordinal), parity)
        if pred is None or pred(d):
            return d
    return None


def pick_distinct(rng, sequence, count):
    items = list(sequence)
    rng.shuffle(items)
    return items[:count]


def holiday_combos(rng):
    """(word, number) pairs in an order that uses every word once before repeating any."""
    words = list(HOLIDAY_WORDS)
    numbers = list(range(1, 40))
    rng.shuffle(words)
    rng.shuffle(numbers)
    combos = [(word, number) for number in numbers for word in words]
    rng.shuffle(combos[:len(words)])
    return combos


def holiday_text(named):
    """Dated holiday list with the date first, so every entry starts with a split-unique token."""
    return join_and(["%s (%s)" % (fmt_date(d), name.replace(" (", ", ")[:-1]) for d, name in sorted(named.items())])


def draw_holidays(rng, ctx, split, first, last, count):
    """``count`` distinct dated holidays with distinct names inside [first, last]."""
    span = (last - first).days
    if span < 0:
        return None
    combos = holiday_combos(rng)
    named = {}
    for _ in range(4000):
        if len(named) >= count:
            break
        d = adjust_parity(first + timedelta(days=rng.randint(0, span)), DAY_PARITY.get(split))
        if not (first <= d <= last) or d in named:
            continue
        word, number = combos[len(named)]
        named[d] = "%s (%s %d)" % (word, ctx.region(split), number)
    return named if len(named) == count else None


def wrong_text(answer_type, gold, enum=None):
    """A well-formed value of the same type that differs from the gold."""
    if answer_type == "date":
        base = date(int(gold[0:4]), int(gold[5:7]), int(gold[8:10]))
        return fmt_date(base + timedelta(days=1))
    if answer_type == "datetime":
        base = datetime(int(gold[0:4]), int(gold[5:7]), int(gold[8:10]), int(gold[11:13]), int(gold[14:16]))
        return fmt_dt(base + timedelta(minutes=1))
    if answer_type == "instant":
        base = datetime(int(gold[0:4]), int(gold[5:7]), int(gold[8:10]), int(gold[11:13]), int(gold[14:16]), int(gold[17:19]))
        return fmt_instant(base + timedelta(seconds=1))
    if answer_type == "int":
        return str(int(gold) + 1)
    if answer_type == "enum":
        for option in enum:
            if option != gold:
                return option
    raise GeneratorError("cannot build a wrong value for %r" % answer_type)


# ---------------------------------------------------------------------------
# Zone helpers (used only when the host has an IANA database)
# ---------------------------------------------------------------------------

_TRANSITIONS = {}


def have_tz_database():
    if zoneinfo is None:
        return False
    try:
        zoneinfo.ZoneInfo("Europe/Berlin")
        return True
    except Exception:
        return False


def load_zones():
    """Zones of the form Area/City that resolve (Etc and SystemV zones are not cities)."""
    if zoneinfo is None:
        return []
    try:
        names = zoneinfo.available_timezones()
    except Exception:
        return []
    zones = []
    for name in sorted(names):
        if name.count("/") != 1:
            continue
        area, city = name.split("/")
        if area in ("Etc", "SystemV"):
            continue
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_+-]*", area):
            continue
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_+-]*", city):
            continue
        try:
            zoneinfo.ZoneInfo(name)
        except Exception:
            continue
        zones.append(name)
    return zones


def partition_zones(seed):
    """Five disjoint pools of roughly a fifth each, by a seeded shuffle."""
    zones = load_zones()
    rng = random.Random(seed_int("%d|zone-pools" % seed))
    rng.shuffle(zones)
    base, remainder = divmod(len(zones), len(ZONE_SPLITS))
    pools = {}
    cursor = 0
    for index, split in enumerate(ZONE_SPLITS):
        size = base + (1 if index < remainder else 0)
        pools[split] = zones[cursor:cursor + size]
        cursor += size
    return pools


def get_zone(name):
    return zoneinfo.ZoneInfo(name)


def transitions_in_year(tz, year):
    """UTC instants (minute resolution) where the zone's UTC offset changes in that year."""
    key = (str(tz), year)
    cached = _TRANSITIONS.get(key)
    if cached is not None:
        return cached
    moment = datetime(year, 1, 1, tzinfo=UTC)
    stop = datetime(year + 1, 1, 1, tzinfo=UTC)
    out = []
    offset = moment.astimezone(tz).utcoffset()
    while moment < stop:
        nxt = min(moment + timedelta(days=1), stop)
        new_offset = nxt.astimezone(tz).utcoffset()
        if new_offset != offset:
            # First whole minute in (moment, nxt] whose offset differs: binary search on epoch minutes.
            low_minute = int(moment.timestamp() // 60)
            high_minute = int(nxt.timestamp() // 60)
            while high_minute - low_minute > 1:
                middle = (low_minute + high_minute) // 2
                if datetime.fromtimestamp(middle * 60, tz=UTC).astimezone(tz).utcoffset() == offset:
                    low_minute = middle
                else:
                    high_minute = middle
            out.append(datetime.fromtimestamp(high_minute * 60, tz=UTC))
            offset = new_offset
        moment = nxt
    _TRANSITIONS[key] = out
    return out


def valid_local(naive, tz):
    """True when the naive wall clock exists exactly once in the zone (not in a gap or fold)."""
    first = naive.replace(tzinfo=tz, fold=0)
    second = naive.replace(tzinfo=tz, fold=1)
    if first.utcoffset() != second.utcoffset():
        return False
    return first.astimezone(UTC).astimezone(tz).replace(tzinfo=None) == naive


def offset_minutes(naive, tz):
    return int(naive.replace(tzinfo=tz).utcoffset().total_seconds() // 60)


def utc_offset_minutes(utc_instant, tz):
    return int(utc_instant.astimezone(tz).utcoffset().total_seconds() // 60)


def window_ok(start, end, tz):
    """A working window is usable when its ends exist once and no transition lies inside."""
    if not valid_local(start, tz) or not valid_local(end, tz):
        return False
    start_utc = start.replace(tzinfo=tz).astimezone(UTC)
    end_utc = end.replace(tzinfo=tz).astimezone(UTC)
    if utc_offset_minutes(start_utc, tz) != utc_offset_minutes(end_utc, tz):
        return False
    for year in (start_utc.year - 1, start_utc.year, start_utc.year + 1):
        for transition in transitions_in_year(tz, year):
            if start_utc < transition < end_utc:
                return False
    return True


def tzdata_version():
    """The IANA database version from the first line of tzdata.zi, else 'unknown'."""
    path = "/usr/share/zoneinfo/tzdata.zi"
    try:
        with open(path, "r", encoding="utf-8") as handle:
            first = handle.readline().strip()
    except OSError:
        return "unknown", ""
    match = re.match(r"#\s*version\s+(\S+)", first)
    return (match.group(1) if match else first), first


# ---------------------------------------------------------------------------
# Context
# ---------------------------------------------------------------------------

class Context:
    """Everything a split owns: its zone pool, its names, and the overlap registry."""

    def __init__(self, seed, scale, have_tz):
        self.seed = seed
        self.scale = scale
        self.have_tz = have_tz
        self.zone_pools = partition_zones(seed) if have_tz else {s: [] for s in ZONE_SPLITS}
        self.used_keys = {s: set() for s in SPLITS}
        self.used_questions = {s: set() for s in SPLITS}
        self.used_ngrams = {s: set() for s in SPLITS}
        self._dst_zones = {}
        self._window_transitions = {}
        self.index = 0  # set by make_item; lets builders split variants by index parity

    def region(self, split):
        return "Region %s" % SPLIT_LETTER[split]

    def zones_with_transitions(self, split):
        if split not in self._dst_zones:
            window = YEAR_WINDOWS[split]
            out = []
            for name in self.zone_pools[split]:
                if any(transitions_in_year(get_zone(name), year)
                       for year in range(window[0], window[1] + 1)):
                    out.append(name)
            self._dst_zones[split] = out
        return self._dst_zones[split]

    def window_transitions(self, split, name):
        key = (split, name)
        if key not in self._window_transitions:
            window = YEAR_WINDOWS[split]
            self._window_transitions[key] = sorted(
                transition
                for year in range(window[0], window[1] + 1)
                for transition in transitions_in_year(get_zone(name), year))
        return self._window_transitions[key]

    def nearest_transition_hours(self, split, names, utc_instant):
        """Hours from the instant to the nearest offset change of any zone (None if none)."""
        best = None
        for name in names:
            tz = get_zone(name)
            for year in (utc_instant.year - 1, utc_instant.year, utc_instant.year + 1):
                for transition in transitions_in_year(tz, year):
                    distance = abs((transition - utc_instant).total_seconds()) / 3600.0
                    if best is None or distance < best:
                        best = distance
        return best

    def transition_between(self, split, names, first_utc, second_utc):
        for name in names:
            tz = get_zone(name)
            for year in (first_utc.year - 1, first_utc.year, second_utc.year, second_utc.year + 1):
                for transition in transitions_in_year(tz, year):
                    if first_utc < transition < second_utc:
                        return name, transition
        return None, None


def per_family_count(split, scale):
    count = BASE_PER_FAMILY[split]
    if scale == "small":
        count = max(2, count // 5)
    return count


def level_counts(split, scale):
    count = per_family_count(split, scale)
    if split == "sft_train":
        per_level = max(1, count // 3)
        return {level: per_level for level in LEVELS}
    base, remainder = divmod(count, 3)
    return {level: base + (1 if index < remainder else 0) for index, level in enumerate(LEVELS)}


# ---------------------------------------------------------------------------
# F1 duration_arith: a start plus or minus a compound duration (datetime)
# ---------------------------------------------------------------------------

def f1_solver_a(start, sign, weeks, days, hours, minutes):
    return start + sign * timedelta(weeks=weeks, days=days, hours=hours, minutes=minutes)


def f1_solver_b(start, sign, weeks, days, hours, minutes):
    total = ((weeks * 7 + days) * 1440 + hours * 60 + minutes) * sign
    minutes_total = start.toordinal() * 1440 + start.hour * 60 + start.minute + total
    ordinal, remainder = divmod(minutes_total, 1440)
    return datetime.combine(date.fromordinal(ordinal), time(remainder // 60, remainder % 60))


def explain_date_shift(start, days, sign):
    verb = "plus" if sign > 0 else "minus"
    segments = []
    current = start
    remaining = days
    while True:
        if sign > 0:
            to_end = month_len(current.year, current.month) - current.day
            if remaining <= to_end:
                current = current + timedelta(days=remaining)
                segments.append("%d more %s on %s" % (remaining, "day lands" if remaining == 1 else "days land", fmt_date(current)))
                break
            if to_end:
                segments.append("%d %s on %s (%s %d has %d days)" % (
                    to_end, "day lands" if to_end == 1 else "days land",
                    fmt_date(current + timedelta(days=to_end)), month_name(current.month),
                    current.year, month_len(current.year, current.month)))
            remaining -= to_end + 1
            current = current + timedelta(days=to_end + 1)
            segments.append("the next day is %s" % fmt_date(current))
        else:
            to_start = current.day - 1
            if remaining <= to_start:
                current = current - timedelta(days=remaining)
                segments.append("%d more %s back on %s" % (remaining, "day lands" if remaining == 1 else "days land", fmt_date(current)))
                break
            if to_start:
                segments.append("%d %s back on %s" % (
                    to_start, "day lands" if to_start == 1 else "days land",
                    fmt_date(current - timedelta(days=to_start))))
            remaining -= to_start + 1
            current = current - timedelta(days=to_start + 1)
            segments.append("the day before is %s (%s %d has %d days)" % (
                fmt_date(current), month_name(current.month), current.year, month_len(current.year, current.month)))
        if remaining == 0:
            break
    return "%s %s %d days: %s" % (fmt_date(start), verb, days, ", then ".join(segments))


def build_duration_arith(rng, ctx, split, level):
    window = YEAR_WINDOWS[split]
    parity = DAY_PARITY.get(split)
    leap_years = [year for year in range(window[0], window[1] + 1) if is_leap(year)]
    for _ in range(MAX_ATTEMPTS):
        name = rng.choice(PERSON_NAMES[split])
        case = "plain"
        if level == "simple":
            sign = 1
            if rng.random() < 0.5:
                weeks, days, hours, minutes = 0, rng.randint(2, 20), rng.randint(1, 10), 0
            else:
                weeks, days, hours, minutes = rng.randint(1, 3), rng.randint(0, 6), rng.randint(1, 12), 0
            d = sample_date(rng, window, parity, pred=lambda x: 8 <= x.day <= 22)
            start_minute = 0
        elif level == "moderate":
            sign = rng.choice((1, -1))
            weeks, days, hours, minutes = rng.randint(1, 4), rng.randint(0, 6), rng.randint(1, 20), 0
            d = sample_date(rng, window, parity)
            start_minute = rng.choice((0, 15, 30, 45))
        else:
            sign = rng.choice((1, -1))
            if rng.random() < 0.5:
                weeks, days, hours, minutes = rng.randint(1, 6), rng.randint(0, 6), rng.randint(1, 23), 0
            else:
                weeks, days, hours, minutes = 0, rng.randint(2, 25), rng.randint(1, 23), rng.randint(1, 11) * 5
            start_minute = rng.randint(0, 11) * 5
            case = rng.choice(("month_end", "leap", "year_boundary"))
            if case == "leap" and not leap_years:
                case = "month_end"
            if case == "year_boundary" and window[0] == window[1]:
                case = "month_end"
            if case == "month_end":
                year = rng.randint(window[0], window[1])
                month = rng.randint(1, 12)
                d = adjust_parity(date(year, month, rng.randint(month_len(year, month) - 2, month_len(year, month))), parity)
            elif case == "leap":
                year = rng.choice(leap_years)
                if sign > 0:
                    d = adjust_parity(date(year, 2, rng.randint(26, 29)), parity)
                else:
                    d = adjust_parity(date(year, 3, rng.randint(1, 3)), parity)
            elif sign > 0:
                d = adjust_parity(date(rng.randint(window[0], window[1] - 1), 12, rng.randint(28, 31)), parity)
            else:
                d = adjust_parity(date(rng.randint(window[0] + 1, window[1]), 1, rng.randint(1, 4)), parity)
        if d is None:
            continue
        start = datetime(d.year, d.month, d.day, rng.randint(7, 19), start_minute)
        end = f1_solver_a(start, sign, weeks, days, hours, minutes)
        if not in_window(end.date(), window):
            continue
        if level == "simple" and (end.month != start.month or end.year != start.year):
            continue
        if level == "moderate" and end.month == start.month and end.year == start.year:
            continue
        if case == "month_end" and end.month == start.month and end.year == start.year:
            continue
        if case == "leap":
            leap_day = date(d.year, 2, 29)
            if (end.date() < leap_day) if sign > 0 else (end.date() > leap_day):
                continue  # the span must reach across the leap day
        end_b = f1_solver_b(start, sign, weeks, days, hours, minutes)
        if end != end_b:
            raise GeneratorError("duration_arith solvers disagree for %s" % fmt_local(start))
        total_days = weeks * 7 + days
        extra = hours * 60 + minutes
        if minutes:
            steps = ["The duration is %s, that is %d days and %d hours %d minutes." % (
                duration_text(weeks, days, hours, minutes), total_days, hours, minutes)]
        elif hours:
            steps = ["The duration is %s, that is %d days and %d hours." % (
                duration_text(weeks, days, hours, minutes), total_days, hours)]
        else:
            steps = ["The duration is %s, that is %d days." % (
                duration_text(weeks, days, hours, minutes), total_days)]
        after_days = start.date() + timedelta(days=sign * total_days)
        if total_days:
            steps.append("Date part: %s." % explain_date_shift(start.date(), total_days, sign))
        if extra:
            minute_of_day = start.hour * 60 + start.minute + sign * extra
            day_shift, clock = divmod(minute_of_day, 1440)
            implied = datetime.combine(after_days + timedelta(days=day_shift), time(clock // 60, clock % 60))
            if day_shift == 0:
                note = "still the same day"
            else:
                note = "which moves the date %s by %d day%s" % (
                    "forward" if day_shift > 0 else "back", abs(day_shift), "s" if abs(day_shift) != 1 else "")
            steps.append("Time part: %s %s %d hours %d minutes is %02d:%02d, %s." % (
                hm(start), "plus" if sign > 0 else "minus", hours, minutes, clock // 60, clock % 60, note))
        else:
            implied = datetime.combine(after_days, start.time())
            steps.append("The time of day does not change: %s." % hm(start))
        if implied != end:
            raise GeneratorError("duration_arith reasoning does not reproduce the gold")
        gold = fmt_dt(end)
        steps.append("The %s is %s." % ("end" if sign > 0 else "start", gold))
        if sign > 0:
            template = "end_after_duration"
            body = "%s's job ran from %s on %s for %s (%s's log). When did it end?" % (
                name, hm(start), fmt_date(start.date()), duration_text(weeks, days, hours, minutes), name)
        else:
            template = "start_before_duration"
            body = "%s's job ran until %s on %s for %s (%s's log). When did it start?" % (
                name, hm(start), fmt_date(start.date()), duration_text(weeks, days, hours, minutes), name)
        return {
            "answer_type": "datetime",
            "gold": gold,
            "body": body,
            "steps": steps,
            "template": template,
            "entities": [name, "%+d" % sign, duration_text(weeks, days, hours, minutes), fmt_local(start)],
            "params": {"start": fmt_dt(start), "operation": "plus" if sign > 0 else "minus",
                       "weeks": weeks, "days": days, "hours": hours, "minutes": minutes},
            "zones": [],
            "holidays": [],
            "names": [name],
            "date_atoms": [fmt_date(start.date())],
        }
    return None


# ---------------------------------------------------------------------------
# F2 business_days: the Nth business day after a date under a holiday calendar (date)
# ---------------------------------------------------------------------------

def f2_solver_a(start, n, holidays):
    d = start
    count = 0
    while count < n:
        d += timedelta(days=1)
        if d.weekday() < 5 and d not in holidays:
            count += 1
    return d


def count_weekdays(first, last):
    """Weekdays (Monday to Friday) among the ordinals first..last inclusive (1 = Monday)."""
    days = last - first + 1
    full_weeks, remainder = divmod(days, 7)
    count = full_weeks * 5
    for ordinal in range(last - remainder + 1, last + 1):
        if ordinal % 7 in (1, 2, 3, 4, 5):
            count += 1
    return count


def f2_solver_b(start, n, holidays):
    """Ordinal arithmetic: grow the span until it holds exactly n business days, then step
    back from its last day (which may be a weekend day or a holiday) onto the n-th one."""
    hol = {h.toordinal() for h in holidays}
    base = start.toordinal()
    span = n + (n // 5) * 2 + 2
    for _ in range(16):
        end = base + span
        weekdays = count_weekdays(base + 1, end)
        hits = sum(1 for h in hol if base + 1 <= h <= end and h % 7 in (1, 2, 3, 4, 5))
        business = weekdays - hits
        if business == n:
            break
        span += n - business
    else:
        raise GeneratorError("business_days solver B did not converge")
    while end % 7 in (0, 6) or end in hol:
        end -= 1
    return date.fromordinal(end)


def weekday_explanation(d):
    jan1 = date(d.year, 1, 1)
    offset_days = (d - jan1).days
    weeks, remainder = divmod(offset_days, 7)
    return ("%s is %s plus %s; %s is a %s, and that is %d weeks and %s, so %s is a %s" % (
        fmt_date(d), fmt_date(jan1), plural(offset_days, "day"), fmt_date(jan1), WEEKDAY_NAMES[jan1.weekday()],
        weeks, plural(remainder, "day"), fmt_date(d), WEEKDAY_NAMES[d.weekday()]))


def build_business_days(rng, ctx, split, level):
    window = YEAR_WINDOWS[split]
    parity = DAY_PARITY.get(split)
    low, high = window_bounds(window)
    (n_min, n_max), (h_min, h_max), (t_min, t_max) = F2_CONFIG[level]
    for _ in range(MAX_ATTEMPTS):
        n = rng.randint(n_min, n_max)
        reach = timedelta(days=2 * n + 10)
        d = sample_date(rng, window, parity,
                        pred=lambda x: x - timedelta(days=7) >= low and x + reach <= high)
        if d is None:
            continue
        name = rng.choice(PERSON_NAMES[split])
        found = None
        for _ in range(40):
            holidays = draw_holidays(rng, ctx, split, d - timedelta(days=7), d + reach, rng.randint(h_min, h_max))
            if holidays is None:
                continue
            end = f2_solver_a(d, n, set(holidays))
            hits = sum(1 for h in holidays if d < h <= end and h.weekday() < 5)
            if t_min <= hits <= t_max and in_window(end, window):
                found = (holidays, end)
                break
        if found is None:
            continue
        holidays, end = found
        if d in holidays:
            continue  # the start date itself is not a holiday
        if level == "challenging" and end.month == d.month:
            continue
        if level == "simple" and end.month != d.month:
            continue
        end_b = f2_solver_b(d, n, set(holidays))
        if end != end_b:
            raise GeneratorError("business_days solvers disagree for %s N=%d" % (fmt_date(d), n))
        weekday_stated = level in ("simple", "moderate")
        hol_list = holiday_text(holidays)
        if weekday_stated:
            arrival = "A request arrives on %s, %s." % (WEEKDAY_NAMES[d.weekday()], fmt_date(d))
        else:
            arrival = "A request arrives on %s." % fmt_date(d)
        body = ("Business days are Monday to Friday. %s's office closes on weekends and these holidays: %s. %s "
                "What date is %d business days later?") % (name, hol_list, arrival, n)
        if weekday_stated:
            steps = ["%s is a %s. Business days are Monday to Friday, excluding the listed holidays." % (
                fmt_date(d), WEEKDAY_NAMES[d.weekday()])]
        else:
            steps = ["%s. Business days are Monday to Friday, excluding the listed holidays." % weekday_explanation(d)]
        entries = []
        current = d
        count = 0
        hol_set = set(holidays)
        while count < n:
            current += timedelta(days=1)
            if current.weekday() >= 5:
                continue
            if current in hol_set:
                entries.append("%s %s holiday %s, skipped" % (
                    fmt_date(current), WEEKDAY_SHORT[current.weekday()], holidays[current]))
            else:
                count += 1
                entries.append("%s %s business day %d" % (fmt_date(current), WEEKDAY_SHORT[current.weekday()], count))
        steps.append("Counting business days after %s: %s." % (fmt_date(d), "; ".join(entries)))
        gold = fmt_date(end)
        steps.append("The %s business day after %s is %s." % (ordinal_word(n), fmt_date(d), gold))
        return {
            "answer_type": "date",
            "gold": gold,
            "body": body,
            "steps": steps,
            "template": "nth_business_day",
            "entities": [name, "N=%d" % n] + sorted(holidays.values()),
            "params": {"start": fmt_date(d), "n": n, "holidays": sorted(fmt_date(h) for h in holidays)},
            "zones": [],
            "holidays": [fmt_date(h) for h in holidays],
            "names": [name] + sorted(holidays.values()),
            "date_atoms": [fmt_date(d)] + [fmt_date(h) for h in holidays],
        }
    return None


# ---------------------------------------------------------------------------
# F3 tz_convert: the same instant in another zone (datetime)
# ---------------------------------------------------------------------------

def f3_solver_a(local_a, za, zb):
    return local_a.replace(tzinfo=za).astimezone(zb).replace(tzinfo=None)


def f3_solver_b(local_a, za, zb):
    off_a = offset_minutes(local_a, za)
    utc_minutes = local_a.toordinal() * 1440 + local_a.hour * 60 + local_a.minute - off_a
    ordinal, remainder = divmod(utc_minutes, 1440)
    utc_naive = datetime.combine(date.fromordinal(ordinal), time(remainder // 60, remainder % 60))
    off_b = utc_offset_minutes(utc_naive.replace(tzinfo=UTC), zb)
    local_minutes = utc_minutes + off_b
    ordinal, remainder = divmod(local_minutes, 1440)
    return datetime.combine(date.fromordinal(ordinal), time(remainder // 60, remainder % 60))


def f3_classify(gap_minutes, transition_hours, fractional, date_change):
    if gap_minutes <= 180 and (transition_hours is None or transition_hours > 720) \
            and not fractional and not date_change:
        return "simple"
    if gap_minutes <= 480 and (transition_hours is None or transition_hours > 72):
        return "moderate"
    return "challenging"


def build_tz_convert(rng, ctx, split, level):
    pool = ctx.zone_pools[split]
    if len(pool) < 2:
        return None
    window = YEAR_WINDOWS[split]
    parity = DAY_PARITY.get(split)
    for _ in range(MAX_ATTEMPTS):
        dst = ctx.zones_with_transitions(split)
        near_mode = level == "challenging" and dst and rng.random() < 0.5
        if near_mode:
            za = rng.choice(dst)
            zb = rng.choice(pool)
            if za == zb:
                continue
            transition = rng.choice(ctx.window_transitions(split, za))
            utc = transition + timedelta(minutes=rng.choice((-1, 1)) * rng.randint(5, 72 * 60))
            local_a = utc.astimezone(get_zone(za)).replace(tzinfo=None).replace(minute=0, second=0)
            local_a = local_a + timedelta(minutes=5 * rng.randint(0, 11))
            utc = local_a.replace(tzinfo=get_zone(za)).astimezone(UTC)
        else:
            za = rng.choice(pool)
            zb = rng.choice(pool)
            if za == zb:
                continue
            d = sample_date(rng, window, parity)
            if d is None:
                continue
            step = 15 if level == "simple" else 5
            local_a = datetime(d.year, d.month, d.day, rng.randint(0, 23), step * rng.randint(0, 60 // step - 1))
            utc = local_a.replace(tzinfo=get_zone(za)).astimezone(UTC)
        za_tz, zb_tz = get_zone(za), get_zone(zb)
        if not valid_local(local_a, za_tz) or not in_window(local_a.date(), window):
            continue
        if not parity_ok((local_a.date(),), parity):
            continue
        local_b = utc.astimezone(zb_tz).replace(tzinfo=None)
        if not valid_local(local_b, zb_tz):
            continue
        off_a = offset_minutes(local_a, za_tz)
        off_b = utc_offset_minutes(utc, zb_tz)
        gap = abs(off_a - off_b)
        transition_hours = ctx.nearest_transition_hours(split, (za, zb), utc)
        fractional = off_a % 60 != 0 or off_b % 60 != 0
        date_change = local_b.date() != local_a.date()
        if f3_classify(gap, transition_hours, fractional, date_change) != level:
            continue
        local_b_a = f3_solver_a(local_a, za_tz, zb_tz)
        local_b_b = f3_solver_b(local_a, za_tz, zb_tz)
        if local_b_a != local_b_b or local_b_a != local_b:
            raise GeneratorError("tz_convert solvers disagree for %s %s -> %s: aware=%s ordinal=%s direct=%s" % (
                fmt_local(local_a), za, zb, fmt_local(local_b_a), fmt_local(local_b_b), fmt_local(local_b)))
        gold = fmt_dt(local_b_a)
        utc_naive = local_a - timedelta(minutes=off_a)
        if local_b_a.date() == local_a.date():
            day_note = "the same day"
        elif local_b_a.date() > local_a.date():
            day_note = "the next day"
        else:
            day_note = "the previous day"
        if off_b < 0:
            shift = "minus %d hours%s" % (abs(off_b) // 60, " %d minutes" % (abs(off_b) % 60) if off_b % 60 else "")
        else:
            shift = "plus %d hours%s" % (off_b // 60, " %d minutes" % (off_b % 60) if off_b % 60 else "")
        steps = [
            "In %s the UTC offset at %s on %s is UTC%s, so the moment is %s UTC." % (
                za, hm(local_a), fmt_date(local_a.date()), fmt_offset(off_a), fmt_local(utc_naive)),
            "In %s the UTC offset at that moment is UTC%s, so %s UTC %s is %s in %s, %s." % (
                zb, fmt_offset(off_b), fmt_local(utc_naive), shift, fmt_local(local_b_a), zb, day_note),
            "The answer is %s." % gold,
        ]
        template = rng.choice(("what_time_in_b", "when_it_is_in_a"))
        if template == "what_time_in_b":
            body = "What is the date and time in %s when it is %s in %s?" % (zb, fmt_local(local_a), za)
        else:
            body = "When it is %s in %s, what is the date and time in %s?" % (fmt_local(local_a), za, zb)
        return {
            "answer_type": "datetime",
            "gold": gold,
            "body": body,
            "steps": steps,
            "template": template,
            "entities": [za, zb, fmt_local(local_a)],
            "params": {"local": fmt_dt(local_a), "from_zone": za, "to_zone": zb},
            "zones": [za, zb],
            "holidays": [],
            "names": [],
            "date_atoms": [fmt_date(local_a.date())],
        }
    return None


# ---------------------------------------------------------------------------
# F4 weekday_nth: the Nth given weekday of a month (date), or the weekday of a date (enum)
# ---------------------------------------------------------------------------

def f4_nth_solver_a(year, month, weekday, n):
    weeks = calendar.Calendar(firstweekday=0).monthdatescalendar(year, month)
    matches = [d for week in weeks for d in week if d.month == month and d.weekday() == weekday]
    if len(matches) < n:
        return None
    return matches[n - 1]


def f4_nth_solver_b(year, month, weekday, n):
    first = date(year, month, 1)
    day = 1 + (weekday - first.weekday()) % 7 + 7 * (n - 1)
    if day > month_len(year, month):
        return None
    return date(year, month, day)


def f4_weekday_solver_a(d):
    return d.strftime("%A")


def f4_weekday_solver_b(d):
    return WEEKDAY_NAMES[d.weekday()]


def f4_date_level(d):
    if is_leap(d.year) and (d.month, d.day) >= (3, 1):
        return "challenging"
    if (d.month, d.day) in ((12, 31), (1, 1), (2, 29)):
        return "challenging"
    if d.day <= 15 and month_len(d.year, d.month) == 31:
        return "simple"
    return "moderate"


def build_weekday_nth(rng, ctx, split, level):
    window = YEAR_WINDOWS[split]
    parity = DAY_PARITY.get(split)
    variant = ("nth", "weekday_of_date")[ctx.index % 2]
    for _ in range(MAX_ATTEMPTS):
        if variant == "nth":
            if level == "simple":
                n, month, weekday = rng.randint(1, 2), rng.choice(MONTHS_31), rng.randint(0, 6)
            elif level == "moderate":
                n, month, weekday = rng.choice((3, 4)), rng.choice(MONTHS_31 + MONTHS_30), rng.randint(0, 6)
            else:
                month = rng.choice((2, 4, 6, 9, 11))
            year = rng.randint(window[0], window[1])
            if level == "challenging":
                if month == 2:
                    if is_leap(year) and rng.random() < 0.5:
                        n, weekday = 5, date(year, 2, 1).weekday()
                    else:
                        n, weekday = 4, rng.randint(0, 6)
                else:
                    n, weekday = rng.choice((4, 5)), rng.randint(0, 6)
            gold_date = f4_nth_solver_a(year, month, weekday, n)
            gold_date_b = f4_nth_solver_b(year, month, weekday, n)
            if gold_date != gold_date_b:
                raise GeneratorError("weekday_nth solvers disagree for %d-%02d %s %d" % (year, month, WEEKDAY_NAMES[weekday], n))
            if gold_date is None or not parity_ok((gold_date,), parity):
                continue
            first = date(year, month, 1)
            first_target = gold_date - timedelta(days=7 * (n - 1))
            steps = [
                "%s is a %s." % (fmt_date(first), WEEKDAY_NAMES[first.weekday()]),
                "The first %s of %s %d is %s, %s later." % (
                    WEEKDAY_NAMES[weekday], month_name(month), year, fmt_date(first_target), plural((first_target - first).days, "day")),
            ]
            if n == 1:
                steps.append("So the 1st %s of %s %d is %s." % (WEEKDAY_NAMES[weekday], month_name(month), year, fmt_date(gold_date)))
            else:
                steps.append("The %s %s is %d weeks later: %s plus %d days is %s." % (
                    ordinal_word(n), WEEKDAY_NAMES[weekday], n - 1, fmt_date(first_target), 7 * (n - 1), fmt_date(gold_date)))
            gold = fmt_date(gold_date)
            body = "What is the %s %s of %s %d?" % (ordinal_word(n), WEEKDAY_NAMES[weekday], month_name(month), year)
            return {
                "answer_type": "date",
                "gold": gold,
                "body": body,
                "steps": steps,
                "template": "nth_weekday",
                "entities": ["%s %d" % (month_name(month), year), WEEKDAY_NAMES[weekday], "N=%d" % n],
                "extra_anchors": [str(year)],
                "params": {"year": year, "month": month, "weekday": WEEKDAY_NAMES[weekday], "n": n},
                "zones": [],
                "holidays": [],
                "names": [],
                "date_atoms": [gold],
            }
        d = sample_date(rng, window, parity)
        if d is None or f4_date_level(d) != level:
            continue
        name_a = f4_weekday_solver_a(d)
        name_b = f4_weekday_solver_b(d)
        if name_a != name_b:
            raise GeneratorError("weekday_nth solvers disagree for %s" % fmt_date(d))
        jan1 = date(d.year, 1, 1)
        offset_days = (d - jan1).days
        weeks, remainder = divmod(offset_days, 7)
        year_note = "%d is a leap year" % d.year if is_leap(d.year) else "%d is not a leap year" % d.year
        month_sum = " + ".join(str(month_len(d.year, m)) for m in range(1, d.month))
        steps = [
            "%s is a %s. %s: %s is day %d of the year (%s%d)." % (
                fmt_date(jan1), WEEKDAY_NAMES[jan1.weekday()], year_note, fmt_date(d), offset_days + 1,
                (month_sum + " + ") if month_sum else "", d.day),
            "%d days after a %s is %d weeks and %d days, so %s is a %s." % (
                offset_days, WEEKDAY_NAMES[jan1.weekday()], weeks, remainder, fmt_date(d), name_a),
            "The answer is %s." % name_a,
        ]
        body = ("What day of the week is %s? Answer with the weekday name "
                "(Monday/Tuesday/Wednesday/Thursday/Friday/Saturday/Sunday).") % fmt_date(d)
        return {
            "answer_type": "enum",
            "gold": name_a,
            "enum": list(WEEKDAY_NAMES),
            "body": body,
            "steps": steps,
            "template": "weekday_of_date",
            "entities": [fmt_date(d)],
            "params": {"date": fmt_date(d), "weekday_names": list(WEEKDAY_NAMES)},
            "zones": [],
            "holidays": [],
            "names": [],
            "date_atoms": [fmt_date(d)],
        }
    return None


# ---------------------------------------------------------------------------
# F5 iso_week: the ISO week number of a date (int), or the Monday of an ISO week (date)
# ---------------------------------------------------------------------------

def f5_week_solver_a(d):
    return d.isocalendar()[1]


def f5_week_solver_b(d):
    ordinal = d.toordinal()
    thursday = ordinal + 3 - (ordinal - 1) % 7                  # Thursday of d's week (Monday + 3)
    iso_year = date.fromordinal(thursday).year
    jan4 = date(iso_year, 1, 4).toordinal()
    first_thursday = jan4 - (jan4 - 1) % 7 + 3                  # Thursday of the week containing January 4
    return (thursday - first_thursday) // 7 + 1


def f5_monday_solver_a(year, week):
    return date.fromisocalendar(year, week, 1)


def f5_monday_solver_b(year, week):
    jan4 = date(year, 1, 4).toordinal()
    monday = jan4 - (jan4 - 1) % 7 + 7 * (week - 1)
    next_jan4 = date(year + 1, 1, 4).toordinal()
    if monday >= next_jan4 - (next_jan4 - 1) % 7:
        return None
    return date.fromordinal(monday)


def f5_date_level(d):
    """Dial: proximity to the ISO year boundary."""
    if (d.month, d.day) >= (12, 24) or (d.month, d.day) <= (1, 7):
        return "challenging"
    if 10 <= d.isocalendar()[1] <= 40:
        return "simple"
    return "moderate"


def build_iso_week(rng, ctx, split, level):
    window = YEAR_WINDOWS[split]
    parity = DAY_PARITY.get(split)
    variant = ("week_of_date", "monday_of_week")[ctx.index % 2]
    for _ in range(MAX_ATTEMPTS):
        if variant == "week_of_date":
            d = sample_date(rng, window, parity)
            if d is None or f5_date_level(d) != level:
                continue
            week = f5_week_solver_a(d)
            iso_year = d.isocalendar()[0]
            week_b = f5_week_solver_b(d)
            if week != week_b:
                raise GeneratorError("iso_week solvers disagree for %s" % fmt_date(d))
            gold = str(week)
            monday = d - timedelta(days=d.weekday())
            thursday = monday + timedelta(days=3)
            first_monday = date(iso_year, 1, 4) - timedelta(days=date(iso_year, 1, 4).weekday())
            steps = [
                "%s is a %s, so its week runs from Monday %s to Sunday %s and its Thursday is %s." % (
                    fmt_date(d), WEEKDAY_NAMES[d.weekday()], fmt_date(monday), fmt_date(monday + timedelta(days=6)), fmt_date(thursday)),
                "The Thursday lies in %d, so the ISO year is %d. ISO week 1 of %d starts on Monday %s (the week containing January 4)." % (
                    iso_year, iso_year, iso_year, fmt_date(first_monday)),
                "%s is %d weeks after %s, so %s is in ISO week %d." % (
                    fmt_date(monday), (monday - first_monday).days // 7, fmt_date(first_monday), fmt_date(d), week),
            ]
            return {
                "answer_type": "int",
                "gold": gold,
                "body": "What is the ISO week number of %s?" % fmt_date(d),
                "steps": steps,
                "template": "week_of_date",
                "entities": [fmt_date(d)],
                "params": {"date": fmt_date(d)},
                "zones": [],
                "holidays": [],
                "names": [],
                "date_atoms": [fmt_date(d)],
            }
        year = rng.randint(window[0], window[1])
        if level == "simple":
            week = rng.randint(10, 40)
        elif level == "moderate":
            week = rng.choice(list(range(4, 10)) + list(range(44, 50)))
        else:
            week = rng.choice(list(range(1, 4)) + list(range(50, 54)))
        try:
            monday = f5_monday_solver_a(year, week)
        except ValueError:
            continue
        monday_b = f5_monday_solver_b(year, week)
        if monday != monday_b:
            raise GeneratorError("iso_week solvers disagree for %d-W%02d" % (year, week))
        if not in_window(monday, window) or not parity_ok((monday,), parity):
            continue
        jan4 = date(year, 1, 4)
        first_monday = jan4 - timedelta(days=jan4.weekday())
        gold = fmt_date(monday)
        steps = [
            "ISO week 1 of %d starts on Monday %s (the week containing %s, so the week with the first Thursday of the year)." % (
                year, fmt_date(first_monday), fmt_date(jan4)),
            "Week %d starts %d weeks later: %s plus %d days is %s." % (
                week, week - 1, fmt_date(first_monday), 7 * (week - 1), gold),
            "The answer is %s." % gold,
        ]
        return {
            "answer_type": "date",
            "gold": gold,
            "body": "Which Monday starts ISO week %d of %d?" % (week, year),
            "steps": steps,
            "template": "monday_of_week",
            "entities": ["%d" % year, "W%d" % week],
            "extra_anchors": [str(year)],
            "params": {"iso_year": year, "iso_week": week},
            "zones": [],
            "holidays": [],
            "names": [],
            "date_atoms": [gold],
        }
    return None


# ---------------------------------------------------------------------------
# F6 elapsed: full days, hours or minutes between two instants in two zones (int)
# ---------------------------------------------------------------------------

def f6_solver_a(local1, z1, local2, z2):
    return int((local2.replace(tzinfo=z2) - local1.replace(tzinfo=z1)).total_seconds() // 60)


def f6_solver_b(local1, z1, local2, z2):
    minutes1 = local1.toordinal() * 1440 + local1.hour * 60 + local1.minute - offset_minutes(local1, z1)
    minutes2 = local2.toordinal() * 1440 + local2.hour * 60 + local2.minute - offset_minutes(local2, z2)
    return minutes2 - minutes1


def f6_classify(diff_minutes, has_transition, fractional, unit, exact):
    if has_transition or diff_minutes > 7 * 1440:
        return "challenging"
    if diff_minutes <= 600 and not fractional and exact and unit in ("minutes", "hours"):
        return "simple"
    return "moderate"


def build_elapsed(rng, ctx, split, level):
    pool = ctx.zone_pools[split]
    if len(pool) < 2:
        return None
    window = YEAR_WINDOWS[split]
    parity = DAY_PARITY.get(split)
    unit = rng.choice(("hours", "days"))
    for _ in range(MAX_ATTEMPTS):
        dst = ctx.zones_with_transitions(split)
        near_mode = level == "challenging" and dst and rng.random() < 0.7
        if near_mode:
            z_dst = rng.choice(dst)
            other = rng.choice(pool)
            if other == z_dst:
                continue
            transition = rng.choice(ctx.window_transitions(split, z_dst))
            first_utc = transition - timedelta(days=rng.randint(1, 10), minutes=5 * rng.randint(0, 287))
            second_utc = transition + timedelta(days=rng.randint(1, 10), minutes=5 * rng.randint(0, 287))
            if rng.random() < 0.5:
                z1, z2 = z_dst, other
            else:
                z1, z2 = other, z_dst
            local1 = first_utc.astimezone(get_zone(z1)).replace(tzinfo=None)
            local2 = second_utc.astimezone(get_zone(z2)).replace(tzinfo=None)
        else:
            z1 = rng.choice(pool)
            z2 = rng.choice(pool)
            if z1 == z2:
                continue
            d1 = sample_date(rng, window, parity)
            if d1 is None:
                continue
            if level == "simple":
                unit = rng.choice(("minutes", "hours"))
                span = 5 * rng.randint(6, 120) if unit == "minutes" else 60 * rng.randint(1, 10)
            elif level == "moderate":
                span = 5 * rng.randint(120, 7 * 288)
            else:
                span = 5 * rng.randint(2 * 288, 40 * 288)
            local1 = datetime(d1.year, d1.month, d1.day, rng.randint(0, 23), 5 * rng.randint(0, 11))
            first_utc = local1.replace(tzinfo=get_zone(z1)).astimezone(UTC)
            second_utc = first_utc + timedelta(minutes=span)
            local2 = second_utc.astimezone(get_zone(z2)).replace(tzinfo=None)
        z1_tz, z2_tz = get_zone(z1), get_zone(z2)
        if not valid_local(local1, z1_tz) or not valid_local(local2, z2_tz):
            continue
        if not in_window(local1.date(), window) or not in_window(local2.date(), window):
            continue
        if not parity_ok((local1.date(), local2.date()), parity):
            continue
        diff = f6_solver_a(local1, z1_tz, local2, z2_tz)
        if diff <= 0:
            continue
        diff_b = f6_solver_b(local1, z1_tz, local2, z2_tz)
        if diff != diff_b:
            raise GeneratorError("elapsed solvers disagree for %s %s -> %s %s" % (fmt_local(local1), z1, fmt_local(local2), z2))
        off1 = offset_minutes(local1, z1_tz)
        off2 = offset_minutes(local2, z2_tz)
        fractional = off1 % 60 != 0 or off2 % 60 != 0
        transition_zone, transition_at = ctx.transition_between(split, (z1, z2), first_utc, second_utc)
        has_transition = transition_at is not None
        exact = diff % UNIT_MINUTES[unit] == 0
        if f6_classify(diff, has_transition, fractional, unit, exact) != level:
            continue
        gold = str(diff // UNIT_MINUTES[unit])
        utc1 = first_utc.replace(tzinfo=None)
        utc2 = second_utc.replace(tzinfo=None)
        days, rest = divmod(diff, 1440)
        hours, minutes = divmod(rest, 60)
        steps = [
            "%s on %s in %s is at UTC%s, so it is %s UTC." % (
                hm(local1), fmt_date(local1.date()), z1, fmt_offset(off1), fmt_local(utc1)),
            "%s on %s in %s is at UTC%s, so it is %s UTC." % (
                hm(local2), fmt_date(local2.date()), z2, fmt_offset(off2), fmt_local(utc2)),
        ]
        if has_transition:
            tz_change = get_zone(transition_zone)
            local_transition = transition_at.astimezone(tz_change).replace(tzinfo=None)
            before = utc_offset_minutes(transition_at - timedelta(minutes=1), tz_change)
            after = utc_offset_minutes(transition_at, tz_change)
            naive_gap = int((local2 - local1).total_seconds() // 60)
            steps.append("Note: %s changes its UTC offset from UTC%s to UTC%s at %s %s time, between the two instants, so "
                         "the wall-clock difference of %d minutes is not the elapsed time." % (
                             transition_zone, fmt_offset(before), fmt_offset(after), fmt_local(local_transition), transition_zone, naive_gap))
        steps.append("From %s to %s UTC is %d days %d hours %d minutes, that is %d minutes." % (
            fmt_local(utc1), fmt_local(utc2), days, hours, minutes, diff))
        steps.append("Full %s: %d divided by %d is %d remainder %d, so %d full %s elapsed." % (
            unit, diff, UNIT_MINUTES[unit], diff // UNIT_MINUTES[unit], diff % UNIT_MINUTES[unit], diff // UNIT_MINUTES[unit], unit))
        question = {
            "minutes": "How many full minutes elapsed?",
            "hours": "How many full hours elapsed?",
            "days": "How many full 24-hour days elapsed?",
        }[unit]
        body = "A call starts at %s in %s and ends at %s in %s. %s" % (
            fmt_local(local1), z1, fmt_local(local2), z2, question)
        return {
            "answer_type": "int",
            "gold": gold,
            "body": body,
            "steps": steps,
            "template": "elapsed_full_units",
            "entities": [z1, z2, fmt_local(local1), fmt_local(local2), unit],
            "params": {"start": fmt_dt(local1), "start_zone": z1, "end": fmt_dt(local2), "end_zone": z2, "unit": unit},
            "zones": [z1, z2],
            "holidays": [],
            "names": [],
            "date_atoms": [fmt_date(local1.date()), fmt_date(local2.date())],
        }
    return None


# ---------------------------------------------------------------------------
# F7 recurrence: the k-th date of a weekly pattern that skips listed holidays (date)
# ---------------------------------------------------------------------------

def f7_solver_a(start, k, pattern, holidays):
    d = start
    count = 0
    while True:
        if d.weekday() in pattern and d not in holidays:
            count += 1
            if count == k:
                return d
        d += timedelta(days=1)


def f7_solver_b(start, k, pattern, holidays):
    ordinal = start.toordinal()
    monday = ordinal - (ordinal - 1) % 7
    hol = {h.toordinal() for h in holidays}
    candidates = []
    for week in range(k + len(hol) + 2):
        for weekday in pattern:
            candidate = monday + 7 * week + weekday
            if candidate >= ordinal and candidate not in hol:
                candidates.append(candidate)
    candidates.sort()
    return date.fromordinal(candidates[k - 1])


def build_recurrence(rng, ctx, split, level):
    window = YEAR_WINDOWS[split]
    parity = DAY_PARITY.get(split)
    low, high = window_bounds(window)
    k0, k1, s0, s1, t0, t1 = F7_CONFIG[level]
    for _ in range(MAX_ATTEMPTS):
        k = rng.randint(k0, k1)
        size = rng.randint(s0, s1)
        pattern = tuple(sorted(pick_distinct(rng, range(7), size)))
        on_start = level == "simple" or (level == "moderate" and rng.random() < 0.5)
        if on_start:
            d = sample_date(rng, window, parity, pred=lambda x: x.weekday() in pattern)
        else:
            d = sample_date(rng, window, parity, pred=lambda x: x.weekday() not in pattern)
        if d is None or d + timedelta(days=7 * (k + 6)) > high or d - timedelta(days=7) < low:
            continue
        name = rng.choice(PERSON_NAMES[split])
        skips = rng.randint(t0, t1)
        candidates = []
        cursor = d
        while len(candidates) < k + skips + 3:
            if cursor.weekday() in pattern:
                candidates.append(cursor)
            cursor += timedelta(days=1)
        hit_pool = [i for i in range(k + skips) if parity_ok((candidates[i],), parity)]
        if len(hit_pool) < skips:
            continue
        hit_indices = set(pick_distinct(rng, hit_pool, skips))
        combos = holiday_combos(rng)
        named = {}
        for index in sorted(hit_indices):
            word, number = combos[len(named)]
            named[candidates[index]] = "%s (%s %d)" % (word, ctx.region(split), number)
        for _ in range(rng.randint(1, 4)):
            extra = adjust_parity(d + timedelta(days=rng.randint(0, (candidates[-1] - d).days + 3)), parity)
            if extra.weekday() in pattern or extra in named or not in_window(extra, window):
                continue
            word, number = combos[len(named)]
            named[extra] = "%s (%s %d)" % (word, ctx.region(split), number)
        result = f7_solver_a(d, k, pattern, set(named))
        result_b = f7_solver_b(d, k, pattern, set(named))
        if result != result_b:
            raise GeneratorError("recurrence solvers disagree for %s" % fmt_date(d))
        actual_skips = sum(1 for h in named if d <= h <= result and h.weekday() in pattern)
        if actual_skips != skips or not in_window(result, window):
            continue
        if level == "challenging" and result.month == d.month:
            continue
        entries = []
        cursor = d
        count = 0
        while count < k:
            if cursor.weekday() in pattern:
                if cursor in named:
                    entries.append("%s %s skipped (%s)" % (fmt_date(cursor), WEEKDAY_SHORT[cursor.weekday()], named[cursor]))
                else:
                    count += 1
                    entries.append("%s %s meeting %d" % (fmt_date(cursor), WEEKDAY_SHORT[cursor.weekday()], count))
            cursor += timedelta(days=1)
        first_meeting = d
        while first_meeting.weekday() not in pattern or first_meeting in named:
            first_meeting += timedelta(days=1)
        if len(pattern) == 1:
            opening = "The pattern day is %s. The first meeting on or after %s is on %s (%s)." % (
                WEEKDAY_NAMES[pattern[0]], fmt_date(d), fmt_date(first_meeting), WEEKDAY_NAMES[first_meeting.weekday()])
        else:
            opening = "The pattern days are %s. The first meeting on or after %s is on %s (%s)." % (
                join_and([WEEKDAY_NAMES[w] for w in pattern]), fmt_date(d), fmt_date(first_meeting), WEEKDAY_NAMES[first_meeting.weekday()])
        gold = fmt_date(result)
        steps = [
            opening,
            "Counting meetings from %s, skipping the listed holidays: %s." % (fmt_date(d), "; ".join(entries)),
            "The %s meeting is on %s." % (ordinal_word(k), gold),
        ]
        pattern_text = ", ".join(WEEKDAY_NAMES[w] for w in pattern)
        if named:
            body = ("%s's club: %s from %s, skipping these holidays: %s. Which date is the %s meeting?") % (
                name, pattern_text, fmt_date(d), holiday_text(named), ordinal_word(k))
        else:
            body = ("%s's club: %s, no holidays, from %s. Which date is the %s meeting?") % (
                name, pattern_text, fmt_date(d), ordinal_word(k))
        return {
            "answer_type": "date",
            "gold": gold,
            "body": body,
            "steps": steps,
            "template": "kth_meeting",
            "entities": [name, "k=%d" % k, pattern_text] + sorted(named.values()),
            "params": {"start": fmt_date(d), "weekdays": [WEEKDAY_NAMES[w] for w in pattern], "k": k,
                       "holidays": sorted(fmt_date(h) for h in named)},
            "zones": [],
            "holidays": [fmt_date(h) for h in named],
            "names": [name] + sorted(named.values()),
            "date_atoms": [fmt_date(d)] + [fmt_date(h) for h in named],
        }
    return None


# ---------------------------------------------------------------------------
# F8 meeting_slot: the earliest 60-minute slot inside two working windows (datetime)
# ---------------------------------------------------------------------------

def f8_solver_a(a_start, a_end, b_start, b_end, za, zb):
    t = a_start
    while t + timedelta(minutes=60) <= a_end:
        tb = t.replace(tzinfo=za).astimezone(zb).replace(tzinfo=None)
        if tb.date() == b_start.date() and b_start <= tb and tb + timedelta(minutes=60) <= b_end:
            return t
        t += timedelta(minutes=30)
    return None


def f8_solver_b(a_start, a_end, b_start, b_end, za, zb):
    low = b_start.replace(tzinfo=zb).astimezone(za).replace(tzinfo=None)
    high = b_end.replace(tzinfo=zb).astimezone(za).replace(tzinfo=None)
    start = max(a_start, low)
    end = min(a_end, high)
    if end - start < timedelta(minutes=60):
        return None
    minutes = start.hour * 60 + start.minute
    grid = ((minutes + 29) // 30) * 30
    if grid >= 1440:
        return None
    t = datetime.combine(start.date(), time(grid // 60, grid % 60))
    if t + timedelta(minutes=60) <= end:
        return t
    return None


def f8_classify(gap_minutes, near, fractional, overlap_minutes, same_windows):
    if gap_minutes > 480 or near or overlap_minutes < 120:
        return "challenging"
    if gap_minutes <= 180 and not fractional and overlap_minutes >= 240 and same_windows:
        return "simple"
    return "moderate"


def build_meeting_slot(rng, ctx, split, level):
    pool = ctx.zone_pools[split]
    if len(pool) < 2:
        return None
    window = YEAR_WINDOWS[split]
    parity = DAY_PARITY.get(split)
    for _ in range(MAX_ATTEMPTS):
        dst = ctx.zones_with_transitions(split)
        near_mode = level == "challenging" and dst and rng.random() < 0.4
        if near_mode:
            z_dst = rng.choice(dst)
            transition = rng.choice(ctx.window_transitions(split, z_dst))
            d = (transition + timedelta(hours=rng.randint(-30, 30))).astimezone(get_zone(z_dst)).date()
            if not in_window(d, window) or not parity_ok((d,), parity):
                continue
            if rng.random() < 0.5:
                za, zb = z_dst, rng.choice(pool)
            else:
                zb, za = z_dst, rng.choice(pool)
            if za == zb:
                continue
        else:
            za = rng.choice(pool)
            zb = rng.choice(pool)
            if za == zb:
                continue
            d = sample_date(rng, window, parity)
            if d is None:
                continue
        if level == "simple":
            wa, wb = (9, 17), (9, 17)
        elif level == "moderate":
            wa = rng.choice(((9, 17), (8, 16), (10, 18)))
            wb = rng.choice(((9, 17), (8, 16), (10, 18)))
            if wb == wa:
                wb = (9, 17) if wa != (9, 17) else (8, 16)
        else:
            wa = rng.choice(F8_WINDOWS)
            wb = rng.choice(F8_WINDOWS)
        a_start = datetime(d.year, d.month, d.day, wa[0])
        a_end = datetime(d.year, d.month, d.day, wa[1])
        b_start = datetime(d.year, d.month, d.day, wb[0])
        b_end = datetime(d.year, d.month, d.day, wb[1])
        za_tz, zb_tz = get_zone(za), get_zone(zb)
        if not window_ok(a_start, a_end, za_tz) or not window_ok(b_start, b_end, zb_tz):
            continue
        slot_a = f8_solver_a(a_start, a_end, b_start, b_end, za_tz, zb_tz)
        slot_b = f8_solver_b(a_start, a_end, b_start, b_end, za_tz, zb_tz)
        if slot_a != slot_b:
            raise GeneratorError("meeting_slot solvers disagree for %s %s/%s" % (fmt_date(d), za, zb))
        if slot_a is None:
            continue  # no slot: resample, never emit an unsolvable item
        utc = slot_a.replace(tzinfo=za_tz).astimezone(UTC)
        off_a = offset_minutes(slot_a, za_tz)
        off_b = utc_offset_minutes(utc, zb_tz)
        gap = abs(off_a - off_b)
        nearest = ctx.nearest_transition_hours(split, (za, zb), utc)
        near = nearest is not None and nearest <= 36
        fractional = off_a % 60 != 0 or off_b % 60 != 0
        low = b_start.replace(tzinfo=zb_tz).astimezone(za_tz).replace(tzinfo=None)
        high = b_end.replace(tzinfo=zb_tz).astimezone(za_tz).replace(tzinfo=None)
        overlap_start = max(a_start, low)
        overlap_end = min(a_end, high)
        overlap = (overlap_end - overlap_start).total_seconds() / 60.0
        if f8_classify(gap, near, fractional, overlap, wa == wb) != level:
            continue
        name_a, name_b = pick_distinct(rng, PERSON_NAMES[split], 2)
        gold = fmt_dt(slot_a)
        steps = [
            "%s works %s to %s in %s (UTC%s), and %s works %s to %s in %s (UTC%s)." % (
                name_a, hm(a_start), hm(a_end), za, fmt_offset(off_a), name_b, hm(b_start), hm(b_end), zb, fmt_offset(off_b)),
            "%s's window is %s to %s in %s time." % (
                name_b, hm(low) if low.date() == d else fmt_local(low), hm(high) if high.date() == d else fmt_local(high), za),
            "Both are available from %s to %s in %s time, an overlap of %d minutes." % (
                hm(overlap_start), hm(overlap_end), za, int(overlap)),
            "The earliest 60-minute slot on the 30-minute grid inside the overlap starts at %s." % hm(slot_a),
            "The answer is %s." % gold,
        ]
        body = ("%s and %s meet on %s for 60 minutes on the 30-minute grid. %s works %s to %s in %s. "
                "%s works %s to %s in %s. Find the earliest slot inside both windows, %s's time (%s).") % (
            name_a, name_b, fmt_date(d), name_a, hm(a_start), hm(a_end), za,
            name_b, hm(b_start), hm(b_end), zb, name_a, za)
        return {
            "answer_type": "datetime",
            "gold": gold,
            "body": body,
            "steps": steps,
            "template": "earliest_slot",
            "entities": [name_a, name_b, za, zb, fmt_date(d), "%s-%s" % (hm(a_start), hm(a_end)), "%s-%s" % (hm(b_start), hm(b_end))],
            "params": {"date": fmt_date(d), "zone_a": za, "window_a": [hm(a_start), hm(a_end)],
                       "zone_b": zb, "window_b": [hm(b_start), hm(b_end)], "slot_minutes": 60, "grid_minutes": 30},
            "zones": [za, zb],
            "holidays": [],
            "names": [name_a, name_b],
            "date_atoms": [fmt_date(d)],
        }
    return None


# ---------------------------------------------------------------------------
# G1 day_count_conv: accrual days under ACT/365 or 30/360 US (int)
# ---------------------------------------------------------------------------

def g1_adjust_30_360(d1, d2):
    day1 = min(d1.day, 30)
    day2 = 30 if (d2.day == 31 and day1 == 30) else d2.day
    return day1, day2


def g1_solver_a(d1, d2, convention):
    if convention == "act365":
        return d2.toordinal() - d1.toordinal()
    day1, day2 = g1_adjust_30_360(d1, d2)
    return 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (day2 - day1)


def g1_solver_b(d1, d2, convention):
    total = 0
    year, month = d1.year, d1.month
    while (year, month) != (d2.year, d2.month):
        if (year, month) == (d1.year, d1.month):
            total += (month_len(year, month) if convention == "act365" else 30) - (d1.day if convention == "act365" else min(d1.day, 30))
        else:
            total += month_len(year, month) if convention == "act365" else 30
        month += 1
        if month == 13:
            month = 1
            year += 1
    if convention == "act365":
        total += d2.day - d1.day if (year, month) == (d1.year, d1.month) else d2.day
    else:
        day2 = g1_adjust_30_360(d1, d2)[1]
        total += day2 - min(d1.day, 30) if (year, month) == (d1.year, d1.month) else day2
    return total


def g1_classify(convention, d1, d2):
    if convention == "act365":
        span = (d2 - d1).days
        leap_day = any(d1 < date(year, 2, 29) <= d2 for year in range(d1.year, d2.year + 1) if is_leap(year))
        if span <= 60 and d1.year == d2.year and d1.month != 2 and d2.month != 2 and not leap_day:
            return "simple"
        if span > 180 or d1.year != d2.year or leap_day:
            return "challenging"
        return "moderate"
    if d1.year != d2.year or d1.day == 31 or d2.day == 31:
        return "challenging"
    months = (d2.year - d1.year) * 12 + (d2.month - d1.month)
    return "simple" if months <= 2 else "moderate"


def build_day_count_conv(rng, ctx, split, level):
    window = YEAR_WINDOWS[split]
    high = window_bounds(window)[1]
    for _ in range(MAX_ATTEMPTS):
        convention = rng.choice(("act365", "30/360"))
        if level == "simple" and convention != "act365":
            convention = "act365"
        if convention == "act365":
            span = {"simple": rng.randint(3, 60), "moderate": rng.randint(61, 180), "challenging": rng.randint(181, 400)}[level]
            d1 = sample_date(rng, window, pred=lambda x: x + timedelta(days=span) <= high)
            if d1 is None:
                continue
            d2 = d1 + timedelta(days=span)
        else:
            for _ in range(200):
                y1, m1 = rng.randint(window[0], window[1]), rng.choice(MONTHS_NOT_FEB)
                y2, m2 = rng.randint(window[0], window[1]), rng.choice(MONTHS_NOT_FEB)
                day1 = rng.randint(1, month_len(2001, m1))
                day2 = rng.randint(1, month_len(2001, m2))
                if level == "challenging" and rng.random() < 0.7:
                    if rng.random() < 0.5 and m1 in MONTHS_31:
                        day1 = 31
                    elif m2 in MONTHS_31 and day1 >= 30:
                        day2 = 31
                d1, d2 = date(y1, m1, day1), date(y2, m2, day2)
                if d2.day == 31 and d1.day < 30:
                    continue
                if d1 > d2:
                    d1, d2 = d2, d1
                if d2.day == 31 and d1.day < 30:
                    continue
                if d1 != d2:
                    break
            else:
                continue
        gold = g1_solver_a(d1, d2, convention)
        gold_b = g1_solver_b(d1, d2, convention)
        if gold != gold_b:
            raise GeneratorError("day_count_conv solvers disagree for %s to %s" % (fmt_date(d1), fmt_date(d2)))
        if g1_classify(convention, d1, d2) != level:
            continue
        if convention == "act365":
            body = ("Using the ACT/365 convention (actual days elapsed: the end date minus the start date), "
                    "how many accrual days are there between %s and %s?") % (fmt_date(d1), fmt_date(d2))
            template = "act365"
            segments = []
            year, month = d1.year, d1.month
            while (year, month) != (d2.year, d2.month):
                if (year, month) == (d1.year, d1.month):
                    segments.append("rest of %s %d: %d days" % (month_name(month), year, month_len(year, month) - d1.day))
                else:
                    segments.append("%s %d: %d days" % (month_name(month), year, month_len(year, month)))
                month += 1
                if month == 13:
                    month = 1
                    year += 1
            if (year, month) == (d1.year, d1.month):
                segments.append("inside one month: %d - %d = %d days" % (d2.day, d1.day, d2.day - d1.day))
            else:
                segments.append("%s %d up to day %d: %d days" % (month_name(month), year, d2.day, d2.day))
            steps = [
                "ACT/365 counts the actual days from %s to %s (the start date is not counted, the end date is)." % (fmt_date(d1), fmt_date(d2)),
                "Month by month: %s." % "; ".join(segments),
                "Total: %d days." % gold,
            ]
        else:
            day1, day2 = g1_adjust_30_360(d1, d2)
            body = ("Using the 30/360 US convention (each full month counts 30 days; a start date on the 31st counts as the 30th; "
                    "an end date on the 31st counts as the 30th only when the start date is on the 30th or the 31st), "
                    "how many accrual days are there between %s and %s?") % (fmt_date(d1), fmt_date(d2))
            template = "30_360_us"
            notes = []
            if d1.day == 31:
                notes.append("the start date %s is on the 31st, which counts as day 30" % fmt_date(d1))
            if d2.day == 31:
                notes.append("the end date %s is on the 31st and the start date counts as the 30th, so the end day counts as 30" % fmt_date(d2))
            terms = (360 * (d2.year - d1.year), 30 * (d2.month - d1.month), day2 - day1)
            steps = [
                "Under 30/360 US the adjusted day numbers are %d for the start date and %d for the end date (%s)." % (
                    day1, day2, "; ".join(notes) if notes else "no adjustment needed"),
                "Days = 360 x (%d - %d) + 30 x (%d - %d) + (%d - %d) = %s = %d." % (
                    d2.year, d1.year, d2.month, d1.month, day2, day1,
                    " + ".join(str(t) if t >= 0 else "(%d)" % t for t in terms), gold),
            ]
        steps.append("The answer is %d." % gold)
        return {
            "answer_type": "int",
            "gold": str(gold),
            "body": body,
            "steps": steps,
            "template": template,
            "entities": [convention, fmt_date(d1), fmt_date(d2)],
            "params": {"convention": "ACT/365" if convention == "act365" else "30/360 US",
                       "start": fmt_date(d1), "end": fmt_date(d2)},
            "zones": [],
            "holidays": [],
            "names": [],
            "date_atoms": [fmt_date(d1), fmt_date(d2)],
        }
    return None


# ---------------------------------------------------------------------------
# G2 roll_conv: roll a due date under Following or Modified Following (date)
# ---------------------------------------------------------------------------

def g2_solver_a(d0, convention, holidays):
    d = d0
    while d.weekday() >= 5 or d in holidays:
        d += timedelta(days=1)
    if convention == "Modified Following" and d.month != d0.month:
        d = d0
        while d.weekday() >= 5 or d in holidays:
            d -= timedelta(days=1)
    return d


def g2_solver_b(d0, convention, holidays):
    hol = {h.toordinal() for h in holidays}
    ordinal = d0.toordinal()
    for _ in range(64):
        if ordinal % 7 in (0, 6):
            ordinal += (8 - ordinal % 7) % 7
            continue
        if ordinal in hol:
            ordinal += 1
            continue
        break
    else:
        raise GeneratorError("roll_conv solver B did not settle")
    if convention == "Modified Following" and date.fromordinal(ordinal).month != d0.month:
        ordinal = d0.toordinal()
        for _ in range(64):
            if ordinal % 7 == 6:
                ordinal -= 1
                continue
            if ordinal % 7 == 0:
                ordinal -= 2
                continue
            if ordinal in hol:
                ordinal -= 1
                continue
            break
        else:
            raise GeneratorError("roll_conv solver B did not settle")
    return date.fromordinal(ordinal)


def g2_classify(convention, d0, result, holidays):
    distance = (result - d0).days
    month_end = d0.day == month_len(d0.year, d0.month)
    quarter_end = month_end and d0.month in (3, 6, 9, 12)
    if result < d0:
        return "challenging"
    low, high = sorted((result.toordinal(), d0.toordinal()))
    hits = sum(1 for h in holidays if low <= h.toordinal() <= high and h.weekday() < 5)
    if hits >= 2 or (quarter_end and distance >= 2):
        return "challenging"
    if month_end or hits == 1 or convention == "Modified Following":
        return "moderate"
    if distance <= 3:
        return "simple"
    return "moderate"


def build_roll_conv(rng, ctx, split, level):
    window = YEAR_WINDOWS[split]
    low, high = window_bounds(window)
    for _ in range(MAX_ATTEMPTS):
        convention = "Following" if level == "simple" else rng.choice(("Following", "Modified Following"))
        if level == "simple":
            d0 = sample_date(rng, window, pred=lambda x: 5 <= x.day <= 24)
        else:
            year = rng.randint(window[0], window[1])
            month = rng.randint(1, 12)
            d0 = date(year, month, month_len(year, month))
        if d0 is None or d0 - timedelta(days=7) < low or d0 + timedelta(days=12) > high:
            continue
        holidays = draw_holidays(rng, ctx, split, d0 - timedelta(days=3), d0 + timedelta(days=10), rng.randint(2, 6))
        if holidays is None:
            continue
        result = g2_solver_a(d0, convention, set(holidays))
        result_b = g2_solver_b(d0, convention, set(holidays))
        if result != result_b:
            raise GeneratorError("roll_conv solvers disagree for %s" % fmt_date(d0))
        if g2_classify(convention, d0, result, holidays) != level:
            continue
        weekday_stated = level == "simple" or (level == "moderate" and rng.random() < 0.5)
        wd_note = " (a %s)" % WEEKDAY_NAMES[d0.weekday()] if weekday_stated else ""
        rule = ("a due date moves to the next business day" if convention == "Following"
                else "a due date moves to the next business day, but backward to the previous business day if that would leave its month")
        body = ("The holidays near the due date are: %s. Under the %s convention (%s), to which date does %s%s roll? "
                "Weekends are not business days.") % (holiday_text(holidays), convention, rule, fmt_date(d0), wd_note)
        hol_set = set(holidays)
        forward = []
        cursor = d0
        while cursor.weekday() >= 5 or cursor in hol_set:
            if cursor.weekday() >= 5:
                forward.append("%s is a %s" % (fmt_date(cursor), WEEKDAY_NAMES[cursor.weekday()]))
            else:
                forward.append("%s is the holiday %s" % (fmt_date(cursor), holidays[cursor]))
            cursor += timedelta(days=1)
        target = cursor
        if weekday_stated:
            steps = ["%s is a %s." % (fmt_date(d0), WEEKDAY_NAMES[d0.weekday()])]
        else:
            steps = ["%s." % weekday_explanation(d0)]
        if forward:
            steps.append("Rolling forward: %s; %s is a %s and a business day." % (
                "; ".join(forward), fmt_date(target), WEEKDAY_NAMES[target.weekday()]))
        else:
            steps.append("%s is itself a business day (a %s, not a holiday), so it does not move." % (
                fmt_date(d0), WEEKDAY_NAMES[d0.weekday()]))
        if result < d0:
            backward = []
            cursor = d0
            while cursor.weekday() >= 5 or cursor in hol_set:
                if cursor.weekday() >= 5:
                    backward.append("%s is a %s" % (fmt_date(cursor), WEEKDAY_NAMES[cursor.weekday()]))
                else:
                    backward.append("%s is the holiday %s" % (fmt_date(cursor), holidays[cursor]))
                cursor -= timedelta(days=1)
            steps.append("%s is in %s, a later month than %s, so Modified Following rolls backward instead: %s; %s is a %s and a business day." % (
                fmt_date(target), month_name(target.month), month_name(d0.month), "; ".join(backward),
                fmt_date(result), WEEKDAY_NAMES[result.weekday()]))
        gold = fmt_date(result)
        steps.append("The answer is %s." % gold)
        return {
            "answer_type": "date",
            "gold": gold,
            "body": body,
            "steps": steps,
            "template": "roll_following" if convention == "Following" else "roll_modified_following",
            "entities": [convention, fmt_date(d0)] + sorted(holidays.values()),
            "params": {"date": fmt_date(d0), "convention": convention,
                       "holidays": sorted(fmt_date(h) for h in holidays)},
            "zones": [],
            "holidays": [fmt_date(h) for h in holidays],
            "names": sorted(holidays.values()),
            "date_atoms": [fmt_date(d0)] + [fmt_date(h) for h in holidays],
        }
    return None


# ---------------------------------------------------------------------------
# G3 epoch_conv: Unix seconds to UTC calendar time, and back (int or instant)
# ---------------------------------------------------------------------------

def g3_solver_a_to(dt):
    return int((dt.replace(tzinfo=UTC) - datetime(1970, 1, 1, tzinfo=UTC)).total_seconds())


def g3_solver_b_to(dt):
    return (dt.toordinal() - EPOCH_ORDINAL) * 86400 + dt.hour * 3600 + dt.minute * 60 + dt.second


def g3_solver_a_from(n):
    return datetime.fromtimestamp(n, tz=UTC).replace(tzinfo=None)


def g3_solver_b_from(n):
    days, rest = divmod(n, 86400)
    hour, rest = divmod(rest, 3600)
    minute, second = divmod(rest, 60)
    return datetime.combine(date.fromordinal(EPOCH_ORDINAL + days), time(hour, minute, second))


def build_epoch_conv(rng, ctx, split, level):
    window = YEAR_WINDOWS[split]
    leap_years = [year for year in range(window[0], window[1] + 1) if is_leap(year)]
    for _ in range(MAX_ATTEMPTS):
        direction = "to_epoch" if level == "simple" else rng.choice(("to_epoch", "from_epoch"))
        second, minute_step = (0, 15) if level == "simple" else (rng.randint(1, 59), 1)
        special = level == "challenging" and leap_years and rng.random() < 0.7
        if special:
            kind = rng.choice(("jan1", "dec31", "leap"))
            if kind == "jan1":
                d = date(rng.randint(window[0], window[1]), 1, rng.randint(1, 2))
            elif kind == "dec31":
                d = date(rng.randint(window[0], window[1]), 12, rng.randint(30, 31))
            else:
                d = rng.choice((date(rng.choice(leap_years), 2, 28), date(rng.choice(leap_years), 2, 29), date(rng.choice(leap_years), 3, 1)))
        else:
            d = sample_date(rng, window, pred=lambda x: (x.month, x.day) not in ((1, 1), (12, 31), (2, 28), (2, 29), (3, 1)))
            if d is None:
                continue
        hour = rng.choice((0, 23)) if level == "challenging" and rng.random() < 0.3 else rng.randint(0, 23)
        dt = datetime(d.year, d.month, d.day, hour, minute_step * rng.randint(0, 59 // minute_step), second)
        n = g3_solver_a_to(dt)
        n_b = g3_solver_b_to(dt)
        if n != n_b or g3_solver_a_from(n) != g3_solver_b_from(n) or g3_solver_a_from(n) != dt:
            raise GeneratorError("epoch_conv solvers disagree for %s" % fmt_instant(dt))
        leap_list = [year for year in range(1972, dt.year) if is_leap(year)]
        years = dt.year - 1970
        days_to_year = years * 365 + len(leap_list)
        day_of_year = (dt.date() - date(dt.year, 1, 1)).days
        if direction == "to_epoch":
            gold = str(n)
            body = "How many seconds are between the Unix epoch (1970-01-01T00:00:00Z) and %s?" % fmt_instant(dt)
            template = "to_epoch"
            steps = [
                "From 1970-01-01 to %d-01-01 there are %d years, of which %d are leap years (%s), so %d x 365 + %d = %d days." % (
                    dt.year, years, len(leap_list), ", ".join(str(y) for y in leap_list), years, len(leap_list), days_to_year),
                "From %d-01-01 to %s is %d more days, so %d days in total, which is %d x 86400 = %d seconds." % (
                    dt.year, fmt_date(dt.date()), day_of_year, days_to_year + day_of_year, days_to_year + day_of_year, (days_to_year + day_of_year) * 86400),
                "The time %02d:%02d:%02d adds %d x 3600 + %d x 60 + %d = %d seconds, giving %d." % (
                    dt.hour, dt.minute, dt.second, dt.hour, dt.minute, dt.second, dt.hour * 3600 + dt.minute * 60 + dt.second, n),
                "The answer is %d." % n,
            ]
        else:
            gold = fmt_instant(dt)
            body = "Which UTC instant is Unix time %d?" % n
            template = "from_epoch"
            steps = [
                "Divide %d by 86400: %d days and %d seconds." % (n, n // 86400, n % 86400),
                "Day %d after 1970-01-01 is %s (1970-01-01 plus %d days = %d years and %d days, counting %d leap days)." % (
                    n // 86400, fmt_date(dt.date()), n // 86400, years, day_of_year, len(leap_list)),
                "The remaining %d seconds are %d hours, %d minutes and %d seconds: %02d:%02d:%02d." % (
                    n % 86400, dt.hour, dt.minute, dt.second, dt.hour, dt.minute, dt.second),
                "The answer is %s." % gold,
            ]
        return {
            "answer_type": "int" if direction == "to_epoch" else "instant",
            "gold": gold,
            "body": body,
            "steps": steps,
            "template": template,
            "entities": [direction, fmt_instant(dt)],
            "params": {"instant": fmt_instant(dt)} if direction == "to_epoch" else {"unix_seconds": n},
            "zones": [],
            "holidays": [],
            "names": [],
            "date_atoms": [fmt_date(dt.date())],
        }
    return None


# ---------------------------------------------------------------------------
# G4 age_exact: age in whole months at a date for a birth date (int)
# ---------------------------------------------------------------------------

def g4_solver_a(birth, asof):
    months = (asof.year - birth.year) * 12 + (asof.month - birth.month)
    if asof.day < birth.day:
        months -= 1
    return months


def g4_solver_b(birth, asof):
    year, month = birth.year, birth.month
    steps = 0
    while (year, month) != (asof.year, asof.month):
        month += 1
        if month == 13:
            month = 1
            year += 1
        if birth.day > calendar.monthrange(year, month)[1]:
            raise GeneratorError("age_exact: the birth day does not exist in a stepped month")
        steps += 1
    if asof.day < birth.day:
        steps -= 1
    return steps


def build_age_exact(rng, ctx, split, level):
    window = YEAR_WINDOWS[split]
    for _ in range(MAX_ATTEMPTS):
        birth = date(rng.randint(window[0], window[1]), rng.randint(1, 12), rng.randint(1, 28))
        total = birth.year * 12 + (birth.month - 1) + rng.randint(1, 70)
        asof_year, asof_month = divmod(total, 12)
        asof_month += 1
        if asof_year > window[1]:
            continue
        asof = date(asof_year, asof_month, rng.randint(1, month_len(asof_year, asof_month)))
        gold = g4_solver_a(birth, asof)
        gold_b = g4_solver_b(birth, asof)
        if gold != gold_b:
            raise GeneratorError("age_exact solvers disagree for %s -> %s" % (fmt_date(birth), fmt_date(asof)))
        borrow = asof.day < birth.day
        leap_asof = (asof.month, asof.day) == (2, 29)
        boundary = (asof.month, asof.day) in ((1, 1), (12, 31))
        if level == "simple":
            ok = gold < 12 and not borrow and asof.year == birth.year
        elif level == "moderate":
            ok = (12 <= gold <= 36) or (borrow and gold <= 36)
        else:
            ok = (gold > 36 and borrow) or ((leap_asof or boundary) and borrow)
        if not ok:
            continue
        name = rng.choice(PERSON_NAMES[split])
        whole_months = (asof.year - birth.year) * 12 + (asof.month - birth.month)
        steps = [
            "%s was born on %s; whole months pass on day %d of each month." % (name, fmt_date(birth), birth.day),
            "From %04d-%02d to %04d-%02d is (%d - %d) x 12 + (%d - %d) = %d calendar months." % (
                birth.year, birth.month, asof.year, asof.month, asof.year, birth.year, asof.month, birth.month, whole_months),
        ]
        if borrow:
            steps.append("On %s the day is %d, before the birth day %d, so the last month is not complete: %d - 1 = %d." % (
                fmt_date(asof), asof.day, birth.day, whole_months, gold))
        else:
            steps.append("On %s the day is %d, on or after the birth day %d, so all %d months are complete." % (
                fmt_date(asof), asof.day, birth.day, gold))
        steps.append("The answer is %d." % gold)
        body = ("%s was born on %s. How old is %s in whole months on %s? A month counts as complete only once the "
                "day number of the month has reached the birth day number.") % (name, fmt_date(birth), name, fmt_date(asof))
        return {
            "answer_type": "int",
            "gold": str(gold),
            "body": body,
            "steps": steps,
            "template": "age_in_months",
            "entities": [name, fmt_date(birth), fmt_date(asof)],
            "params": {"birth_date": fmt_date(birth), "as_of": fmt_date(asof)},
            "zones": [],
            "holidays": [],
            "names": [name],
            "date_atoms": [fmt_date(birth), fmt_date(asof)],
        }
    return None


# ---------------------------------------------------------------------------
# Canary families (eval_canary only; no dates)
# ---------------------------------------------------------------------------

def c1_solver_a(kind, numbers):
    if kind == "inventory":
        a, b, c, d = numbers
        return a + b - c + d
    if kind == "bus":
        a, b, c, d, e = numbers
        return a + b - c + d - e
    if kind == "shop_change":
        k, p, pay = numbers
        return pay - k * p
    if kind == "travel_legs":
        a, b, c = numbers
        return a + b + (a - c)
    if kind == "tickets":
        a, p, b, q = numbers
        return a * p + b * q
    raise GeneratorError("unknown arith_word template %r" % kind)


def c1_solver_b(kind, numbers):
    if kind == "inventory":
        a, b, c, d = numbers
        deltas = (a, b, -c, d)
    elif kind == "bus":
        a, b, c, d, e = numbers
        deltas = (a, b, -c, d, -e)
    elif kind == "shop_change":
        k, p, pay = numbers
        deltas = (pay,) + (-p,) * k
    elif kind == "travel_legs":
        a, b, c = numbers
        deltas = (a, b, a, -c)
    elif kind == "tickets":
        a, p, b, q = numbers
        deltas = (p,) * a + (q,) * b
    else:
        raise GeneratorError("unknown arith_word template %r" % kind)
    total = 0
    for delta in deltas:
        total += delta
    return total


def build_arith_word(rng, ctx, split, level):
    big = level == "challenging"
    if level == "simple":
        kind = rng.choice(("inventory", "bus"))
    elif level == "moderate":
        kind = rng.choice(("shop_change", "travel_legs", "inventory"))
    else:
        kind = rng.choice(("tickets", "shop_change", "travel_legs"))
    for _ in range(50):
        name = rng.choice(PERSON_NAMES[split]) if kind == "shop_change" else None
        if kind == "inventory":
            a = rng.randint(10, 200) if not big else rng.randint(500, 5000)
            b = rng.randint(1, 80) if not big else rng.randint(100, 900)
            c = rng.randint(1, a + b - 1)
            d = rng.randint(1, 60) if level != "simple" else 0
            numbers = (a, b, c, d)
            extra = " A second delivery adds %d boxes." % d if d else ""
            body = ("A warehouse holds %d boxes. A delivery adds %d boxes and then %d boxes are shipped out.%s "
                    "How many boxes are in the warehouse now?") % (a, b, c, extra)
            steps = ["Start: %d boxes." % a, "After the delivery of %d: %d + %d = %d." % (b, a, b, a + b),
                     "After shipping %d: %d - %d = %d." % (c, a + b, c, a + b - c)]
            if d:
                steps.append("After the second delivery of %d: %d + %d = %d." % (d, a + b - c, d, a + b - c + d))
            entities = ["%d,%d,%d,%d" % numbers]
            params = {"template": "inventory", "start": a, "delivery": b, "shipped": c, "second_delivery": d}
        elif kind == "bus":
            a = rng.randint(5, 40)
            b, c = rng.randint(1, 30), rng.randint(1, 30)
            d, e = (rng.randint(1, 25), rng.randint(1, 25)) if level != "simple" else (0, 0)
            numbers = (a, b, c, d, e)
            extra = " At the second stop %d passengers board and %d get off." % (d, e) if level != "simple" else ""
            body = ("A bus leaves the depot with %d passengers. At the first stop %d passengers board and %d get off.%s "
                    "How many passengers are on the bus?") % (a, b, c, extra)
            steps = ["Start: %d passengers." % a, "After the first stop: %d + %d - %d = %d." % (a, b, c, a + b - c)]
            if level != "simple":
                steps.append("After the second stop: %d + %d - %d = %d." % (a + b - c, d, e, a + b - c + d - e))
            entities = ["%d,%d,%d,%d,%d" % numbers]
            params = {"template": "bus", "start": a, "board_first_stop": b, "alight_first_stop": c,
                      "board_second_stop": d, "alight_second_stop": e}
        elif kind == "shop_change":
            k = rng.randint(2, 9)
            p = rng.randint(3, 60) if not big else rng.randint(100, 900)
            change = rng.randint(1, 19) * 5 if not big else rng.randint(1, 90) * 100
            pay = k * p + change
            numbers = (k, p, pay)
            body = ("%s buys %d notebooks at %d credits each and pays with a note worth %d credits. "
                    "How many credits of change does %s receive?") % (name, k, p, pay, name)
            steps = ["The notebooks cost %d x %d = %d credits." % (k, p, k * p),
                     "Change: %d - %d = %d credits." % (pay, k * p, pay - k * p)]
            entities = [name, "%d,%d,%d" % numbers]
            params = {"template": "shop_change", "name": name, "count": k, "price": p, "paid": pay}
        elif kind == "travel_legs":
            a = rng.randint(20, 400) if not big else rng.randint(500, 3000)
            b = rng.randint(20, 400) if not big else rng.randint(500, 3000)
            c = rng.randint(1, a - 1)
            numbers = (a, b, c)
            body = ("A courier drives %d km on Monday and %d km on Tuesday. On Wednesday the courier drives %d km less than on Monday. "
                    "How many km does the courier drive in total?") % (a, b, c)
            steps = ["Monday: %d km, Tuesday: %d km." % (a, b),
                     "Wednesday: %d - %d = %d km." % (a, c, a - c),
                     "Total: %d + %d + %d = %d km." % (a, b, a - c, a + b + a - c)]
            entities = ["%d,%d,%d" % numbers]
            params = {"template": "travel_legs", "monday_km": a, "tuesday_km": b, "wednesday_less_km": c}
        else:
            a, p, b, q = rng.randint(10, 120), rng.randint(5, 50), rng.randint(5, 80), rng.randint(2, 25)
            if big:
                a, p, b, q = rng.randint(50, 400), rng.randint(100, 900), rng.randint(20, 200), rng.randint(50, 500)
            numbers = (a, p, b, q)
            body = ("A cinema sells %d adult tickets at %d credits each and %d child tickets at %d credits each. "
                    "How many credits does the cinema take in?") % (a, p, b, q)
            steps = ["Adult tickets: %d x %d = %d credits." % (a, p, a * p),
                     "Child tickets: %d x %d = %d credits." % (b, q, b * q),
                     "Total: %d + %d = %d credits." % (a * p, b * q, a * p + b * q)]
            entities = ["%d,%d,%d,%d" % numbers]
            params = {"template": "tickets", "adult_tickets": a, "adult_price": p, "child_tickets": b, "child_price": q}
        gold = c1_solver_a(kind, numbers)
        if gold != c1_solver_b(kind, numbers):
            raise GeneratorError("arith_word solvers disagree for %s %s" % (kind, numbers))
        steps.append("The answer is %d." % gold)
        return {
            "answer_type": "int",
            "gold": str(gold),
            "body": body,
            "steps": steps,
            "template": kind,
            "entities": entities,
            "params": params,
            "zones": [],
            "holidays": [],
            "names": [name] if name else [],
            "date_atoms": [],
        }
    return None


def dec_text(tenths):
    return "%d.%d" % (tenths // 10, tenths % 10)


def c2_solver_a(kind, numbers, factor):
    if kind == "round_int":
        return ((2 * numbers[0] + factor) // (2 * factor)) * factor
    value = Fraction(sum(numbers), 10) if kind == "round_sum" else Fraction(numbers[0] * numbers[1], 100)
    return (2 * value.numerator + value.denominator) // (2 * value.denominator)


def c2_solver_b(kind, numbers, factor):
    if kind == "round_int":
        # Decimal(10) means one decimal place; the nearest ten is the exponent 1E+1.
        return int(Decimal(numbers[0]).quantize(Decimal(1).scaleb(len(str(factor)) - 1), rounding=ROUND_HALF_UP))
    if kind == "round_sum":
        value = sum(Decimal(t) / Decimal(10) for t in numbers)
    else:
        value = Decimal(numbers[0]) * Decimal(numbers[1]) / Decimal(100)
    return int(value.quantize(Decimal(1), rounding=ROUND_HALF_UP))


def build_round_format(rng, ctx, split, level):
    if level == "simple":
        kind = rng.choice(("round_int", "round_sum"))
    else:
        kind = rng.choice(("round_sum", "round_product", "round_int"))
    for _ in range(50):
        half = level == "challenging" and rng.random() < 0.6
        if kind == "round_int":
            factor = {"simple": 10, "moderate": rng.choice((100, 1000)), "challenging": rng.choice((10, 100, 1000))}[level]
            if half:
                n = factor * rng.randint(1, 900) + factor // 2
            else:
                n = factor * rng.randint(1, 99) + rng.randint(1, factor - 1)
            numbers = (n,)
            unit = {10: "ten", 100: "hundred", 1000: "thousand"}[factor]
            params = {"template": "round_int", "value": n, "nearest": factor, "halves_round": "up"}
            body = "Round %d to the nearest %s. Halves round up." % (n, unit)
            lower = (n // factor) * factor
            steps = ["%d lies between %d and %d." % (n, lower, lower + factor),
                     "The distance down is %d and the distance up is %d, so it rounds to %d%s." % (
                         n - lower, lower + factor - n, ((2 * n + factor) // (2 * factor)) * factor,
                         " (a half rounds up)" if n - lower == lower + factor - n else "")]
        elif kind == "round_sum":
            if half:
                numbers = (rng.randint(1, 150) * 10 + 5,) + tuple(rng.randint(1, 200) * 10 for _ in range(rng.randint(1, 2)))
            else:
                numbers = tuple(rng.randint(6, 1500) for _ in range(2 if level == "simple" else 3))
            total_tenths = sum(numbers)
            params = {"template": "round_sum", "addends_in_tenths": list(numbers), "halves_round": "up"}
            lower = total_tenths // 10
            body = "What is %s rounded to the nearest integer? Halves round up." % " + ".join(dec_text(t) for t in numbers)
            steps = ["The exact sum is %s = %s." % (" + ".join(dec_text(t) for t in numbers), dec_text(total_tenths)),
                     "%s lies between %d and %d; the distance up is %d tenth(s) and the distance down is %d tenth(s), so it rounds to %d%s." % (
                         dec_text(total_tenths), lower, lower + 1, (lower + 1) * 10 - total_tenths, total_tenths - lower * 10,
                         (2 * total_tenths + 10) // 20, " (a half rounds up)" if total_tenths % 10 == 5 else "")]
            factor = 1
        else:
            if half:
                numbers = (rng.randint(1, 180) * 10 + 5, rng.choice((1, 3, 5, 7, 9)) * 10)
            else:
                top = 95 if level != "challenging" else 900
                numbers = (rng.randint(11, top * 10 + 9), rng.randint(11, top * 10 + 9))
            product_tenths = numbers[0] * numbers[1]
            params = {"template": "round_product", "factors_in_tenths": list(numbers), "halves_round": "up"}
            lower = product_tenths // 100
            body = "What is %s times %s rounded to the nearest integer? Halves round up." % (
                dec_text(numbers[0]), dec_text(numbers[1]))
            steps = ["The exact product is %s x %s = %d hundredths, that is %s." % (
                dec_text(numbers[0]), dec_text(numbers[1]), product_tenths, "%d.%02d" % (lower, product_tenths % 100)),
                     "%s lies between %d and %d; the distance up is %d hundredth(s) and the distance down is %d hundredth(s), so it rounds to %d%s." % (
                         "%d.%02d" % (lower, product_tenths % 100), lower, lower + 1, (lower + 1) * 100 - product_tenths,
                         product_tenths - lower * 100, (2 * product_tenths + 100) // 200,
                         " (a half rounds up)" if product_tenths % 100 == 50 else "")]
            factor = 1
        gold = c2_solver_a(kind, numbers, factor)
        if gold != c2_solver_b(kind, numbers, factor):
            raise GeneratorError("round_format solvers disagree for %s %s" % (kind, numbers))
        steps.append("The answer is %d." % gold)
        return {
            "answer_type": "int",
            "gold": str(gold),
            "body": body,
            "steps": steps,
            "template": kind,
            "entities": [kind, ",".join(str(t) for t in numbers), str(factor)],
            "params": params,
            "zones": [],
            "holidays": [],
            "names": [],
            "date_atoms": [],
        }
    return None


def c3_solver_a(direction, pair, numbers):
    _, _, factor = pair
    if direction == "to_small":
        return numbers[0] * factor
    if direction == "to_big":
        quotient, remainder = divmod(numbers[0], factor)
        if remainder:
            raise GeneratorError("unit_convert: non-exact division")
        return quotient
    second = 60 if pair == C3_PAIRS[4] else 1
    return numbers[0] * factor + numbers[1] * second


def c3_solver_b(direction, pair, numbers):
    _, _, factor = pair
    if direction == "to_small":
        return sum(factor for _ in range(numbers[0]))
    if direction == "to_big":
        quotient = 0
        remaining = numbers[0]
        while remaining >= factor:
            remaining -= factor
            quotient += 1
        if remaining:
            raise GeneratorError("unit_convert: non-exact division")
        return quotient
    second = 60 if pair == C3_PAIRS[4] else 1
    return sum(factor for _ in range(numbers[0])) + sum(second for _ in range(numbers[1]))


def unit_singular(name):
    return {"KiB": "KiB", "MiB": "MiB", "bytes": "byte"}.get(name, name[:-1])


def build_unit_convert(rng, ctx, split, level):
    for _ in range(50):
        if level == "simple":
            direction = "to_small"
            pair = C3_PAIRS[rng.choice((0, 1, 4))]
            numbers = (rng.randint(2, 50),)
        elif level == "moderate":
            direction = rng.choice(("to_small", "to_big"))
            if direction == "to_small":
                pair = C3_PAIRS[rng.choice((2, 3))]
                numbers = (rng.randint(2, 50),)
            else:
                pair = C3_PAIRS[rng.choice((0, 1, 4))]
                numbers = (rng.randint(2, 50) * pair[2],)
        else:
            direction = rng.choice(("two_step", "to_big"))
            if direction == "to_big":
                pair = C3_PAIRS[rng.choice((2, 3))]
                numbers = (rng.randint(50, 900) * pair[2],)
            else:
                pair = C3_PAIRS[rng.choice((4, 2, 1))]
                numbers = (rng.randint(1, 48), rng.randint(0, 59) if pair == C3_PAIRS[4] else rng.randint(1, 900))
        big, small, factor = pair
        if direction == "to_small":
            params = {"template": "to_small", "value": numbers[0], "from_unit": big, "to_unit": small, "units_per": factor}
        elif direction == "to_big":
            params = {"template": "to_big", "value": numbers[0], "from_unit": small, "to_unit": big, "units_per": factor}
        else:
            extra_unit, extra_factor = {C3_PAIRS[4]: ("minutes", 60), C3_PAIRS[2]: ("bytes", 1), C3_PAIRS[1]: ("grams", 1)}[pair]
            params = {"template": "two_step", "value": numbers[0], "from_unit": big, "to_unit": small, "units_per": factor,
                      "extra_value": numbers[1], "extra_unit": extra_unit, "extra_units_per": extra_factor}
        if direction == "to_small":
            body = "How many %s are in %d %s?" % (small, numbers[0], big)
            steps = ["1 %s is %d %s." % (unit_singular(big), factor, small),
                     "%d %s is %d x %d = %d %s." % (numbers[0], big, numbers[0], factor, numbers[0] * factor, small)]
        elif direction == "to_big":
            body = "How many %s are in %d %s?" % (big, numbers[0], small)
            steps = ["1 %s is %d %s." % (unit_singular(big), factor, small),
                     "%d %s divided by %d is %d %s." % (numbers[0], small, factor, numbers[0] // factor, big)]
        elif pair == C3_PAIRS[4]:
            body = "How many seconds are in %d hours and %d minutes?" % numbers
            steps = ["1 hour is 3600 seconds and 1 minute is 60 seconds.",
                     "%d x 3600 + %d x 60 = %d + %d = %d seconds." % (
                         numbers[0], numbers[1], numbers[0] * 3600, numbers[1] * 60, numbers[0] * 3600 + numbers[1] * 60)]
        elif pair == C3_PAIRS[2]:
            body = "How many bytes are in %d KiB and %d bytes?" % numbers
            steps = ["1 KiB is 1024 bytes.",
                     "%d x 1024 + %d = %d + %d = %d bytes." % (
                         numbers[0], numbers[1], numbers[0] * 1024, numbers[1], numbers[0] * 1024 + numbers[1])]
        else:
            body = "How many grams are in %d kilograms and %d grams?" % numbers
            steps = ["1 kilogram is 1000 grams.",
                     "%d x 1000 + %d = %d + %d = %d grams." % (
                         numbers[0], numbers[1], numbers[0] * 1000, numbers[1], numbers[0] * 1000 + numbers[1])]
        gold = c3_solver_a(direction, pair, numbers)
        if gold != c3_solver_b(direction, pair, numbers):
            raise GeneratorError("unit_convert solvers disagree for %s %s %s" % (direction, pair, numbers))
        steps.append("The answer is %d." % gold)
        return {
            "answer_type": "int",
            "gold": str(gold),
            "body": body,
            "steps": steps,
            "template": direction,
            "entities": [direction, big, small, ",".join(str(n) for n in numbers)],
            "params": params,
            "zones": [],
            "holidays": [],
            "names": [],
            "date_atoms": [],
        }
    return None


def c4_solver_a(kind, values, k):
    ordered = sorted(values)
    if kind == "kth_smallest":
        return ordered[k - 1]
    if kind == "kth_largest":
        return ordered[-k]
    return ordered[-1] + ordered[-2]


def c4_solver_b(kind, values, k):
    if kind == "kth_smallest":
        for candidate in set(values):
            if sum(1 for v in values if v < candidate) < k <= sum(1 for v in values if v <= candidate):
                return candidate
    if kind == "kth_largest":
        for candidate in set(values):
            if sum(1 for v in values if v > candidate) < k <= sum(1 for v in values if v >= candidate):
                return candidate
    largest = max(values)
    rest = list(values)
    rest.remove(largest)
    return largest + max(rest)


def build_select_list(rng, ctx, split, level):
    if level == "simple":
        kind = rng.choice(("kth_smallest", "sum_two_largest"))
    else:
        kind = rng.choice(("kth_smallest", "kth_largest", "sum_two_largest"))
    for _ in range(50):
        count = {"simple": 5, "moderate": 7, "challenging": 9}[level]
        top = {"simple": 99, "moderate": 999, "challenging": 9999}[level]
        duplicates = level != "simple" and rng.random() < 0.5
        if duplicates:
            values = [rng.randint(0, top) for _ in range(count - 1)]
            values.append(rng.choice(values))
        else:
            values = pick_distinct(rng, range(0, top + 1), count)
        k = rng.randint(1, 3) if level == "simple" else rng.randint(2, count - 2)
        gold = c4_solver_a(kind, values, k)
        if gold != c4_solver_b(kind, values, k):
            raise GeneratorError("select_list solvers disagree for %s %s k=%d" % (kind, values, k))
        listing = "[%s]" % ", ".join(str(v) for v in values)
        ordered = sorted(values)
        dup_note = " (count repeated values separately)" if duplicates else ""
        if kind == "kth_smallest":
            body = "From the list %s, what is the %s smallest number%s?" % (listing, ordinal_word(k), dup_note)
            steps = ["Sorted, the list is [%s]." % ", ".join(str(v) for v in ordered),
                     "The %s smallest number is %d." % (ordinal_word(k), gold)]
        elif kind == "kth_largest":
            body = "From the list %s, what is the %s largest number%s?" % (listing, ordinal_word(k), dup_note)
            steps = ["Sorted from largest to smallest, the list is [%s]." % ", ".join(str(v) for v in sorted(values, reverse=True)),
                     "The %s largest number is %d." % (ordinal_word(k), gold)]
        else:
            body = "From the list %s, what is the sum of the two largest numbers?" % listing
            steps = ["The two largest numbers are %d and %d." % (ordered[-1], ordered[-2]),
                     "%d + %d = %d." % (ordered[-1], ordered[-2], gold)]
        steps.append("The answer is %d." % gold)
        params = {"template": kind, "values": list(values)}
        if kind != "sum_two_largest":
            params["k"] = k
        return {
            "answer_type": "int",
            "gold": str(gold),
            "body": body,
            "steps": steps,
            "template": kind,
            "entities": [kind, ",".join(str(v) for v in values), "k=%d" % k],
            "params": params,
            "zones": [],
            "holidays": [],
            "names": [],
            "date_atoms": [],
        }
    return None


BUILDERS = {
    "duration_arith": build_duration_arith,
    "business_days": build_business_days,
    "tz_convert": build_tz_convert,
    "weekday_nth": build_weekday_nth,
    "iso_week": build_iso_week,
    "elapsed": build_elapsed,
    "recurrence": build_recurrence,
    "meeting_slot": build_meeting_slot,
    "day_count_conv": build_day_count_conv,
    "roll_conv": build_roll_conv,
    "epoch_conv": build_epoch_conv,
    "age_exact": build_age_exact,
    "arith_word": build_arith_word,
    "round_format": build_round_format,
    "unit_convert": build_unit_convert,
    "select_list": build_select_list,
}


# ---------------------------------------------------------------------------
# Item assembly, split generation, proofs and outputs
# ---------------------------------------------------------------------------

def item_key(item):
    return tuple(json.dumps(part, sort_keys=True) for part in item["uniqueness_key"])


def token_key(word):
    return re.sub(r"[^a-z0-9/'+-]", "", word.lower())


def anchor_tokens(candidate, split):
    """Tokens that cannot occur in another split's question of the same family."""
    anchors = {token_key(atom) for atom in candidate["date_atoms"]}
    anchors.update(token_key(zone) for zone in candidate["zones"])
    for name in candidate["names"]:
        anchors.add(token_key(name))
        if " " not in name:
            anchors.add(token_key(name + "'s"))
    anchors.update(token_key(extra) for extra in candidate.get("extra_anchors", ()))
    if split in SPLIT_LETTER:
        anchors.add(SPLIT_LETTER[split].lower())
    anchors.discard("")
    return anchors


def unanchored_windows(body, anchors, n=8):
    words = [token_key(word) for word in body.split()]
    return [body.split()[i:i + n] for i in range(len(words) - n + 1) if not (set(words[i:i + n]) & anchors)]


def is_plain(value):
    """A string or an integer (never a bool), or a list of those: values a third solver reads without parsing."""
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, str)):
        return True
    return isinstance(value, list) and all(isinstance(v, (int, str)) and not isinstance(v, bool) for v in value)


def finalize_item(ctx, split, family, level, item_id, candidate):
    answer_type = candidate["answer_type"]
    gold = str(candidate["gold"])
    question = candidate["body"] + INSTRUCTIONS[answer_type]
    reasoning = "\n".join("Step %d: %s" % (index, step) for index, step in enumerate(candidate["steps"], 1))
    item = {"item_id": item_id, "split": split, "family": family, "level": level,
            "answer_type": answer_type, "gold": gold}
    if answer_type == "enum":
        item["enum"] = list(candidate["enum"])
    params = candidate["params"]
    if not isinstance(params, dict) or not params or not all(isinstance(k, str) and is_plain(v) for k, v in params.items()):
        raise GeneratorError("the params of %s are not plain values" % item_id)
    item["params"] = dict(params)
    item["question"] = question
    item["reasoning"] = reasoning
    item["uniqueness_key"] = [family, candidate["template"], sorted(set(candidate["entities"])), sorted(set(candidate["date_atoms"]))]
    item["zones"] = sorted(set(candidate["zones"]))
    item["holidays"] = sorted(set(candidate["holidays"]))
    item["names"] = sorted(set(candidate["names"]))
    item["date_atoms"] = sorted(set(candidate["date_atoms"]))
    if len(candidate["steps"]) < 2:
        raise GeneratorError("item %s has fewer than two reasoning steps" % item_id)
    if verify("<|channel>thought\n%s\n<channel|>ANSWER: %s" % (reasoning, gold), item) != 1:
        raise GeneratorError("the gold of %s does not verify on its own derivation: %s" % (item_id, gold))
    wrong = wrong_text(answer_type, gold, item.get("enum"))
    if verify("<|channel>thought\n...\n<channel|>ANSWER: %s" % wrong, item) != 0:
        raise GeneratorError("a wrong value verifies for %s" % item_id)
    if family in SEEN_FAMILIES:
        gaps = unanchored_windows(candidate["body"], anchor_tokens(candidate, split))
        if gaps:
            raise GeneratorError("template window without a split-unique token in %s: %r" % (family, " ".join(gaps[0])))
    key = item_key(item)
    normalized = normalize_text(question)
    ngrams = body_ngrams(candidate["body"])
    if key in ctx.used_keys[split] or normalized in ctx.used_questions[split]:
        return None
    for other in SPLITS:
        if other != split and ngrams & ctx.used_ngrams[other]:
            return None
    ctx.used_keys[split].add(key)
    ctx.used_questions[split].add(normalized)
    ctx.used_ngrams[split].update(ngrams)
    return item


def make_item(ctx, split, family, level, index):
    """The item for (split, family, level, index); every random draw derives from its own seed."""
    rng = random.Random(seed_int("%d|%s|%s|%s|%d" % (ctx.seed, split, family, level, index)))
    item_id = "%s-%s-%s-%05d" % (split, family, level, index)
    builder = BUILDERS[family]
    for _ in range(MAX_ATTEMPTS):
        ctx.index = index
        candidate = builder(rng, ctx, split, level)
        if candidate is None:
            continue
        item = finalize_item(ctx, split, family, level, item_id, candidate)
        if item is not None:
            return item
    raise GeneratorError("could not build a unique item for %s after %d attempts" % (item_id, MAX_ATTEMPTS))


def build_split(ctx, split):
    counts = level_counts(split, ctx.scale)
    items = []
    skipped = []
    for family in SPLIT_FAMILIES[split]:
        if family in ZONE_FAMILIES and not ctx.have_tz:
            skipped.append(family)
            continue
        for level in LEVELS:
            for index in range(counts[level]):
                items.append(make_item(ctx, split, family, level, index))
    items.sort(key=lambda item: item["item_id"])
    return items, skipped


def dumps_line(item):
    return json.dumps(item, ensure_ascii=False, separators=(",", ":"))


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def count_by(items, key):
    counts = {}
    for item in items:
        counts[item[key]] = counts.get(item[key], 0) + 1
    return {name: counts[name] for name in sorted(counts)}


def split_summary(split, items, data, skipped):
    family_level = {}
    family_types = {}
    for item in items:
        family_level.setdefault(item["family"], {})
        family_level[item["family"]][item["level"]] = family_level[item["family"]].get(item["level"], 0) + 1
        family_types.setdefault(item["family"], {})
        family_types[item["family"]][item["answer_type"]] = family_types[item["family"]].get(item["answer_type"], 0) + 1
    return {
        "file": "%s.jsonl" % split,
        "rows": len(items),
        "sha256": sha256_bytes(data),
        "bytes": len(data),
        "solver_agreement": {"rows": len(items), "agreed": len(items)},
        "skipped_families": skipped,
        "family_counts": count_by(items, "family"),
        "level_counts": count_by(items, "level"),
        "answer_type_counts": count_by(items, "answer_type"),
        "family_level_counts": family_level,
        "family_answer_types": family_types,
    }


PROOF_FIELDS = ("uniqueness_keys", "normalized_questions", "question_8grams", "zones",
                "holiday_dates", "date_atoms", "names")
# The two date-answer variants whose whole eight-word question ends in a bare year.
DATE_ANSWER_TEMPLATES = ("nth_weekday", "monday_of_week")
NGRAM_DEFINITION = (
    "question_8grams gate: the question without its fixed instruction sentence, lower-cased, whitespace-delimited "
    "words, dates kept whole (2001-03-14 is one word); the intersection of two splits' sets of 8-word windows must be "
    "empty. Why it is empty, checked by window_audit on the written data: under that tokenization every 8-word window "
    "of a seen-family question, other than the whole-question window of the two date-answer variants nth_weekday and "
    "monday_of_week, holds a date, a zone, a person name or the split letter of a holiday name that occurs in no other "
    "split's question. Those two variants are exactly eight words and end in a bare year, which sft_train and "
    "bon_prompts share; their window is the whole question, which fixes a result date, and a date belongs to one split "
    "only (disjoint year windows; even days in sft_train, odd days in bon_prompts), so that window cannot occur in two "
    "splits. The OOD and canary families occur in one split only. reported_similarity is information, not a gate: "
    "re.findall(r\"\\w+\") on the same question text, so 2001-03-14 splits into 2001, 03 and 14; under it splits do "
    "share template phrases (for example 'closes on weekends and these holidays 2001 03')."
)


def question_body(item):
    """The question without its fixed instruction sentence (kept whole when the suffix is absent)."""
    question = item["question"]
    suffix = INSTRUCTIONS[item["answer_type"]]
    return question[: len(question) - len(suffix)] if question.endswith(suffix) else question


def regex_words(body):
    """The information-only tokenization: re.findall(r\"\\w+\") on the lower-cased question body."""
    return re.findall(r"\w+", body.lower())


def split_feature_sets(items):
    ngrams = set()
    for item in items:
        ngrams |= body_ngrams(question_body(item))
    return {
        "uniqueness_keys": {item_key(item) for item in items},
        "normalized_questions": {normalize_text(item["question"]) for item in items},
        "question_8grams": ngrams,
        "zones": {zone for item in items for zone in item["zones"]},
        "holiday_dates": {holiday for item in items for holiday in item["holidays"]},
        "date_atoms": {atom for item in items for atom in item["date_atoms"]},
        "names": {name for item in items for name in item["names"]},
    }


def window_audit(splits_items):
    """Check what NGRAM_DEFINITION states about exclusive tokens; return the counts found, per split.

    Every 8-word window of a seen-family question must hold an anchor token (a date atom, a zone, a person name or
    the split letter) that no other split's question holds, with one allowed exception: the whole eight-word question
    of nth_weekday or monday_of_week, whose result date fixes the split. Anything else raises.
    """
    held = {split: set() for split in SPLITS}
    for split in SPLITS:
        for item in splits_items[split]:
            held[split].update(token_key(word) for word in question_body(item).lower().split())
    counts = {}
    for split in SPLITS:
        others = set()
        for other in SPLITS:
            if other != split:
                others |= held[other]
        entry = {"seen_family_questions": 0, "eight_word_windows": 0, "windows_with_exclusive_token": 0,
                 "whole_question_date_windows": 0}
        for item in splits_items[split]:
            if item["family"] not in SEEN_FAMILIES:
                continue
            entry["seen_family_questions"] += 1
            words = [token_key(word) for word in question_body(item).lower().split()]
            anchors = anchor_tokens(item, split)
            for index in range(len(words) - 7):
                window = words[index:index + 8]
                entry["eight_word_windows"] += 1
                if any(word in anchors and word not in others for word in window):
                    entry["windows_with_exclusive_token"] += 1
                    continue
                gold_date = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", str(item["gold"])) if item["answer_type"] == "date" else None
                by_rule = (index == 0 and len(words) == 8 and item["uniqueness_key"][1] in DATE_ANSWER_TEMPLATES
                           and gold_date is not None and re.fullmatch(r"\d{4}", words[-1]) is not None
                           and in_window(date(int(gold_date.group(1)), int(gold_date.group(2)), int(gold_date.group(3))), YEAR_WINDOWS[split])
                           and parity_ok((date(int(gold_date.group(1)), int(gold_date.group(2)), int(gold_date.group(3))),), DAY_PARITY.get(split)))
                if not by_rule:
                    raise GeneratorError("an 8-word window without a token exclusive to %s in %s: %r" % (
                        split, item["item_id"], " ".join(window)))
                entry["whole_question_date_windows"] += 1
        counts[split] = entry
    return counts


def regex_features(splits_items):
    """Per split, over regex_words tokens: per-item set bitmasks (one shared vocabulary) and the split's sets."""
    vocabulary = {}
    features = {}
    for split in SPLITS:
        rows = []
        for item in splits_items[split]:
            words = regex_words(question_body(item))
            grams = {tuple(words[i:i + 8]) for i in range(len(words) - 7)}
            word_mask = gram_mask = 0
            for token in frozenset(words):
                word_mask |= 1 << vocabulary.setdefault(("word", token), len(vocabulary))
            for gram in grams:
                gram_mask |= 1 << vocabulary.setdefault(("gram", gram), len(vocabulary))
            rows.append((item["item_id"], word_mask, len(set(words)), gram_mask, len(grams), tuple(words)))
        features[split] = rows
    return features


def reported_similarity(splits_items):
    """Information only, per pair of splits, over re.findall(r\"\\w+\") tokens of the question body: the largest
    Jaccard similarity of two questions' word sets and of their 8-gram sets (each with the two item ids, the first
    pair in file order at the maximum; a pair with an empty 8-gram set is not scored), and how many 8-word windows,
    words and whole questions the two splits share."""
    features = regex_features(splits_items)
    out = {}
    for i, first in enumerate(SPLITS):
        for second in SPLITS[i + 1:]:
            best_words = (-1.0, None, None)
            best_grams = (-1.0, None, None)
            for id_a, word_a, size_a, gram_a, count_a, _ in features[first]:
                for id_b, word_b, size_b, gram_b, count_b, _ in features[second]:
                    if size_a and size_b:
                        common = (word_a & word_b).bit_count()
                        score = common / (size_a + size_b - common)
                        if score > best_words[0]:
                            best_words = (score, id_a, id_b)
                    if count_a and count_b:
                        common = (gram_a & gram_b).bit_count()
                        score = common / (count_a + count_b - common)
                        if score > best_grams[0]:
                            best_grams = (score, id_a, id_b)
            words_a = {word for row in features[first] for word in row[5]}
            words_b = {word for row in features[second] for word in row[5]}
            grams_a = {row[5][i:i + 8] for row in features[first] for i in range(len(row[5]) - 7)}
            grams_b = {row[5][i:i + 8] for row in features[second] for i in range(len(row[5]) - 7)}
            out[(first, second)] = {
                "max_word_jaccard": best_words[0] if best_words[0] >= 0 else None,
                "max_word_jaccard_items": list(best_words[1:]) if best_words[0] >= 0 else None,
                "max_8gram_jaccard": best_grams[0] if best_grams[0] >= 0 else None,
                "max_8gram_jaccard_items": list(best_grams[1:]) if best_grams[0] >= 0 else None,
                "shared_8gram_windows": len(grams_a & grams_b),
                "shared_words": len(words_a & words_b),
                "shared_whole_questions": len({row[5] for row in features[first]} & {row[5] for row in features[second]}),
            }
    return out


def compute_overlap_proof(splits_items):
    features = {split: split_feature_sets(items) for split, items in splits_items.items()}
    similarity = reported_similarity(splits_items)
    pairs = []
    for i, first in enumerate(SPLITS):
        for second in SPLITS[i + 1:]:
            entry = {"a": first, "b": second}
            for field in PROOF_FIELDS:
                entry[field] = len(features[first][field] & features[second][field])
            entry["reported_similarity"] = similarity[(first, second)]
            pairs.append(entry)
    duplicates = {}
    for split in SPLITS:
        keys = [item_key(item) for item in splits_items[split]]
        duplicates[split] = len(keys) - len(set(keys))
    all_zero = all(entry[field] == 0 for entry in pairs for field in PROOF_FIELDS) \
        and all(value == 0 for value in duplicates.values())
    # The largest similarity between any training split and eval_ood, named beside the train-to-seen figure: the lead's
    # work order of Dec 8, 23:34 CT, deliverable 4. Information, not a gate.
    ood = {"value": None, "train_split": None, "eval_ood_items": None}
    for (a, b), sim in similarity.items():
        if a != "eval_ood" and b != "eval_ood":
            continue
        train = b if a == "eval_ood" else a
        v = sim["max_word_jaccard"]
        if v is not None and (ood["value"] is None or v > ood["value"]):
            ood = {"value": v, "train_split": train, "eval_ood_items": sim["max_word_jaccard_items"]}
    return {
        "task": TASK,
        "splits": list(SPLITS),
        "fields": list(PROOF_FIELDS),
        "max_train_to_eval_ood": ood,
        "ngram_definition": NGRAM_DEFINITION,
        "pair_count": len(pairs),
        "pairs": pairs,
        "in_split_duplicate_keys": duplicates,
        "window_audit": window_audit(splits_items),
        "all_zero": all_zero,
    }


def generate(out_dir, scale="full", seed=20260401):
    """Build every split, prove zero overlap, then write all files. Returns the manifest."""
    have_tz = have_tz_database()
    ctx = Context(seed, scale, have_tz)
    splits_items = {}
    splits_skipped = {}
    for split in SPLITS:
        items, skipped = build_split(ctx, split)
        splits_items[split] = items
        splits_skipped[split] = skipped
    proof = compute_overlap_proof(splits_items)
    if not proof["all_zero"]:
        raise GeneratorError("overlap proof failed: %s" % json.dumps(proof["pairs"]))
    os.makedirs(out_dir, exist_ok=True)
    files = {}
    for split in SPLITS:
        data = ("".join(dumps_line(item) + "\n" for item in splits_items[split])).encode("utf-8")
        with open(os.path.join(out_dir, "%s.jsonl" % split), "wb") as handle:
            handle.write(data)
        files[split] = data
    version, raw_line = tzdata_version()
    with open(os.path.abspath(__file__), "rb") as handle:
        generator_sha = sha256_bytes(handle.read())
    verifier_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calendar_exact.py")
    try:
        with open(verifier_path, "rb") as handle:
            verifier_sha = sha256_bytes(handle.read())
    except OSError:
        verifier_sha = "unknown"
    skipped_all = []
    for split in SPLITS:
        for family in splits_skipped[split]:
            if family not in skipped_all:
                skipped_all.append(family)
    manifest = {
        "task": TASK,
        "generator_file": "generate_data.py",
        "generator_sha256": generator_sha,
        "verifier_file": "calendar_exact.py",
        "verifier_sha256": verifier_sha,
        "arguments": {"scale": scale, "seed": seed},
        "python_version": platform.python_version(),
        "tz_database_version": version,
        "tz_database_source_line": raw_line,
        "complete": have_tz,
        "skipped_families": skipped_all,
        "zone_count": sum(len(pool) for pool in ctx.zone_pools.values()),
        "zone_pools": ctx.zone_pools,
        "year_windows": {split: list(YEAR_WINDOWS[split]) for split in SPLITS},
        "day_parity": DAY_PARITY,
        "split_families": {split: list(SPLIT_FAMILIES[split]) for split in SPLITS},
        "per_family_count": {split: per_family_count(split, scale) for split in SPLITS},
        "level_counts": {split: level_counts(split, scale) for split in SPLITS},
        "instruction_sentences": INSTRUCTIONS,
        "item_keys": list(ITEM_KEYS),
        "params_schema": "README.md, heading params",
        "splits": {split: split_summary(split, splits_items[split], files[split], splits_skipped[split]) for split in SPLITS},
    }
    manifest["total_rows"] = sum(manifest["splits"][split]["rows"] for split in SPLITS)
    with open(os.path.join(out_dir, "OVERLAP_PROOF.json"), "wb") as handle:
        handle.write((json.dumps(proof, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    with open(os.path.join(out_dir, "MANIFEST.json"), "wb") as handle:
        handle.write((json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description="Generate the calendar_exact_v1 dataset.")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--scale", choices=("full", "small"), default="full")
    parser.add_argument("--seed", type=int, default=20260401)
    args = parser.parse_args(argv)
    started = perf_counter()
    manifest = generate(args.out_dir, args.scale, args.seed)
    status = "complete" if manifest["complete"] else "PARTIAL (no time-zone database: %s skipped)" % ", ".join(manifest["skipped_families"])
    print("wrote %d rows into %s in %.1f seconds: %s" % (
        manifest["total_rows"], os.path.basename(os.path.normpath(args.out_dir)), perf_counter() - started, status))
    return 0


if __name__ == "__main__":
    sys.exit(main())

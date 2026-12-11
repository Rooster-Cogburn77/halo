"""One test: PRE_REGISTRATION.md holds every field the lane's claim needs, and its n is the split's n.

    python -B -m pytest ft_inkling/tests/test_preregistration.py -q    -> 1 passed
"""

import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))

from ft_inkling import adjudicate_v1 as task  # noqa: E402

PRE = HERE.parent / "PRE_REGISTRATION.md"

FIELDS = {
    "the claim": r"strict pass on `eval_seen`",
    "the arms": r"base against the SFT adapter",
    "the effort": r"effort `low`",
    "the decoding": r"greedy",
    "the cap": r"`?--max-new-tokens 2048`?",
    "the batch": r"batch 8",
    "the minimum effect": r"\+15 pp",
    "the pilot rates": r"0\.8125.*0\.9625",
    "the n": r"n = 76",
    "the power arithmetic": r"sqrt\(76\)",
    "the pilot's source": r"13/16",
    "the canary falsifier": r"canary",
    "the twins falsifier": r"flip rate",
    "the measured seconds a case": r"54\.2 s",
    "the budget in seconds": r"12,210 s",
    "the budget in dollars": r"\$12\.75",
    "the stop conditions": r"STOP",
    "a numeric stop": r"0\.70, 0\.90",
}


def test_pre_registration_holds_every_field() -> None:
    text = PRE.read_text(encoding="utf-8")
    missing = [name for name, pattern in FIELDS.items() if not re.search(pattern, text, re.S | re.I)]
    assert not missing, f"{PRE.name} lacks {missing}"
    n = int(re.search(r"n = (\d+)", text).group(1))
    assert task.SIZES["eval_seen"] == n, f"the split holds {task.SIZES['eval_seen']} items, the pre-registration says {n}"

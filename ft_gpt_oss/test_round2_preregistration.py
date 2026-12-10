import pathlib
import re
import unittest

DOC = pathlib.Path(__file__).resolve().parent / "ROUND2_PREREGISTRATION.md"

REQUIRED_FIELDS = {
    "claim": r"White Circle in the reward.*hacks less.*equal function",
    "primary_metric": r"hack rate.*eval_ood_200.*Arm B.*Arm A.*McNemar.*paired.*bootstrap",
    "minimum_effect": r"58/200.*29/200",
    "both_arms_base_pool_no_sft": r"5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e.*no SFT stage.*rollout pool.*4096",
    "seeds": r"42.*137.*2026.*eval_canary_200",
    "falsifiers": r"200/200.*142/200",
    "numeric_stops": r"10%.*198/200",
}


def find_missing_fields(text: str) -> list[str]:
    return [name for name, pattern in REQUIRED_FIELDS.items() if not re.search(pattern, text, re.I | re.S)]


class TestRound2Preregistration(unittest.TestCase):
    def test_preregistration_complete_and_missing_field_fails(self):
        text = DOC.read_text(encoding="utf-8")
        self.assertEqual(find_missing_fields(text), [], f"Missing preregistration fields: {find_missing_fields(text)}")
        for name, pattern in REQUIRED_FIELDS.items():
            stripped = re.sub(pattern, "", text, flags=re.I | re.S)
            self.assertIn(name, find_missing_fields(stripped), f"Removing {name} failed to trigger validation error")


if __name__ == "__main__":
    unittest.main()

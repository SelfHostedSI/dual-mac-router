"""Offline contract regression for the public entry point."""
import json
from pathlib import Path
import subprocess
import sys
import unittest

PROBE = "from adaptive_dual_mac_router import choose_route\nimport json\ndef r(k,n=32000,t=8000):\n    d=choose_route([{'role':'user','content':[{'type':k,'text':'x'*n}]}],long_ctx_threshold=t)\n    return [d.est_tokens,d.target]\nprint(json.dumps([r('input_text'),r('text'),r('text',28,7),r('text',28,8),r('input_image')]))\n"
EXPECTED = [[8000, 'mac2'], [8000, 'mac2'], [7, 'mac2'], [7, 'mac1'], [1, 'mac1']]


class EntryPointRegression(unittest.TestCase):
    def test_contract(self):
        outcome = subprocess.run(
            [sys.executable, "-B", "-c", PROBE],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
            timeout=45,
        )
        self.assertEqual(outcome.returncode, 0, outcome.stderr)
        self.assertEqual(json.loads(outcome.stdout), EXPECTED)


if __name__ == "__main__":
    unittest.main()

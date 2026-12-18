#!/usr/bin/env python3.13
"""Unit tests for adaptive_dual_mac_router.py."""
import io
import json
import unittest
from contextlib import redirect_stdout

import adaptive_dual_mac_router as R


class TestAdaptiveDualMacRouter(unittest.TestCase):
    def test_vision_always_routes_mac1(self):
        msgs = [{"role": "user", "content": [{"type": "text", "text": "x" * 60000}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}}]}]
        d = R.choose_route(msgs)
        self.assertEqual(d.target, "mac1")
        self.assertEqual(d.reason, "vision_pixtral_mac1")

    def test_long_context_routes_mac2_nax(self):
        msgs = [{"role": "user", "content": "word " * 8000}]
        d = R.choose_route(msgs)
        self.assertEqual(d.target, "mac2")
        self.assertIn("long_ctx_nax", d.reason)

    def test_short_burst_routes_mac1_mtp(self):
        msgs = [{"role": "user", "content": "Write a SQL schema for orders."}]
        d = R.choose_route(msgs)
        self.assertEqual(d.target, "mac1")
        self.assertEqual(d.reason, "short_burst_mtp_mac1")

    def test_consensus_mode_routes_both(self):
        msgs = [{"role": "user", "content": "Verify tax rate."}]
        d = R.choose_route(msgs, mode="consensus")
        self.assertEqual(d.target, "both")

    def test_forced_override_respected(self):
        msgs = [{"role": "user", "content": "Hi"}]
        self.assertEqual(R.choose_route(msgs, mode="mac2").target, "mac2")

    def test_cli_route_only_json(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = R.main(["--prompt", "short json task", "--route-only"])
        self.assertEqual(rc, 0)
        obj = json.loads(buf.getvalue())
        self.assertEqual(obj["target"], "mac1")

    def test_url_validation_blocks_file_and_remote_by_default(self):
        with self.assertRaises(ValueError):
            R._validate_url("file:///etc/hosts")
        with self.assertRaises(ValueError):
            R._validate_url("https://example.com/v1/chat/completions")
        self.assertEqual(R._validate_url("http://127.0.0.1:8080/v1/chat/completions"), "http://127.0.0.1:8080/v1/chat/completions")
        self.assertEqual(R._validate_url("https://example.com/v1/chat/completions", allow_remote=True), "https://example.com/v1/chat/completions")


if __name__ == "__main__":
    unittest.main()

"""A node that drops out or sends an unusable response ends the command with "error:" and exit code 2, not a traceback."""
import http.client
import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import Mock, patch

import adaptive_dual_mac_router as router


def run(*args):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        return router.main(["--prompt", "hi", *args]), out.getvalue(), err.getvalue()


class BrokenNodeTest(unittest.TestCase):
    def check(self, *args):
        code, out, err = run(*args)
        self.assertEqual((code, out), (2, ""))
        self.assertTrue(err.startswith("error:"), err)

    def test_connection_lost_during_the_answer(self):
        for error in (http.client.IncompleteRead(b""), http.client.RemoteDisconnected("closed"),
                      http.client.BadStatusLine("x"), ConnectionResetError("reset"), TimeoutError("slow")):
            opener = Mock(open=Mock(side_effect=error))
            for mode in ("mac1", "mac2", "consensus"):
                with self.subTest(error=type(error).__name__, mode=mode), \
                        patch("urllib.request.build_opener", return_value=opener):
                    self.check("--mode", mode)

    def test_unusable_response(self):
        for raw in (b"[]", b"{}", b'{"choices": []}', b'{"choices": ["x"]}', b'{"choices": [{"message": null}]}'):
            opener = Mock(open=lambda *args, raw=raw, **kwargs: io.BytesIO(raw))
            with self.subTest(raw=raw), patch("urllib.request.build_opener", return_value=opener):
                self.check()

    def test_consensus_needs_both_nodes(self):
        def post(url, *args, **kwargs):
            if url == router.MAC2_URL:
                raise http.client.IncompleteRead(b"")
            return {"content": "ok"}

        with patch.object(router, "_post_chat", post):
            self.check("--mode", "consensus")

    def test_a_good_answer_still_exits_0(self):
        opener = Mock(open=lambda *args, **kwargs: io.BytesIO(b'{"choices": [{"message": {"content": "ok"}}]}'))
        with patch("urllib.request.build_opener", return_value=opener):
            self.assertEqual(run()[0], 0)


if __name__ == "__main__":
    unittest.main()

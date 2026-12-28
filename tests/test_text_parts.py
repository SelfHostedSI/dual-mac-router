"""Text sent as Responses-API parts counts towards the routing threshold."""
import unittest

from adaptive_dual_mac_router import choose_route


def route(part_type, chars, threshold=8000):
    messages = [{"role": "user", "content": [{"type": part_type, "text": "x" * chars}]}]
    decision = choose_route(messages, long_ctx_threshold=threshold)
    return decision.est_tokens, decision.target


class TextPartsTest(unittest.TestCase):
    def test_both_text_part_types_count(self):
        for part_type in ("text", "input_text"):
            with self.subTest(part_type=part_type):
                self.assertEqual(route(part_type, 32000), (8000, "mac2"))

    def test_the_threshold_is_inclusive(self):
        self.assertEqual(route("text", 28, threshold=7), (7, "mac2"))
        self.assertEqual(route("text", 28, threshold=8), (7, "mac1"))

    def test_image_parts_go_to_the_vision_node(self):
        self.assertEqual(route("input_image", 32000), (1, "mac1"))


if __name__ == "__main__":
    unittest.main()

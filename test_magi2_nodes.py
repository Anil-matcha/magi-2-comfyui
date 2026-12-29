import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    raise unittest.SkipTest("Contract tests require the PyTorch runtime bundled with ComfyUI.")

from magi2_nodes import NODE_CLASS_MAPPINGS, Magi2TextToVideo


class Magi2NodeContractTests(unittest.TestCase):
    def test_registered_nodes(self):
        self.assertEqual(
            set(NODE_CLASS_MAPPINGS),
            {"Magi2ApiKey", "Magi2TextToVideo", "Magi2ImageToVideo", "Magi2ReferenceToVideo",
             "Magi2SpicyTextToVideo", "Magi2SpicyImageToVideo", "Magi2SpicyReferenceToVideo"},
        )

    @patch("magi2_nodes._first_frame", return_value=torch.zeros(1, 2, 2, 3))
    @patch("magi2_nodes._poll", return_value={"outputs": ["https://video.test/t2v.mp4"]})
    @patch("magi2_nodes._submit", return_value="t2v-request")
    def test_t2v_endpoint_and_payload(self, submit, _poll, _frame):
        result = Magi2TextToVideo().run(
            "A red kite over the sea", "16:9", 5, True, -1, api_key="k"
        )
        self.assertEqual(result[0], "https://video.test/t2v.mp4")
        _key, endpoint, payload = submit.call_args.args
        self.assertEqual(endpoint, "magi-2-text-to-video")
        self.assertEqual(payload["duration"], 5)
        self.assertEqual(payload["prompt"], "A red kite over the sea")

    @patch("magi2_nodes._first_frame", return_value=torch.zeros(1, 2, 2, 3))
    @patch("magi2_nodes._poll", return_value={"outputs": ["https://video.test/s.mp4"]})
    @patch("magi2_nodes._submit", return_value="spicy-request")
    def test_spicy_endpoint_and_resolution(self, submit, _poll, _frame):
        NODE_CLASS_MAPPINGS["Magi2SpicyTextToVideo"]().run(
            "A red kite", "16:9", 5, True, -1, api_key="k", resolution="720p"
        )
        _key, endpoint, payload = submit.call_args.args
        self.assertEqual(endpoint, "magi-2-spicy-text-to-video")
        self.assertEqual(payload["resolution"], "720p")


if __name__ == "__main__":
    unittest.main()

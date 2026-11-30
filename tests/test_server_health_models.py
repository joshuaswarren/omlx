"""R35: /health reports per-model queue depth and tok/s p50.

Unit-level: ServerMetrics records starts/completions; health_models() returns
queue_depth (inflight) and tok_s_p50 (median of the bounded tok/s samples).
Stdlib only.
"""

import unittest

from omlx.server_metrics import ServerMetrics


class TestHealthModels(unittest.TestCase):
    def test_non_serving_model_absent_then_zero_depth_counts(self):
        m = ServerMetrics()
        self.assertEqual(m.health_models(), {})
        m.record_request_start("jw-core-4b")
        h = m.health_models()["jw-core-4b"]
        self.assertEqual(h["queue_depth"], 1)
        self.assertEqual(h["tok_s_p50"], 0.0)

    def test_depth_returns_to_zero_after_completion(self):
        m = ServerMetrics()
        m.record_request_start("m")
        m.record_request_complete(
            prompt_tokens=10,
            completion_tokens=50,
            generation_duration=2.0,
            model_id="m",
        )
        self.assertEqual(m.health_models()["m"]["queue_depth"], 0)
        self.assertEqual(m.health_models()["m"]["tok_s_p50"], 25.0)

    def test_p50_is_the_median_of_the_window(self):
        m = ServerMetrics()
        for tps in (10.0, 30.0, 20.0):  # 50 tok in {5, 1.667, 2.5} s windows
            m.record_request_start("m")
            m.record_request_complete(
                prompt_tokens=0,
                completion_tokens=50,
                generation_duration=50.0 / tps,
                model_id="m",
            )
        self.assertEqual(m.health_models()["m"]["tok_s_p50"], 20.0)

    def test_samples_window_is_bounded(self):
        m = ServerMetrics()
        for i in range(150):
            m.record_request_start("m")
            m.record_request_complete(
                prompt_tokens=0,
                completion_tokens=100,
                generation_duration=1.0,  # 100 tok/s every time
                model_id="m",
            )
        self.assertEqual(m.health_models()["m"]["tok_s_p50"], 100.0)

    def test_depth_never_goes_negative(self):
        m = ServerMetrics()
        m.record_request_complete(
            prompt_tokens=0,
            completion_tokens=1,
            generation_duration=1.0,
            model_id="m",
        )
        self.assertEqual(m.health_models()["m"]["queue_depth"], 0)


if __name__ == "__main__":
    unittest.main()

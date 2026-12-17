"""CPU test of the cross-card measurement protocol at the CUDA ABI."""

import unittest
from unittest.mock import patch

from demo_spec_sass import _measure_card_transfer
from spec_sass.runtime_bridge import SpecSassRuntime


class RecordingDriver:
    def __init__(self):
        self.calls = []

    def spec_sass_create(self, device_id, *args):
        return device_id + 1

    def spec_sass_destroy(self, handle):
        pass

    def jail_bench_abba_h(self, handle, a, b, bench, rounds, iters, start_baab, out):
        self.calls.append((handle.value, bench.value, a, b, rounds, iters, start_baab))
        med_b = 100.0 + a - b
        out[:] = (100.0, med_b, 100.0 - med_b, 0.0, 0.0, 1.0, 1.0, 0.0)
        return 0


class TestCrossCardHost(unittest.TestCase):
    def test_same_protocol_for_aa_and_all_baselines_on_either_card(self):
        for device, start_baab in ((1, False), (0, True)):
            with self.subTest(device=device):
                driver = RecordingDriver()
                with patch("spec_sass.runtime_bridge._get_lib", return_value=driver):
                    rt = SpecSassRuntime("build", device_id=device)
                self.addCleanup(rt.close)

                aa, cons, o1, o3 = _measure_card_transfer(
                    rt, 101, conservative=3, o1=1, o3=2, champion=7, start_baab=start_baab,
                )

                actual = driver.calls
                self.assertEqual(actual[0][:4], (device + 1, 101, 3, 3))
                self.assertEqual(actual[0][-1], int(start_baab))
                self.assertGreater(actual[0][4] * actual[0][5], 6 * 80)
                self.assertEqual(actual[1:], [
                    (device + 1, 101, a, b, 6, 80, int(start_baab))
                    for a, b in ((3, 3), (3, 7), (1, 7), (2, 7))
                ])
                self.assertEqual([r.delta_pct for r in (aa, cons, o1, o3)], [0.0, 4.0, 6.0, 5.0])
                self.assertTrue(all(r.exact for r in (aa, cons, o1, o3)))


if __name__ == "__main__":
    unittest.main()

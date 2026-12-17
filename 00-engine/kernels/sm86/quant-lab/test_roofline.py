import unittest
from roofline import estimate, occupancy


class RooflineTests(unittest.TestCase):
    def test_resource_limits(self):
        self.assertEqual(occupancy(32, 56, 0), (16, 16, "CTA slots"))
        self.assertEqual(occupancy(128, 32, 0), (12, 48, "warp slots"))
        self.assertEqual(occupancy(128, 160, 0), (3, 12, "registers"))
        self.assertEqual(occupancy(128, 32, 64*1024), (1, 4, "SMEM"))
        with self.assertRaises(ValueError):
            occupancy(1024, 128, 0)

    def test_cold_and_repeated_traffic(self):
        def run(n, tokens, hit=None, tile=1):
            return estimate(n, "Q2_K", tokens, tile, 16, 16, 1, 1, 1, hit)
        size, roof, ms = run(256, 1)
        self.assertEqual((size, roof), (84, "DRAM"))
        self.assertEqual(ms["DRAM"], 84/1e6)
        warm = run(256, 2)[2]
        self.assertEqual(warm["DRAM"], ms["DRAM"])
        self.assertEqual(warm["L2"], ms["L2"] * 2)
        self.assertEqual(run(256, 2, 0)[2]["DRAM"], 2 * ms["DRAM"])
        self.assertEqual(run(256, 1, tile=8)[2]["math"], 8 * ms["math"])
        n = 8_000_000_000
        self.assertEqual(run(n, 2)[2]["DRAM"], 2 * run(n, 1)[2]["DRAM"])


if __name__ == "__main__":
    unittest.main()

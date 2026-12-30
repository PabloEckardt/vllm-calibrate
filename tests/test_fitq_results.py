import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import summarize_qualification as study  # noqa: E402


class FitQStudy(unittest.TestCase):
    def test_individual_limits_are_inclusive(self):
        edge = study.Pair(158, 1, 1, 95, 95, 115, 110, 150, -1)
        self.assertTrue(edge.meets(95))
        for field, value in (("wall_pct", 94.9), ("client_pct", 94.9), ("ttft_pct", 115.1),
                             ("p95_pct", 110.1), ("p99_pct", 150.1)):
            with self.subTest(field=field):
                self.assertFalse(edge._replace(**{field: value}).meets(95))

    def test_published_pairs(self):
        pairs = list(study.load())
        self.assertEqual(len(pairs), 19)
        results = {row[0]: row for row in study.summarize(pairs)}
        self.assertEqual({g: (r[1], *r[-3:]) for g, r in results.items()}, {
            158: (5, 4, 5, 5), 96: (1, 1, 1, 1), 64: (5, 0, 4, 4),
            32: (7, 0, 3, 4), 16: (1, 0, 0, 0),
        })
        self.assertAlmostEqual(results[158][2], 99.836, places=3)
        self.assertAlmostEqual(results[158][5], 9.825, places=3)
        self.assertAlmostEqual(results[64][6], 23.18749, places=5)
        self.assertAlmostEqual(results[32][4], 64.636, places=3)
        post = {r[0]: r for r in study.summarize(p for p in pairs if p.boot == 2)}
        self.assertAlmostEqual(post[32][2], 82.832, places=3)
        self.assertEqual(post[158][-3:], (2, 3, 3))

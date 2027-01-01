"""顯著性檢定的測試。執行：python3 test_significance.py"""
import csv
import pathlib
import random
import unittest

import model
import significance as sig

with open(pathlib.Path(__file__).parent / "data" / "rating_songs.csv", encoding="utf-8") as f:
    V = [model.vec(s) for s in csv.DictReader(f)]


class Tests(unittest.TestCase):
    def test_same_as_evaluate(self):
        ev = sig.Evaluator(V)
        for seed in range(4):
            r = [random.Random(seed * 100 + i).randint(1, 5) for i in range(len(V))]
            m = {x["name"]: x for x in model.evaluate(V, r)["rows"]}
            gain, hit = ev.gain(r)
            self.assertAlmostEqual(gain, m["平均分"]["mae"] - m["嶺迴歸"]["mae"], places=9)
            self.assertAlmostEqual(hit, m["嶺迴歸"]["hit"] - m["平均分"]["hit"], places=9)

    def test_real_signal_is_significant(self):
        r = [max(1, min(5, round(1 + 4 * v[1]))) for v in V]
        self.assertEqual(sig.permutation_test(V, r, 99)["p"], 0.01)

    def test_random_ratings_give_uniform_p(self):
        """評分是亂數時，p < 0.05 應該很少出現"""
        ev = sig.Evaluator(V, repeats=1)
        ps = []
        for seed in range(60):
            rng = random.Random(seed)
            r = [rng.randint(1, 5) for _ in V]
            real, x = ev.gain(r)[0], r[:]
            c = 0
            for _ in range(39):
                rng.shuffle(x)
                c += ev.gain(x)[0] >= real
            ps.append((1 + c) / 40)
        self.assertLessEqual(sum(p <= 0.05 for p in ps), 8)
        self.assertTrue(0.35 < sum(ps) / len(ps) < 0.65)

    def test_holm(self):
        self.assertEqual([round(x, 6) for x in sig.holm([0.01, 0.04, 0.03])], [0.03, 0.06, 0.06])


if __name__ == "__main__":
    unittest.main()

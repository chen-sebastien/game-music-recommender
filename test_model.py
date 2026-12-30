"""用 NumPy 核對自己寫的計算。執行：python3 test_model.py"""
import csv
import pathlib
import random
import unittest

import numpy as np

import linalg
import model

ROOT = pathlib.Path(__file__).parent
def load(name):
    with open(ROOT / "data" / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


SONGS = load("rating_songs.csv")


class Tests(unittest.TestCase):
    def test_solve(self):
        rng = np.random.default_rng(0)
        for n in range(1, 8):
            A, b = rng.normal(size=(n, n)), rng.normal(size=n)
            np.testing.assert_allclose(linalg.solve(A.tolist(), b.tolist()), np.linalg.solve(A, b), atol=1e-8)
        np.testing.assert_allclose(linalg.solve([[0, 1], [1, 0]], [2, 3]), [3, 2])   # 需要換列
        with self.assertRaises(ValueError):
            linalg.solve([[1, 2], [2, 4]], [1, 2])

    def test_eig(self):
        rng = np.random.default_rng(1)
        for n in (2, 3, 6):
            B = rng.normal(size=(n, n))
            A = B.T @ B
            vals, vecs = linalg.eig_symmetric(A.tolist())
            P = np.array(vecs).T
            np.testing.assert_allclose(vals, np.linalg.eigvalsh(A)[::-1], atol=1e-8)
            np.testing.assert_allclose(P.T @ P, np.eye(n), atol=1e-8)
            np.testing.assert_allclose(P.T @ A @ P, np.diag(vals), atol=1e-8)

    def test_ridge(self):
        V = [model.vec(s) for s in SONGS]
        r = [random.Random(i).randint(1, 5) for i in range(len(V))]
        for lam in (0.1, 1, 10):
            m = model.fit_ridge(V, r, lam)
            X = np.array(V)
            X = (X - X.mean(0)) / X.std(0)
            y = np.array(r) - np.mean(r)
            w = np.linalg.solve(X.T @ X + lam * np.eye(6), X.T @ y)
            np.testing.assert_allclose(m["w"], w, atol=1e-9)
            np.testing.assert_allclose([model.predict_ridge(m, v) for v in V], X @ w + np.mean(r), atol=1e-9)

    def test_finds_known_preference(self):
        """已知答案：真實評分只看能量 → 能量權重最大，且誤差小於平均分"""
        V = [model.vec(s) for s in SONGS]
        r = [1 + 4 * v[1] for v in V]
        w = model.train(V, r)["w"]
        self.assertEqual(max(range(6), key=lambda i: abs(w[i])), 1)
        rows = {x["name"]: x["mae"] for x in model.evaluate(V, r, repeats=1)["rows"]}
        self.assertLess(rows["嶺迴歸"], rows["平均分"] / 3)

    def test_random_ratings_show_no_skill(self):
        """評分是亂數時，驗證不應出現假的準確度"""
        V = [model.vec(s) for s in SONGS]
        gain = []
        for seed in range(6):
            rng = random.Random(seed)
            rows = {x["name"]: x["mae"] for x in model.evaluate(V, [rng.randint(1, 5) for _ in V], repeats=1)["rows"]}
            gain.append(rows["平均分"] - rows["嶺迴歸"])
        self.assertLess(sum(gain) / len(gain), 0.08)

    def test_recommend_rules(self):
        V = [model.vec(s) for s in SONGS]
        m = model.train(V, [1 + 4 * v[1] for v in V])
        pool = load("pool.csv")
        first = model.recommend(m, pool, set())
        again = model.recommend(m, pool, {s["track_id"] for s in first})
        self.assertEqual(len(first), 10)
        self.assertFalse({s["track_id"] for s in first} & {s["track_id"] for s in again})
        self.assertLessEqual(max([s["artist"] for s in first].count(a) for a in {s["artist"] for s in first}), 2)


if __name__ == "__main__":
    unittest.main()

"""置換檢定：把評分隨機打亂很多次，看亂數能不能得到和真實評分一樣好的結果。

歌曲特徵不變時，嶺迴歸的預測是評分的線性組合：
    預測 = Σ hⱼ rⱼ，其中 hⱼ = 1/n + xᵀ(XᵀX + λI)⁻¹xⱼ
所以先算好所有 h，每次打亂評分後只要重做內積。流程和 model.evaluate 完全相同，
λ 也會在每次打亂後重新挑選。
"""
import random

from linalg import dot, matmul, solve, transpose
from model import LAMBDAS, fit_scaler, folds, standardize

ROUNDS = 999


def coefficients(V_train, v, lam):
    """對 v 的預測中，每首訓練歌曲的評分各占多少權重 h"""
    return _coefficients(V_train, [v], lam)[0]


def _coefficients(V_train, V_test, lam):
    scaler = fit_scaler(V_train)
    X = [standardize(v, scaler) for v in V_train]
    A = matmul(transpose(X), X)
    for i in range(len(A)):
        A[i][i] += lam
    out = []
    for v in V_test:
        u = solve(A, standardize(v, scaler))
        out.append([1 / len(X) + dot(u, x) for x in X])
    return out


class Evaluator:
    """預先算好交叉驗證要用的係數；gain(r) 回傳和 model.evaluate 相同的兩個改善量"""

    def __init__(self, V, k=5, repeats=5):
        self.n, self.repeats, self.plan = len(V), repeats, []
        for rep in range(repeats):
            for test in folds(self.n, k, 100 + rep):
                held = set(test)
                tr = [i for i in range(self.n) if i not in held]
                Vt = [V[i] for i in tr]
                inner = []
                for part in folds(len(Vt), k, 1):            # 和 model.choose_lambda 相同的分組
                    out = set(part)
                    sub = [i for i in range(len(Vt)) if i not in out]
                    h = [_coefficients([Vt[i] for i in sub], [Vt[i] for i in part], lam) for lam in LAMBDAS]
                    inner.append((part, sub, h))
                outer = [_coefficients(Vt, [V[i] for i in test], lam) for lam in LAMBDAS]
                self.plan.append((test, tr, inner, outer))

    def gain(self, r):
        n = self.n
        pred, mean = [0.0] * n, [0.0] * n
        for test, tr, inner, outer in self.plan:
            rt = [r[i] for i in tr]
            err = [0.0] * len(LAMBDAS)
            for part, sub, h in inner:
                rs = [rt[i] for i in sub]
                for j, rows in enumerate(h):
                    err[j] += sum((dot(c, rs) - rt[i]) ** 2 for c, i in zip(rows, part))
            best, base = outer[err.index(min(err))], sum(rt) / len(rt)
            for c, i in zip(best, test):
                pred[i] += dot(c, rt) / self.repeats
                mean[i] += base / self.repeats
        mae = lambda p: sum(abs(a - b) for a, b in zip(p, r)) / n
        top = max(1, n // 4)
        best = sorted(range(n), key=lambda i: -pred[i])[:top]
        return mae(mean) - mae(pred), sum(r[i] >= 4 for i in best) / top - sum(x >= 4 for x in r) / n


def permutation_test(V, r, rounds=ROUNDS, seed=0):
    ev, rng = Evaluator(V), random.Random(seed)
    real, null, r = ev.gain(r), [], list(r)
    for _ in range(rounds):
        rng.shuffle(r)
        null.append(ev.gain(r))
    # 分子分母各加 1：真實排列本身也算一種排列，所以 p 值不會是 0
    p = [(1 + sum(x[k] >= real[k] - 1e-12 for x in null)) / (rounds + 1) for k in (0, 1)]
    return {"gain": real[0], "hit_gain": real[1], "p": p[0], "p_hit": p[1],
            "null": [round(x[0], 4) for x in null], "rounds": rounds, "n": len(r)}


def holm(ps):
    """Holm 校正：同時檢定多個情境時，避免碰巧有一個顯著"""
    order, out, worst = sorted(range(len(ps)), key=lambda i: ps[i]), [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        worst = max(worst, min(1.0, ps[i] * (len(ps) - rank)))
        out[i] = worst
    return out

"""自己實作的線性代數工具（不使用 NumPy）。課本：Larson, Elementary Linear Algebra 8e"""
import math


def transpose(A):
    return [list(col) for col in zip(*A)]


def matmul(A, B):                                   # 2.1 矩陣乘法
    Bt = transpose(B)
    return [[dot(row, col) for col in Bt] for row in A]


def dot(u, v):                                      # 5.1 內積
    return sum(a * b for a, b in zip(u, v))


def norm(v):                                        # 5.1 長度
    return math.sqrt(dot(v, v))


def cosine(u, v):                                   # 5.1 兩向量夾角的餘弦
    n = norm(u) * norm(v)
    return dot(u, v) / n if n > 1e-12 else 0.0


def solve(A, b, steps=None):
    """1.2 高斯消去法（選主元）加回代，解 Ax = b。steps 若給 list，會記錄每一步。"""
    n = len(A)
    M = [list(map(float, A[i])) + [float(b[i])] for i in range(n)]

    def log(text):
        if steps is not None:
            steps.append({"text": text, "matrix": [row[:] for row in M]})

    log("增廣矩陣 [A | b]")
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        if abs(M[p][c]) < 1e-12:
            raise ValueError("矩陣不可逆，沒有唯一解")
        if p != c:
            M[c], M[p] = M[p], M[c]
            log(f"R{c + 1} ↔ R{p + 1}")
        for r in range(c + 1, n):
            k = M[r][c] / M[c][c]
            if k:
                M[r] = [x - k * y for x, y in zip(M[r], M[c])]
                M[r][c] = 0.0
                log(f"R{r + 1} ← R{r + 1} − ({k:.4f})R{c + 1}")
    x = [0.0] * n
    for i in reversed(range(n)):
        x[i] = (M[i][n] - sum(M[i][j] * x[j] for j in range(i + 1, n))) / M[i][i]
    return x


def eig_symmetric(A, tol=1e-12):
    """7.3 對稱矩陣的正交對角化 PᵀAP = D（Jacobi 旋轉法）。
    回傳 (特徵值由大到小, 對應的單位特徵向量)。"""
    n = len(A)
    A = [list(map(float, r)) for r in A]
    P = [[float(i == j) for j in range(n)] for i in range(n)]
    for _ in range(100):
        if sum(A[i][j] ** 2 for i in range(n) for j in range(n) if i != j) < tol ** 2:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                if abs(A[p][q]) < 1e-15:
                    continue
                t = 0.5 * math.atan2(2 * A[p][q], A[q][q] - A[p][p])
                c, s = math.cos(t), math.sin(t)
                for M in (A, P):                    # 右乘旋轉矩陣
                    for r in M:
                        r[p], r[q] = c * r[p] - s * r[q], s * r[p] + c * r[q]
                A[p], A[q] = ([c * x - s * y for x, y in zip(A[p], A[q])],
                              [s * x + c * y for x, y in zip(A[p], A[q])])
    order = sorted(range(n), key=lambda i: -A[i][i])
    vecs = []
    for i in order:
        v = [P[r][i] for r in range(n)]
        if v[max(range(n), key=lambda k: abs(v[k]))] < 0:   # 固定正負號，讓地圖不會翻轉
            v = [-x for x in v]
        vecs.append(v)
    return [A[i][i] for i in order], vecs

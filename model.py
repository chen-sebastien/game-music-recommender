"""推薦模型：每個情境各解一次 (XᵀX + λI)w = Xᵀr"""
import random

from linalg import cosine, dot, eig_symmetric, matmul, solve, transpose

FEATURES = ["tempo", "energy", "valence", "danceability", "acousticness", "instrumentalness"]
NAMES = ["速度", "能量", "明亮度", "舞曲性", "原聲程度", "純音樂程度"]
LAMBDAS = [0.1, 0.3, 1, 3, 10, 30, 100]
MIN_RATINGS = 10


def vec(song):
    return [float(song[f]) for f in FEATURES]


def fit_scaler(V):
    """每個特徵的平均與標準差（標準差為 0 時用 1，避免除以零）"""
    n = len(V)
    mean = [sum(c) / n for c in transpose(V)]
    sd = [(sum((x - m) ** 2 for x in c) / n) ** 0.5 or 1.0 for c, m in zip(transpose(V), mean)]
    return mean, sd


def standardize(v, scaler):
    return [(x - m) / s for x, m, s in zip(v, *scaler)]


def fit_ridge(V, r, lam):
    """X 已置中，所以常數項就是平均評分，不受 λ 影響。"""
    scaler = fit_scaler(V)
    X = [standardize(v, scaler) for v in V]
    base = sum(r) / len(r)
    y = [x - base for x in r]
    Xt = transpose(X)
    XtX = matmul(Xt, X)
    A = [[a + (lam if i == j else 0) for j, a in enumerate(row)] for i, row in enumerate(XtX)]
    b = [dot(row, y) for row in Xt]
    return {"scaler": scaler, "base": base, "w": solve(A, b), "lam": lam, "XtX": XtX, "Xty": b, "A": A}


def predict_ridge(m, v):
    return m["base"] + dot(m["w"], standardize(v, m["scaler"]))


def contributions(m, v):
    return [w * z for w, z in zip(m["w"], standardize(v, m["scaler"]))]


def predict_cosine(V, r, v):
    """對照方法：以餘弦相似度加權，平均其他歌高於或低於平均分的程度"""
    scaler = fit_scaler(V)
    q = standardize(v, scaler)
    base = sum(r) / len(r)
    s = [cosine(q, standardize(u, scaler)) for u in V]
    total = sum(map(abs, s))
    return base + sum(a * (x - base) for a, x in zip(s, r)) / total if total else base


def folds(n, k, seed):
    idx = list(range(n))
    random.Random(seed).shuffle(idx)
    return [idx[i::k] for i in range(k)]


def choose_lambda(V, r, k=5, seed=1):
    """用交叉驗證選平均平方誤差最小的 λ"""
    err = {lam: 0.0 for lam in LAMBDAS}
    for test in folds(len(V), k, seed):
        held = set(test)
        train = [i for i in range(len(V)) if i not in held]
        Vt, rt = [V[i] for i in train], [r[i] for i in train]
        for lam in LAMBDAS:
            m = fit_ridge(Vt, rt, lam)
            err[lam] += sum((predict_ridge(m, V[i]) - r[i]) ** 2 for i in test)
    return min(LAMBDAS, key=lambda lam: err[lam])


def train(V, r):
    return fit_ridge(V, r, choose_lambda(V, r))


def evaluate(V, r, k=5, repeats=5):
    """重複 5 折交叉驗證。λ 只在訓練部分裡選，測試的歌完全沒參與，避免高估準確度。"""
    n = len(V)
    out = {m: [0.0] * n for m in ("平均分", "餘弦相似度", "嶺迴歸")}
    for rep in range(repeats):
        for test in folds(n, k, 100 + rep):
            held = set(test)
            tr = [i for i in range(n) if i not in held]
            Vt, rt = [V[i] for i in tr], [r[i] for i in tr]
            m = train(Vt, rt)
            for i in test:
                out["平均分"][i] += sum(rt) / len(rt) / repeats
                out["餘弦相似度"][i] += predict_cosine(Vt, rt, V[i]) / repeats
                out["嶺迴歸"][i] += predict_ridge(m, V[i]) / repeats
    top = max(1, n // 4)
    liked = sum(x >= 4 for x in r) / n
    rows = []
    for name, p in out.items():
        best = sorted(range(n), key=lambda i: -p[i])[:top]
        hit = liked if name == "平均分" else sum(r[i] >= 4 for i in best) / top
        rows.append({"name": name, "mae": sum(abs(a - b) for a, b in zip(p, r)) / n, "hit": hit})
    return {"rows": rows, "top": top, "pred": out["嶺迴歸"]}


def song_map(V):
    """7.3 主成分：把相關矩陣正交對角化，取最大的兩個特徵值方向當座標軸"""
    scaler = fit_scaler(V)
    X = [standardize(v, scaler) for v in V]
    R = [[a / len(X) for a in row] for row in matmul(transpose(X), X)]
    vals, vecs = eig_symmetric(R)
    return {"corr": R, "eigenvalues": vals, "axes": vecs[:2],
            "share": [v / sum(vals) for v in vals],
            "points": [[dot(x, vecs[0]), dot(x, vecs[1])] for x in X]}


def recommend(m, songs, exclude, n=10, per_artist=2, per_genre=3):
    scored = sorted(((predict_ridge(m, vec(s)), s) for s in songs if s["track_id"] not in exclude),
                    key=lambda t: -t[0])
    out, artist, genre = [], {}, {}
    for score, s in scored:
        a, g = s["artist"], s["track_genre"]
        if artist.get(a, 0) >= per_artist or genre.get(g, 0) >= per_genre:
            continue
        artist[a], genre[g] = artist.get(a, 0) + 1, genre.get(g, 0) + 1
        why = sorted(zip(contributions(m, vec(s)), NAMES, standardize(vec(s), m["scaler"])), key=lambda t: -t[0])
        out.append({**s, "score": max(1, min(5, score)),
                    "why": [{"name": nm, "value": c, "high": z > 0} for c, nm, z in why[:2] if c > 0.03]})
        if len(out) == n:
            break
    return out


def worked_example(V, r, lam=1.0):
    """報告手算用：前 5 首歌、只取速度與能量兩個特徵"""
    V2 = [[v[0], v[1]] for v in V[:5]]
    m = fit_ridge(V2, r[:5], lam)
    steps = []
    w = solve(m["A"], m["Xty"], steps)
    return {"V": V2, "r": r[:5], "mean": m["scaler"][0], "sd": m["scaler"][1],
            "X": [standardize(v, m["scaler"]) for v in V2], "base": m["base"], "XtX": m["XtX"],
            "Xty": m["Xty"], "lam": lam, "steps": steps, "w": w}

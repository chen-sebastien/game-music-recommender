"""情境音樂推薦系統。
  python3 app.py          使用你的真實評分（data/my）
  python3 app.py --demo   使用模擬評分試玩（data/demo，不可放進報告）
只需要 Python 3，不需安裝套件。只有這台電腦能連線。
"""
import argparse
import concurrent.futures
import contextlib
import csv
import datetime
import hashlib
import io
import json
import os
import pathlib
import random
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import model
import significance
from linalg import cosine

ROOT = pathlib.Path(__file__).parent
DATA = ROOT / "data"
CONTEXTS = {"rank": "競技排位", "farm": "休閒刷圖", "study": "讀書"}
RATING_COLS = ["track_id", "track_name", "artist", *CONTEXTS, "heard", "updated_at"]
LOG_COLS = {
    "feedback": ["time", "context", "track_id", "track_name", "artist", "predicted", "rating"],
    "plays": ["time", "context", "track_id", "track_name", "artist"],
    "rerate": ["time", "context", "track_id", "track_name", "artist", "first", "second"],
}
RECENT = 20          # 最近播過的這麼多首不再推薦
LOCK = threading.Lock()
TEST_LOCK = threading.Lock()       # 同時只跑一次顯著性檢定


class UserError(Exception):
    pass


def now():
    return datetime.datetime.now().isoformat(timespec="seconds")


def read_csv(path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def replace_file(path, write):
    """先寫暫存檔再取代，避免中途當機弄壞評分"""
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8-sig" if path.suffix == ".csv" else "utf-8", newline="") as f:
        write(f)
    os.replace(tmp, path)


def write_csv(path, cols, rows):
    def go(f):
        w = csv.DictWriter(f, cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    replace_file(path, go)


class Store:
    def __init__(self, demo):
        self.demo = demo
        self.dir = DATA / ("demo" if demo else "my")
        self.dir.mkdir(exist_ok=True)
        self.pool = read_csv(DATA / "pool.csv")
        self.base = read_csv(DATA / "rating_songs.csv")
        self.catalog = read_csv(DATA / "catalog.csv")
        self.by_id = {s["track_id"]: s for s in self.catalog + self.pool + self.base}
        if demo and not (self.dir / "ratings.csv").exists():
            self.simulate()

    # ---------- 讀寫 ----------
    def rows(self, name):
        return read_csv(self.dir / f"{name}.csv")

    def append(self, name, row):
        write_csv(self.dir / f"{name}.csv", LOG_COLS[name], self.rows(name) + [{"time": now(), **row}])

    def rating_songs(self):
        return self.base + self.rows("extra_songs")

    def blind(self):
        p = self.dir / "blind.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []

    def save_blind(self, rounds):
        replace_file(self.dir / "blind.json", lambda f: json.dump(rounds, f, ensure_ascii=False, indent=1))

    def simulate(self):
        rng = random.Random(42)
        taste = {"rank": [.5, .9, .1, .3, -.3, -.2], "farm": [0, .2, .6, .5, 0, -.3], "study": [-.3, -.8, 0, -.1, .3, .7]}
        V = [model.vec(s) for s in self.base]
        sc = model.fit_scaler(V)
        rows = []
        for s, v in zip(self.base, V):
            z = model.standardize(v, sc)
            row = {**s, "heard": "", "updated_at": "SIMULATED"}
            for c, w in taste.items():
                row[c] = max(1, min(5, round(3 + sum(a * b for a, b in zip(w, z)) + rng.gauss(0, .6))))
            rows.append(row)
        write_csv(self.dir / "ratings.csv", RATING_COLS, rows)

    # ---------- 模型 ----------
    def training(self, ctx, feedback=False):
        got = {r["track_id"]: int(r[ctx]) for r in self.rows("ratings") if r[ctx]}
        if feedback:
            got.update({r["track_id"]: int(r["rating"]) for r in self.rows("feedback") if r["context"] == ctx})
        ids = [i for i in got if i in self.by_id]
        return ids, [model.vec(self.by_id[i]) for i in ids], [got[i] for i in ids]

    def trained(self, ctx, feedback=False):
        ids, V, r = self.training(ctx, feedback)
        if len(ids) < model.MIN_RATINGS:
            raise UserError(f"「{CONTEXTS[ctx]}」目前有 {len(ids)} 首評分，至少需要 {model.MIN_RATINGS} 首才能計算。")
        return model.train(V, r)

    # ---------- API ----------
    def state(self):
        got = {r["track_id"]: r for r in self.rows("ratings")}
        songs = []
        for s in self.rating_songs():
            r = got.get(s["track_id"], {})
            songs.append({k: s[k] for k in ("track_id", "track_name", "artist")} |
                         {"heard": r.get("heard", ""), "ratings": {c: int(r[c]) if r.get(c) else None for c in CONTEXTS}})
        return {"demo": self.demo, "contexts": CONTEXTS, "songs": songs, "features": model.NAMES,
                "min": model.MIN_RATINGS, "groups": sorted({s["group"] for s in self.pool}), "pool": len(self.pool)}

    def rate(self, q):
        song = self.song(q)
        rows = self.rows("ratings")
        row = next((r for r in rows if r["track_id"] == song["track_id"]), None)
        if row is None:
            row = {**song, **{c: "" for c in CONTEXTS}, "heard": ""}
            rows.append(row)
        if "heard" in q:
            row["heard"] = q["heard"] if q["heard"] in ("yes", "no") else ""
        else:
            row[self.ctx(q)] = self.score(q)
        row["updated_at"] = now()
        write_csv(self.dir / "ratings.csv", RATING_COLS, rows)
        return {"ok": True}

    def search(self, text):
        words = text.lower().split()
        have = {s["track_id"] for s in self.rating_songs()}
        if not words:
            return []
        hits = (s for s in self.catalog if all(w in (s["track_name"] + " " + s["artist"]).lower() for w in words))
        out = []
        for s in hits:
            out.append({k: s[k] for k in ("track_id", "track_name", "artist")} | {"added": s["track_id"] in have})
            if len(out) == 20:
                break
        return out

    def add_song(self, q):
        song, extra = self.song(q), self.rows("extra_songs")
        if song["track_id"] not in {s["track_id"] for s in self.rating_songs()}:
            cols = ["track_id", "track_name", "artist", "track_genre", "popularity", *model.FEATURES]
            write_csv(self.dir / "extra_songs.csv", cols, extra + [song])
        return self.state()

    def recommend(self, q):
        ctx = self.ctx(q)
        m = self.trained(ctx, bool(q.get("feedback", True)))
        skip = {r["track_id"] for r in self.rows("plays")[-RECENT:]} | set(q.get("exclude", []))
        ids, _, r = self.training(ctx, True)
        skip |= {i for i, x in zip(ids, r) if x <= 2}          # 你在這個情境打過低分的歌不再推
        songs = [s for s in self.pool if q.get("group") in (None, "", s["group"])]
        return {"songs": model.recommend(m, songs, skip), "lam": m["lam"], "n": len(ids)}

    def play(self, q):
        self.append("plays", {**self.song(q), "context": self.ctx(q)})
        return {"ok": True}

    def feedback(self, q):
        self.append("feedback", {**self.song(q), "context": self.ctx(q), "rating": self.score(q),
                                 "predicted": round(float(q["predicted"]), 3)})
        return {"ok": True}

    def analysis(self, ctx):
        self.trained(ctx)
        ids, V, r = self.training(ctx)
        ev = model.evaluate(V, r)
        weights = {}
        for c in CONTEXTS:
            try:
                m = self.trained(c)
                weights[c] = {"w": m["w"], "base": m["base"], "lam": m["lam"]}
            except UserError:
                pass
        songs = [{"name": self.by_id[i]["track_name"], "artist": self.by_id[i]["artist"], "rating": x, "pred": p}
                 for i, x, p in zip(ids, r, ev.pop("pred"))]
        pairs = [{"a": a, "b": b, "cos": cosine(weights[a]["w"], weights[b]["w"])}
                 for i, a in enumerate(weights) for b in list(weights)[i + 1:]]
        return {"n": len(ids), "eval": ev, "weights": weights, "pairs": pairs, "songs": songs,
                "map": model.song_map(V), "example": {**model.worked_example(V, r), "songs": songs[:5]}}

    def significance_key(self, ctx):
        """評分或特徵有變動時，舊的檢定結果就失效"""
        ids, V, r = self.training(ctx)
        return hashlib.sha256(json.dumps([ids, V, r, significance.ROUNDS]).encode()).hexdigest()

    def significance_state(self):
        p = self.dir / "significance.json"
        saved = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
        out = {c: saved[c] for c in CONTEXTS if c in saved and saved[c]["key"] == self.significance_key(c)}
        need = [c for c in CONTEXTS if len(self.training(c)[0]) >= model.MIN_RATINGS]
        for k in ("p", "p_hit"):
            for c, v in zip(out, significance.holm([x[k] for x in out.values()])):
                out[c][k + "_holm"] = v
        return {"results": out, "ready": bool(need) and set(out) == set(need)}

    def significance_run(self, q):
        """要算十幾秒，所以只在讀寫檔案時才鎖住，計算時其他頁面照常能用"""
        with TEST_LOCK:
            with LOCK:
                if self.significance_state()["ready"]:
                    return self.significance_state()
                jobs = {c: (self.significance_key(c), *self.training(c)[1:]) for c in CONTEXTS}
            jobs = {c: j for c, j in jobs.items() if len(j[2]) >= model.MIN_RATINGS}
            if not jobs:
                raise UserError(f"至少要有一個情境評完 {model.MIN_RATINGS} 首，才能做檢定。")
            with concurrent.futures.ProcessPoolExecutor(min(len(jobs), os.cpu_count() or 1)) as ex:
                runs = {c: ex.submit(significance.permutation_test, V, r) for c, (_, V, r) in jobs.items()}
                done = {c: {**f.result(), "key": jobs[c][0], "time": now()} for c, f in runs.items()}
            with LOCK:
                replace_file(self.dir / "significance.json", lambda f: json.dump(done, f))
                return self.significance_state()

    def rerate_state(self):
        """固定抽 10 首已評完的歌重評，不顯示原本分數"""
        full = [r for r in self.rows("ratings") if all(r[c] for c in CONTEXTS)]
        done = self.rows("rerate")
        old = {r["track_id"] for r in done}
        # 用歌曲 ID 的雜湊值排序：看起來隨機，但每次順序都一樣；已重評的一定保留
        order = lambda r: hashlib.sha256(r["track_id"].encode()).hexdigest()
        pick = sorted(full, key=lambda r: (r["track_id"] not in old, order(r)))[:10] if len(full) >= 10 else []
        pick.sort(key=order)
        latest = {(r["track_id"], r["context"]): r for r in done}
        diff = [abs(int(r["first"]) - int(r["second"])) for r in latest.values()]
        return {"songs": [{"track_id": r["track_id"], "track_name": r["track_name"], "artist": r["artist"],
                           "rated_at": r["updated_at"],
                           "ratings": {c: int(latest[(r["track_id"], c)]["second"]) if (r["track_id"], c) in latest else None
                                       for c in CONTEXTS}} for r in pick],
                "count": len(diff), "mae": sum(diff) / len(diff) if diff else None}

    def rerate(self, q):
        ctx, song = self.ctx(q), self.song(q)
        first = next((r[ctx] for r in self.rows("ratings") if r["track_id"] == song["track_id"]), "")
        if not first:
            raise UserError("這首歌還沒有第一次評分。")
        self.append("rerate", {**song, "context": ctx, "first": first, "second": self.score(q)})
        return self.rerate_state()

    def blind_state(self, ctx):
        rounds = [b for b in self.blind() if b["context"] == ctx]
        if not rounds:
            return {"items": []}
        b = rounds[-1]
        done = all(i["rating"] for i in b["items"])
        items = [{k: i[k] for k in ("title", "rating")} | ({"source": i["source"]} if done else {}) for i in b["items"]]
        out = {"items": items, "done": done, "created": b["created"], "rounds": len(rounds)}
        if done:
            out["summary"] = []
            for src in ("本系統", "YouTube Music", "隨機"):
                x = [i["rating"] for i in b["items"] if i["source"] == src]
                out["summary"].append({"source": src, "n": len(x), "mean": sum(x) / len(x), "hit": sum(v >= 4 for v in x) / len(x)})
        return out

    def blind_start(self, q):
        ctx = self.ctx(q)
        titles = [str(t).strip()[:200] for t in q.get("titles", []) if str(t).strip()]
        if len(titles) != 5 or len({t.lower() for t in titles}) != 5:
            raise UserError("請填入 5 首不同的 YouTube Music 推薦歌曲。")
        seen = {r["track_id"] for n in ("ratings", "feedback", "plays") for r in self.rows(n)}
        seen |= {s["track_id"] for s in self.rating_songs()}
        seen |= {i.get("track_id") for b in self.blind() for i in b["items"]}
        mine = model.recommend(self.trained(ctx), self.pool, seen, 5)
        chosen = {s["track_id"] for s in mine}
        rnd = random.SystemRandom()
        rand = rnd.sample([s for s in self.pool if s["track_id"] not in seen | chosen], 5)
        items = [{"source": src, "track_id": s["track_id"], "title": f"{s['track_name']} - {s['artist']}", "rating": None}
                 for src, group in (("本系統", mine), ("隨機", rand)) for s in group]
        items += [{"source": "YouTube Music", "track_id": None, "title": t, "rating": None} for t in titles]
        rnd.shuffle(items)
        self.save_blind(self.blind() + [{"context": ctx, "created": now(), "items": items}])
        return self.blind_state(ctx)

    def blind_rate(self, q):
        ctx, rounds = self.ctx(q), self.blind()
        cur = [b for b in rounds if b["context"] == ctx]
        i = q.get("index")
        if not cur or not isinstance(i, int) or not 0 <= i < len(cur[-1]["items"]):
            raise UserError("找不到這首盲測歌曲。")
        if all(x["rating"] for x in cur[-1]["items"]):
            raise UserError("這一輪已經公布來源，不能再修改評分。")
        cur[-1]["items"][i]["rating"] = self.score(q)
        self.save_blind(rounds)
        return self.blind_state(ctx)

    # ---------- 檢查輸入 ----------
    def song(self, q):
        s = self.by_id.get(q.get("track_id"))
        if not s:
            raise UserError("資料集裡找不到這首歌。")
        return s

    @staticmethod
    def ctx(q):
        if q.get("context") not in CONTEXTS:
            raise UserError("情境不正確。")
        return q["context"]

    @staticmethod
    def score(q):
        v = q.get("value")
        if type(v) is not int or not 1 <= v <= 5:
            raise UserError("評分必須是 1 到 5。")
        return v

    def export(self, name):
        if name == "features":
            cols = ["track_id", "track_name", "artist", "track_genre", *model.FEATURES]
            rows = self.rating_songs()
        elif name == "ratings":
            cols, rows = RATING_COLS, self.rows("ratings")
        elif name in LOG_COLS:
            cols, rows = LOG_COLS[name], self.rows(name)
        elif name == "blind":
            cols = ["context", "created", "title", "source", "rating"]
            # 還沒評完的那一輪不匯出，避免提早看到來源
            rows = [{**i, "context": b["context"], "created": b["created"]} for b in self.blind()
                    if all(i["rating"] for i in b["items"]) for i in b["items"]]
        else:
            return None
        f = io.StringIO()
        w = csv.DictWriter(f, cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
        return ("\ufeff" + f.getvalue()).encode("utf-8")


def make_handler(store, port):
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    posts = {"rate": store.rate, "songs": store.add_song, "recommend": store.recommend, "play": store.play,
             "feedback": store.feedback, "rerate": store.rerate, "blind/start": store.blind_start, "blind/rate": store.blind_rate,
             "significance": store.significance_run}

    class Handler(BaseHTTPRequestHandler):
        def send(self, body, kind="application/json; charset=utf-8", status=200, extra=()):
            if not isinstance(body, bytes):
                body = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            for k, v in (("Content-Type", kind), ("Content-Length", str(len(body))), ("Cache-Control", "no-store"), *extra):
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def run(self, fn, lock=LOCK):
            if self.headers.get("Host") not in hosts:
                return self.send({"error": "拒絕連線"}, status=403)
            try:
                with lock:
                    out = fn()
                self.send(out)
            except UserError as e:
                self.send({"error": str(e)}, status=400)
            except (ValueError, KeyError, TypeError) as e:
                self.log_error("%r", e)
                self.send({"error": "資料格式不正確。"}, status=400)

        def do_GET(self):
            url = urllib.parse.urlparse(self.path)
            q = {k: v[0] for k, v in urllib.parse.parse_qs(url.query).items()}
            if url.path == "/":
                return self.send((ROOT / "static" / "index.html").read_bytes(), "text/html; charset=utf-8")
            if url.path.startswith("/export/") and self.headers.get("Host") in hosts:
                name = url.path[8:].removesuffix(".csv")
                with LOCK:
                    body = store.export(name)
                if body:
                    fn = ("DEMO_" if store.demo else "") + name + ".csv"
                    return self.send(body, "text/csv; charset=utf-8", extra=[("Content-Disposition", f'attachment; filename="{fn}"')])
            gets = {"/api/state": store.state, "/api/search": lambda: store.search(q.get("q", "")),
                    "/api/analysis": lambda: store.analysis(store.ctx(q)), "/api/rerate": store.rerate_state,
                    "/api/significance": store.significance_state,
                    "/api/blind": lambda: store.blind_state(store.ctx(q))}
            if url.path in gets:
                return self.run(gets[url.path])
            self.send({"error": "找不到頁面"}, status=404)

        def do_POST(self):
            fn = posts.get(self.path.removeprefix("/api/"))
            origin = self.headers.get("Origin")
            if not fn or self.headers.get("Content-Type") != "application/json" or (origin and origin[7:] not in hosts):
                return self.send({"error": "拒絕連線"}, status=403)
            raw = self.rfile.read(min(int(self.headers.get("Content-Length") or 0), 100_000))

            def go():
                q = json.loads(raw)
                if not isinstance(q, dict):
                    raise ValueError
                return fn(q)
            self.run(go, contextlib.nullcontext() if fn == store.significance_run else LOCK)

        def log_message(self, fmt, *args):
            if args and str(args[1:2]).find("20") < 0:
                super().log_message(fmt, *args)

    return Handler


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--demo", action="store_true", help="用模擬評分試玩")
    p.add_argument("--port", type=int)
    a = p.parse_args()
    port = a.port or (8766 if a.demo else 8765)
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(Store(a.demo), port))
    print(f"已啟動：http://127.0.0.1:{port}  （按 Control+C 結束）", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

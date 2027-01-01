"""系統流程測試（用暫存資料夾，不會碰到真實評分）。執行：python3 test_app.py"""
import json
import pathlib
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from unittest import mock
from http.server import ThreadingHTTPServer

import app


class Flow(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.s = app.Store.__new__(app.Store)
        self.s.demo, self.s.dir = True, pathlib.Path(self.tmp.name)
        self.s.pool, self.s.base = app.read_csv(app.DATA / "pool.csv"), app.read_csv(app.DATA / "rating_songs.csv")
        self.s.catalog = app.read_csv(app.DATA / "catalog.csv")
        self.s.by_id = {x["track_id"]: x for x in self.s.catalog + self.s.pool + self.s.base}

    def tearDown(self):
        self.tmp.cleanup()

    def test_empty_then_rate(self):
        self.assertTrue(all(v is None for x in self.s.state()["songs"] for v in x["ratings"].values()))
        with self.assertRaises(app.UserError):
            self.s.recommend({"context": "rank"})
        for i, x in enumerate(self.s.base[:10]):
            self.s.rate({"track_id": x["track_id"], "context": "rank", "value": i % 5 + 1})
        self.s.rate({"track_id": self.s.base[0]["track_id"], "context": "rank", "value": 5})     # 改分不會變兩筆
        self.assertEqual(len(self.s.rows("ratings")), 10)
        self.assertEqual(self.s.state()["songs"][0]["ratings"], {"rank": 5, "farm": None, "study": None})
        self.assertEqual(len(self.s.recommend({"context": "rank"})["songs"]), 10)
        with self.assertRaises(app.UserError):
            self.s.recommend({"context": "study"})

    def test_same_ratings_do_not_crash(self):
        for x in self.s.base[:12]:
            self.s.rate({"track_id": x["track_id"], "context": "rank", "value": 3})
        self.s.analysis("rank")

    def test_feedback_changes_model_but_not_analysis(self):
        self.s.simulate()
        first = self.s.recommend({"context": "rank"})["songs"]
        before = self.s.analysis("rank")["eval"]
        w = self.s.trained("rank", True)["w"]
        for x in first[:5]:
            self.s.feedback({"track_id": x["track_id"], "context": "rank", "value": 1, "predicted": x["score"]})
        self.assertNotEqual(w, self.s.trained("rank", True)["w"])
        self.assertEqual(before, self.s.analysis("rank")["eval"])
        again = {x["track_id"] for x in self.s.recommend({"context": "rank"})["songs"]}
        self.assertFalse(again & {x["track_id"] for x in first[:5]})

    def test_blind(self):
        self.s.simulate()
        t = [f"歌 {i}" for i in range(5)]
        with self.assertRaises(app.UserError):
            self.s.blind_start({"context": "rank", "titles": t[:4]})
        b = self.s.blind_start({"context": "rank", "titles": t})
        self.assertEqual(len(b["items"]), 15)
        self.assertNotIn("source", json.dumps(b))                       # 評完前不洩漏來源
        self.assertEqual(self.s.export("blind").count(b"\n"), 1)
        for i in range(15):
            b = self.s.blind_rate({"context": "rank", "index": i, "value": i % 5 + 1})
        self.assertEqual([x["n"] for x in b["summary"]], [5, 5, 5])
        with self.assertRaises(app.UserError):
            self.s.blind_rate({"context": "rank", "index": 0, "value": 5})

    def test_rerate(self):
        self.s.simulate()
        ids = [x["track_id"] for x in self.s.rerate_state()["songs"]]
        self.assertEqual(len(ids), 10)
        old = int(next(r["rank"] for r in self.s.rows("ratings") if r["track_id"] == ids[3]))
        out = self.s.rerate({"track_id": ids[3], "context": "rank", "value": 5 if old < 3 else 1})
        self.assertEqual({x["track_id"] for x in out["songs"]}, set(ids))
        self.assertEqual(out["mae"], abs(old - (5 if old < 3 else 1)))

    def test_significance_cache(self):
        self.s.simulate()
        with mock.patch.object(app.significance, "ROUNDS", 19):
            self.assertFalse(self.s.significance_state()["ready"])
            keys = {c: self.s.significance_key(c) for c in app.CONTEXTS}
            fake = {c: {"key": k, "p": .01, "p_hit": .04, "gain": .2, "hit_gain": .1, "null": [0], "rounds": 19, "n": 40}
                    for c, k in keys.items()}
            app.replace_file(self.s.dir / "significance.json", lambda f: json.dump(fake, f))
            s = self.s.significance_state()
            self.assertTrue(s["ready"])
            self.assertAlmostEqual(s["results"]["rank"]["p_holm"], .03)
            x = self.s.rows("ratings")[0]
            self.s.rate({"track_id": x["track_id"], "context": "rank", "value": 6 - int(x["rank"]) if x["rank"] != "3" else 1})
            s = self.s.significance_state()                 # 改了評分，舊結果就失效
            self.assertFalse(s["ready"])
            self.assertNotIn("rank", s["results"])

    def test_http_guard(self):
        srv = ThreadingHTTPServer(("127.0.0.1", 0), None)
        port = srv.server_port
        srv.RequestHandlerClass = app.make_handler(self.s, port)
        threading.Thread(target=srv.serve_forever, daemon=True).start()

        def call(path, body=None, **h):
            r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", body, {k.replace("_", "-"): v for k, v in h.items()})
            try:
                with urllib.request.urlopen(r) as x:
                    return x.status
            except urllib.error.HTTPError as e:
                e.close()
                return e.code
        J = {"Content_Type": "application/json"}
        self.assertEqual(call("/api/state"), 200)
        self.assertEqual(call("/api/state", Host="evil.example"), 403)
        self.assertEqual(call("/api/rate", b"{}", Origin="http://evil.example", **J), 403)
        self.assertEqual(call("/api/rate", b"not json", **J), 400)
        self.assertEqual(call("/api/rate", b'{"track_id":"x","context":"rank","value":3}', **J), 400)
        self.assertEqual(call("/export/ratings.csv"), 200)
        self.assertEqual(call("/../app.py"), 404)
        srv.shutdown()
        srv.server_close()


if __name__ == "__main__":
    unittest.main()

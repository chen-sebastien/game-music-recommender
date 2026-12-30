"""從公開資料集整理出：候選歌庫、40 首評分歌曲、可搜尋的完整目錄。

用法：python3 prepare_data.py            （只需執行一次；重跑不會動到你的評分）
資料來源：Hugging Face maharshipandya/spotify-tracks-dataset
"""
import concurrent.futures as cf
import json
import pathlib
import time
import urllib.error
import urllib.request

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).parent
DATA = ROOT / "data"
FEATURES = ["tempo", "energy", "valence", "danceability", "acousticness", "instrumentalness"]
# 曲風: (分類, 單曲人氣門檻, 歌手知名度門檻, 候選歌上限, 評分歌曲數)
# 人氣是 Spotify 的全球分數 0～100。華語歌整體偏低，所以門檻另外設。
# study（lo-fi）沒有知名歌手，只收單曲人氣 50 以上的，當候選歌但不放進 40 首評分歌。
PLAN = {
    "mandopop": ("華語", 50, 56, 80, 8), "cantopop": ("華語", 50, 55, 20, 2),
    "j-pop": ("日韓", 55, 60, 35, 3), "j-rock": ("日韓", 55, 60, 20, 1),
    "anime": ("日韓", 55, 60, 35, 3), "k-pop": ("日韓", 65, 65, 35, 3),
    "edm": ("電子", 60, 60, 40, 3), "electronic": ("電子", 55, 60, 30, 2), "house": ("電子", 60, 60, 20, 1),
    "dubstep": ("電子", 50, 60, 20, 1), "drum-and-bass": ("電子", 50, 58, 20, 1),
    "pop": ("西洋", 65, 65, 30, 2), "rock": ("西洋", 65, 65, 25, 2), "hip-hop": ("西洋", 65, 65, 25, 2),
    "metal": ("西洋", 65, 65, 20, 1),
    "ambient": ("輕音樂", 55, 60, 25, 2), "piano": ("輕音樂", 55, 60, 20, 1), "classical": ("輕音樂", 55, 60, 15, 1),
    "new-age": ("輕音樂", 50, 57, 15, 1), "study": ("輕音樂", 50, 0, 16, 0),
}
MISLABELED = {"Fetty Wap"}   # 自動規則漏掉、人工確認標錯的歌手
LANGUAGE = {"華語"}          # 這些分類的歌名或歌手要含漢字，或歌手有其他漢字歌名


def available(track_id):
    """用 Spotify 公開的 oEmbed 確認歌曲還能嵌入播放。True / False / None(無法判斷)"""
    url = f"https://open.spotify.com/oembed?url=https://open.spotify.com/track/{track_id}"
    for wait in (0, 2, 5):
        time.sleep(wait)
        try:
            with urllib.request.urlopen(url, timeout=15) as r:
                return r.status == 200
        except urllib.error.HTTPError as e:
            if e.code in (400, 404):
                return False
        except OSError:
            pass
    return None


def main():
    d = pd.read_csv(DATA / "source" / "dataset.csv", index_col=0).dropna()
    d = d[(d.tempo > 0) & d.duration_ms.between(90_000, 420_000) & (d.speechiness < 0.66)]
    d = d[~d.track_name.str.contains(r"christmas|xmas|santa|jingle|聖誕|クリスマス", case=False)]
    d["artist"] = d.artists.str.split(";").str[0]
    d["key"] = d.track_name.str.lower().str.replace(r"\s*[-(\[（《].*$", "", regex=True) + "|" + d.artist.str.lower()

    keep = ["track_id", "track_name", "artist", "track_genre", "popularity"] + FEATURES
    catalog = d.sort_values("popularity", ascending=False).drop_duplicates("track_id")[keep]
    catalog.to_csv(DATA / "catalog.csv", index=False)

    # 歌手知名度 = 該歌手最紅 3 首歌的平均人氣（不足 3 首時打 85 折，避免一曲歌手偏高）
    uniq = d.sort_values("popularity", ascending=False).drop_duplicates("key")
    fame = uniq.groupby("artist").popularity.agg(lambda x: x.nlargest(3).mean() if len(x) >= 3 else x.max() * 0.85)
    d["artist_fame"] = d.artist.map(fame).round(1)
    han = d.track_name.str.contains(r"[\u4e00-\u9fff]") & ~d.track_name.str.contains(r"[\u3040-\u30ff]")
    chinese = set(d[han & d.track_genre.isin(["mandopop", "cantopop"])].artist)

    # 資料集的日韓曲風混入歐美歌手（例如 Jack Harlow 被標成 k-pop），
    # 所以要求該歌手至少七成的標籤屬於亞洲曲風。
    asian = d.track_genre.isin(["j-pop", "j-rock", "j-idol", "j-dance", "anime", "k-pop", "mandopop", "cantopop"])
    asian_share = asian.groupby(d.artist).mean()

    # 候選歌庫：過人氣與知名度門檻後，依人氣排序；同一歌手在同曲風最多 5 首
    used, parts = set(), []
    for g, (group, min_pop, min_fame, limit, _) in PLAN.items():
        x = d[(d.track_genre == g) & ~d.key.isin(used) & (d.popularity >= min_pop) & (d.artist_fame >= min_fame)]
        if group in LANGUAGE:
            x = x[x.artist.isin(chinese)]
        if group == "日韓":
            x = x[(x.artist.map(asian_share) >= 0.7) & ~x.artist.isin(chinese | MISLABELED)]
        if group == "輕音樂":
            x = x[x.instrumentalness > 0.5]
        x = x.sort_values("popularity", ascending=False).drop_duplicates("key")
        x = x[x.groupby("artist").cumcount() < 5].head(limit)
        used |= set(x.key)
        parts.append(x)
    pool = pd.concat(parts).drop_duplicates("track_id")
    cache_file = DATA / "source" / "playable.json"       # 查過的歌不重查
    cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    todo = [i for i in pool.track_id if i not in cache]
    with cf.ThreadPoolExecutor(4) as ex:
        cache.update({i: ok for i, ok in zip(todo, ex.map(available, todo)) if ok is not None})
    cache_file.write_text(json.dumps(cache))
    pool["ok"] = [cache.get(i) for i in pool.track_id]
    print("可播放檢查：", pool.ok.value_counts(dropna=False).to_dict())
    pool = pool[pool.ok.ne(False)]
    pool["group"] = pool.track_genre.map({g: p[0] for g, p in PLAN.items()})

    # 評分歌曲：每個曲風只看「單曲人氣 + 歌手知名度」最高的 12 位歌手各一首，
    # 再逐一挑離已選歌曲最遠的，兼顧「你可能聽過」和「特徵夠分散」。
    z = (pool[FEATURES] - pool[FEATURES].mean()) / pool[FEATURES].std(ddof=0)
    pool["known"] = pool.popularity + pool.artist_fame
    chosen, artists = [], set()
    for g, plan in PLAN.items():
        for _ in range(plan[4]):
            x = pool[(pool.track_genre == g) & ~pool.artist.isin(artists)].sort_values("known", ascending=False)
            idx = list(x.drop_duplicates("artist").head(12).index)
            dist = [min((np.linalg.norm(z.loc[i] - z.loc[c]) for c in chosen), default=0) for i in idx]
            chosen.append(idx[int(np.argmax(dist))])
            artists.add(pool.artist[chosen[-1]])
    out = ["track_id", "track_name", "artist", "track_genre", "group", "popularity", "artist_fame"] + FEATURES
    pool[out].to_csv(DATA / "pool.csv", index=False)
    pool.loc[chosen, out].sample(frac=1, random_state=7).to_csv(DATA / "rating_songs.csv", index=False)
    print(f"目錄 {len(catalog)} 首｜候選歌庫 {len(pool)} 首｜評分歌曲 {len(chosen)} 首")


if __name__ == "__main__":
    main()

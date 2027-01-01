# 情境音樂推薦系統

依照「競技排位／休閒刷圖／讀書」三種情境，從 529 首候選歌中推薦適合的音樂。

## 下載
```bash
git clone https://github.com/chen-sebastien/game-music-recommender.git
cd game-music-recommender
python3 app.py
```

## 開啟
- **正式使用**：雙擊 `start.command`，或執行 `python3 app.py`，再開 http://127.0.0.1:8765
- **試玩**：`python3 app.py --demo`，再開 http://127.0.0.1:8766。評分是模擬的，**不可放進報告**。

只需要 Python 3。播放器需要網路；未登入 Spotify 時可能只有 30 秒試聽。

## 使用順序
1. **評分**：聽 40 首，對三個情境各打 1～5 分。
2. **推薦播放**：選情境產生歌單，聽完打分，之後的推薦會跟著更新。
3. **分析**：誤差、權重、歌曲地圖、手算範例。
4. **實測**：和 YouTube Music、隨機挑歌做盲測；隔至少兩天重評 10 首。

## 方法
| 步驟 | 內容 | 課本 |
|---|---|---|
| 資料矩陣 | 每首歌 6 個特徵，標準化後組成 X | 2.1 |
| 學偏好 | 解 (XᵀX + λI)w = Xᵀ(r − 平均) | 1.2、5.4 |
| λ 的作用 | XᵀX 的特徵值都 ≥ 0，加上 λ > 0 後全為正，保證可逆 | 7.1、7.3 |
| 預測 | 平均 + 歌曲向量與 w 的內積 | 5.1 |
| 對照方法 | 餘弦相似度加權 | 5.1 |
| 歌曲地圖 | 相關矩陣正交對角化，取最大的兩個特徵值方向 | 7.3 |
| 顯著性 | 評分隨機打亂 999 次的置換檢定，三個情境用 Holm 法校正 | 課外 |
| 驗證 | 5 折交叉驗證重複 5 次，λ 只在訓練資料裡選 | 課外 |

分析頁只用 40 首（加上你自行加入）的原始評分，不混入推薦後的回饋，因為回饋的歌是系統挑的，會讓結果偏高。

## 選歌規則
人氣與歌手知名度門檻寫在 `prepare_data.py` 的 `PLAN`。知名度是該歌手最紅 3 首歌的平均人氣。
40 首評分歌每位歌手只出現一次，從各曲風最知名的 12 位歌手中挑特徵差異大的。

## 資料來源與限制
- 特徵：Hugging Face `maharshipandya/spotify-tracks-dataset`（資料來自 Spotify Web API，授權標示為 BSD）。
  連結：https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset
- `data/` 已附整理好的清單，不必下載原始檔。想自己重新整理時：
  ```bash
  mkdir -p data/source
  curl -L -o data/source/dataset.csv https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset/resolve/main/dataset.csv
  pip install numpy pandas
  python3 prepare_data.py
  ```
- 資料約到 2022 年；人氣是全球分數，不等於台灣的人氣，也不代表某情境下大家常聽。
- 曲風標籤有錯，已用規則修正日韓類，其他類別仍可能有誤。
- 評分只來自一個人，結論不能推論到其他人。
- 線性模型假設特徵越高（或越低）越好，無法表達「中等最好」。

## 檔案
`linalg.py` 線性代數運算｜`model.py` 推薦模型｜`significance.py` 顯著性檢定｜`app.py` 系統｜`static/index.html` 介面｜`prepare_data.py` 整理資料
`test_model.py` 與 NumPy 核對（需安裝 NumPy）｜`test_app.py` 系統流程測試｜`test_significance.py` 顯著性檢定測試
`data/my/` 你的評分（不會上傳到 GitHub，請備份）｜`data/demo/` 模擬資料

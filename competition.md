# コンペ情報(Kaggleのオーバービューをここに貼る。Claudeはまずこのファイルを読む)

- コンペ: Predicting Employee Attrition (Playground Series S6E12)
- URL: https://www.kaggle.com/competitions/playground-series-s6e12
- 種類: 表形式の二値分類(予測するのは attrition=離職 の確率)
- 評価指標: ROC-AUC(予測確率と実際のラベルの間)
- 提出形式: ヘッダー付きCSV。列は `id,attrition`(attrition は確率)
- 期間: 2026-12-01 開始 / 2026-12-31 23:59 UTC 締切(日本時間 2027-01-01 08:59。参加・チーム統合・最終提出とも同じ)
- データ: 合成データ(実データから生成)。実データとの分布のズレに注意
- 賞: Kaggleグッズ(学習目的が中心)

## 確認すること(EDAで埋める)
- attrition の値の種類(陽性ラベルはどれか)→ configの `positive`(参加者の公開コードでは `Yes`/`No`。自分のデータでは未確認)
- 欠損・カテゴリ列・外れ値

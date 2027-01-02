# コンペ情報(Kaggleのオーバービューをここに貼る。Claudeはまずこのファイルを読む)

- コンペ: Predicting Employee Attrition (Playground Series S6E12)
- URL: https://www.kaggle.com/competitions/playground-series-s6e12
- 種類: 表形式の二値分類(予測するのは attrition=離職 の確率)
- 評価指標: ROC-AUC(予測確率と実際のラベルの間)
- 提出形式: ヘッダー付きCSV。列は `id,attrition`(attrition は確率)
- 期間: 2026-12-01 開始 / 2026-12-31 23:59 UTC 締切(日本時間 2027-01-01 08:59。参加・チーム統合・最終提出とも同じ)
- データ: 合成データ(実データから生成)。実データとの分布のズレに注意
- 賞: Kaggleグッズ(学習目的が中心)
- 元データ: Employee Attrition & HR Analytics 2026 Dataset(分布は近いが同一ではない)
- ラベル: `Yes` / `No`(公式Dataページ)→ configの `positive` は `"Yes"`
- 行数: test 299,867(公式)/ train 699,689

## カラム(27特徴量。train.csvで確認済み)
- 数値(20): age, job_level, monthly_income, stock_option_level, salary_hike_pct, years_at_company, total_working_years, years_since_promotion, num_prior_companies, commute_minutes, overtime_hours_per_week, business_travel_days_per_year, training_hours, manager_support_score, burnout_score, engagement_score, work_life_balance_score, performance_rating, last_review_score, perceived_ai_job_risk
- カテゴリ(7): gender, marital_status, education_level, department, job_role, work_mode, uses_ai_tools_at_work

## 確認すること(EDAで埋める)
- 欠損: train/testともなし(確認済み)
- 陽性(Yes)の割合: 17.79%(確認済み)
- 外れ値: 箱ひげ図で確認済み(問い7)。多い列でも約6%で、範囲はどれも現実的

## 最終結果(締切後、2027-01-02確認)
- **1,540位 / 3,512チーム(上位 約44%)**。最終スコア(非公開LB)0.83781、1位は0.83952
- 公開LBの時点では約1,694〜1,704位

## 提出の記録
| 提出 | 中身 | CV | 公開LB | 非公開LB |
|---|---|---|---|---|
| 1 | exp_001(LightGBM ベースライン) | 0.83503 | 0.83678 | 0.83663 |
| 2 | exp_008(LightGBM) | 0.83641 | 0.83803 | 0.83769 |
| 3 | ブレンド: exp_008 60% + exp_015 40% | 0.83659 | 0.83805 | 0.83781 |

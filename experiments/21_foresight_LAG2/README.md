# Experiment 21: 31時点・15step刻みの目的・行動予測

実験20の目的・行動予測を、注釈で選んだ時点から試合全体の移動窓へ変更する。
入力は **31時点（30遷移・6秒）**、開始はstep 0、移動幅は **15step（3秒）**。
`n=1`を固定し、20で使った **gpt-5.6-sol / reasoning_effort=medium** のみをBatch APIで実行する。
各窓1回、過去の回答を引き継がない独立リクエスト。4機それぞれの目的と行動を英語1文・55語以内のJSONで返す。

## 時間の定義

入力末尾をcとすると、20と同じ`n=c−T=1`なので **T=c−1**。
対象区間は **[T,T+30]**。最初の1遷移を観測済みで、残り29遷移を予測する。
20のn=1は32時点だったが、今回はユーザー指定に従って31時点へ変更し、入力を[T−29,T+1]とする。

| 窓 | 入力 | T | 目的・行動の対象区間 |
|---|---|---|---|
| 1 | 0〜30 | 29 | 29〜59 |
| 2 | 15〜45 | 44 | 44〜74 |
| 3 | 30〜60 | 59 | 59〜89 |
| 19 | 270〜300 | 299 | 299〜329 |
| 20 | 285〜315 | 314 | 314〜344 |
| 21 | 300〜330 | 329 | 329〜359 |

データは`13_LAG/data/processed/mhi_v1.3_ic100601_win.csv`。完全な行動記録は0〜340。
**21窓×1モデル×1回＝21リクエスト**。
31時点が揃う入力窓を全て採用し、入力不足の315〜345、330〜360は除外する。
15step刻みを維持し、310〜340のように末尾へずらした窓は追加しない。
内部に欠測がある窓も切り詰めず除外し、`excluded_windows.json`に理由を保存する。

予測対象の後続記録が不足する末尾2窓も送信する。利用可能な記録と不足stepは評価用メタデータに保存し、モデル入力へ含めない。
完全な後続記録がある19窓と、部分評価となる2窓を区別する。入力データは常にcutoff以下のみ。

## 20・19からの引き継ぎ

- 20のsystem/userテンプレートを本文変更なしで採用。出典・ハッシュ・空の差分を`prompts/sliding_n1_v1/changes/`に保存。
- 19の試合全体を移動窓で走査する方式を参考に、31時点・15step刻みで予測する。ゲート判定、3秒の採否条件、選択肢分類は設けない。
- 17のBatch送信・回収・復旧・形式解析、18の入力整形、13のログ読み込みを利用する。
- 入力窓の選択に注釈を使わず、n=-1/30や他モデルの比較も行わない。

## 操作

リポジトリルートから実行する。`plan/status/export`はオフライン。

```sh
.venv/bin/python experiments/21_foresight_LAG2/run.py plan --run sliding_n1_v1

# OPENAI_API_KEYを設定した環境で送信。未設定の場合は端末上の非表示入力。
.venv/bin/python experiments/21_foresight_LAG2/run.py execute --run sliding_n1_v1

# 送信済みBatchの回答を回収。新しいBatchは送信しない。
.venv/bin/python experiments/21_foresight_LAG2/run.py collect --run sliding_n1_v1

# ローカルの回答からCSVとHTMLを更新。
.venv/bin/python experiments/21_foresight_LAG2/run.py status --run sliding_n1_v1
.venv/bin/python experiments/21_foresight_LAG2/build_results_viewer.py --run sliding_n1_v1
```

`execute/collect --wait --poll-seconds 30`で完了まで待機できる。
`execute`を再実行しても既知Batchを再送しない。送信状態が不確定な場合は自動再送を止め、既知のBatch IDを`adopt --job JOB --batch-id BATCH_ID`で復旧できる。
計画時に送信本文・設定・コード・元データのハッシュを固定し、送信前に検証する。
変更した設定・プロンプトを使う場合は別runを作る。同名runへの異なる計画の上書きは拒否する。

閲覧先は`results/sliding_n1_v1/report/review.html`。入力窓を選択して4機の回答・入力全文・生応答・評価範囲を確認できる。
`report/forecasts.csv`は全回答、`report/review_template.csv`は機体別の人手評価用。後者の既存内容は再生成で上書きしない。
17の共通処理が作る`evaluation/`は汎用エクスポートで、21の結果正本は`report/`。

## 検証と評価上の制約

```sh
.venv/bin/python -m pytest experiments/21_foresight_LAG2/tests -q
```

窓境界、入力末尾より未来の記録の不使用、内部欠測、末尾の評価範囲、Batchの送信・回収と再送防止を検証する。
JSON形式・語数・参考文数を出力するが、行動一致や目的の正しさは人手評価が必要。
同一試合の重なる21窓であり、独立した21試合や反復実験として扱わない。
Batch処理時間からオンラインの応答遅延は評価しない。

Batchの入出力仕様: https://developers.openai.com/api/reference/python/resources/batches/methods/create

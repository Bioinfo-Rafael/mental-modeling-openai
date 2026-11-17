# Experiment 22: 僚機との役割分担

20の `targets_v1` と同じ試合、注釈時点、状態・行動・ミサイルの入力形式を使う。対象区間は固定の `[T,T+30]`（30遷移・6秒）。モデルは **gpt-5.6-sol**、`reasoning_effort=medium`、各条件1回。完全な61時点を持つ6注釈について **n=1とn=30の12リクエスト**を作る。T=311は完全な後続記録がないため共通して除外する。

| 条件 | 入力 | 位置づけ |
|---|---|---|
| n=1 | `[T-30,T+1]`、32時点 | 最初の1遷移を観測した時点の予測 |
| n=30 | `[T-30,T+30]`、61時点 | 後続情報を含む同一区間の参照記述 |

出力は `Team A` と `Team B` の2つの英語文字列を持つJSON。各チームの両機の動き、共通目的、役割分担を明示する。囮、援護、挟み撃ちなどは記録が支持する場合に限り述べ、分担が識別できなければその限界を述べる。各チーム1〜2文、100語以内。n=30は正解や未来予測の成功とは扱わない。注釈ラベルはプロンプトに含めない。

## API送信

リポジトリルートで実行する。`cooperation_v1` のdry runと送信用Batch JSONLは作成済みなので、送信前に `plan` を再実行する必要はない。次の `execute` は保存済みの12リクエストをOpenAI Batch APIへ送信し、`--wait` を付けた場合は30秒ごとに完了を確認して回答を回収する。

```sh
cd /Users/cls-lab/Git/Matsuo/mental-modeling-openai
.venv/bin/python experiments/22_cooperation_LAG/run.py execute --run cooperation_v1 --wait --poll-seconds 30
```

環境変数 `OPENAI_API_KEY` が設定されていない場合、端末に `OpenAI API key:` と表示されるので、キーを入力する。入力文字は画面に表示されない。実行にはAPIの利用料金が発生する。送信前に入力を確認する場合は `results/cooperation_v1/report/review.html` を開く。

送信だけ行って後で回収する場合は、`--wait` を外して `execute` し、続けて以下を実行する。`collect` は新規Batchを送信しない。`status` はAPIを呼ばず、保存済みの回答からCSVとHTMLを更新する。

```sh
.venv/bin/python experiments/22_cooperation_LAG/run.py collect --run cooperation_v1 --wait --poll-seconds 30
.venv/bin/python experiments/22_cooperation_LAG/run.py status --run cooperation_v1
```

結果は `results/cooperation_v1/report/review.html` と `report/cooperation.csv` に出力する。APIへの送信・回収記録は同じrunの `api/` に保存する。未完了時に `execute` や `collect` を再実行しても、既知のBatchは再送しない。

## dry run

プロンプトをAPI送信前に修正した場合は、旧dry runの保存先を整理してから次のコマンドで新しい入力全文・送信用JSONL・閲覧HTMLを作成する。`plan` はAPIを呼ばない。

```sh
.venv/bin/python experiments/22_cooperation_LAG/run.py plan --prompt-variant cooperation_v1
```

プロンプトの版ごとに `prompts/<版名>/` と `configs/<版名>.json` を作り、`results/<版名>/` にdry runとAPI記録をまとめる。版名は英小文字で始まる英小文字・数字・アンダースコアを使用する。各版の `changes/` に比較元の本文、diff、hashと変更理由を置く。API送信前の修正は同じ版のdry runを作り直す。API送信後の変更は新しい版へ保存する。異なる計画で同名runを上書きしようとすると停止する。必要なら同じ版を `--run <別名>` で独立して計画できる。新しい版の設定やプロンプトの追加だけでは既存runの送信を妨げない。

`results/cooperation_v1/prompts/` に入力全文とプロンプト・比較差分、`api/batch/*.input.jsonl` に送信用JSONL、`api/` に送信・回収記録、`report/review.html` に両条件の閲覧結果を置く。`report/cooperation.csv` は機械可読な回答、`report/review_template.csv` は手動評価用。後者は再出力で上書きしない。

`cooperation_v1` は20の `targets_v1` の指示をできるだけ残し、チームの役割分担と2チームJSONへの変更箇所を限定した版。比較差分は `prompts/cooperation_v1/changes/system.diff` に保存する。

## 回答の日本語訳

回収済みの12条件・A/B各チームの全24回答を `results/cooperation_v1/report/translations_ja.json` に原文と対応付けて保存する。`build_japanese_report.py` は原文のハッシュと各回答の一致を確認し、`report/review_ja.html` と `report/cooperation_ja.csv` を再生成する。HTMLでは各訳文の下に英語原文を併記する。

`22_cooperation_LAG.xlsx` は「LLM原文」「日本語訳」の2シートで、各シートの列は `timestep`, `A`, `B`。同じtimestepにn=1とn=30があるため、1列目に `46 (n=1)` のように条件も記す。原文シートのA/B列はモデルが出力した英語のチーム別本文、訳文シートはその日本語訳とする。訳文はモデルの推測と不確実性を保持し、内容の正誤を評価したものではない。

送信状態が不確定なときは既存の復旧機構で停止する。`adopt --job JOB --batch-id BATCH_ID` で既知のBatchを採用できる。

## 検証と限界

```sh
.venv/bin/python -m pytest experiments/22_cooperation_LAG/tests -q
```

形式・語数・両機IDの有無は機械的に出力する。役割分担や共同目的の妥当性は人手評価が必要。各注釈は同一試合から取得されており、独立試合ではない。Batch処理時間はオンライン応答時間ではない。

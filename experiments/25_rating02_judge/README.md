# 実験25　配布版の意図翻訳文に対する人とJudgeの採点比較

[round_002の結果・採点基準・再実行手順](results/paired/round_002/README.md)

## 改訂版の採点（round_002）

配布済みの意図翻訳文33件を、①今していること、②理由、③狙う相手、④僚機との役割分担の順に採点する。1条件あたり132判定。人手との比較には、同じ33件・4項目の既存の人手採点を使う。

[採点LLM用の変更](configs/four_items.yaml)と[初回からのプロンプト差分](configs/four_items.diff)を参照。段階1〜5と条件付き回答は配布版を引き継ぐ。基準1・2では判定の前に訳文中の語句を抜き出し、結果CSVの `quotes` 列に項目別の配列として保存する。該当する記述がない欄は空配列になる。

リポジトリ直下で次を実行する。1行目はローカルでの計画作成、2行目は送信・回収、3行目は人手採点との比較。本文のみの既定の保存先は `results/text_only/round_002/`。

```bash
.venv/bin/python experiments/25_rating02_judge/run.py plan
.venv/bin/python experiments/25_rating02_judge/run.py batch-submit
.venv/bin/python experiments/25_rating02_judge/run.py compare
```

本文のみと座標付きを同時に評価する場合は3コマンドに `--condition paired` を付け、`plan` に `--trajectory-root <10試合を含むディレクトリ>` を指定する。66リクエストで264判定になる。

## 初回の採点（round_001）

以下は初回の条件・件数・操作の記録。保存済みの初回結果を現在のコードで比較するには、その条件の `round_001` を `--run-dir` で指定する。

人が採点した `rating-02` の33件について、既定の `text_only` 条件では意図翻訳文の「本文」だけを `gpt-6.1-sol` に渡す。各基準について日本語の評価理由と、1〜5の段階または「評価できない」「該当しない」を保存する。

- [採点基準のYAML](configs/judge.yaml) に、配布画面の16基準、条件付き回答、用語、共通の採点手順、補足規則R1〜R17を収録した。各段階の例文は `levels` の該当する条件の末尾に載せた。
- [採点対象のCSV](data/translations.csv) は1行が1件の意図翻訳文。エピソード、機体、時点、画面の「本文」「根拠」、その点で使う基準IDを収録した。Excelで日本語とセル内の改行を表示できるUTF-8 BOM付きCSVである。

## 本文のみ33件と航空機の座標付き33件をまとめて送る

`paired` は両条件の66件を1本のBatchで送信する。作成済みの計画を使うには、リポジトリ直下で次を実行する。送信時にAPIキーを非表示で入力する。送信後は同じキーで30秒ごとに状態を確認し、終了時に結果を回収する。中断した場合は `batch-poll --condition paired` でキーを再入力して再開できる。

```bash
.venv/bin/python experiments/25_rating02_judge/run.py batch-submit --condition paired
.venv/bin/python experiments/25_rating02_judge/run.py compare --condition paired
```

座標付きの33件には本文、対象機、採点時点、各機の位置を渡す。位置は元の `trajectory.csv` の北・東・上の3軸（m）で、採点時点を含む前後100ステップ、最大201時点分。1ステップは0.2秒。試合の端では実在する範囲に切り詰め、未参加機は省き、飛行終了後は `null` とする。ミサイルの記録と人手の採点は送信内容に含めない。後続の動きを参照できる基準に限り、採点画面が指定する後続区間と送信範囲の重なる部分を使うよう指示する。同じリクエスト内ではモデルが窓全体を読める。

各リクエストに、その本文の全項目の判定と理由が返る。回収後は `results/paired/round_001/judge_scores.csv` に両条件の計782判定を保存する。人手評価との比較表は同じディレクトリの `text_only/` と `aircraft_coordinates/` に分けて保存する。

送信計画を再作成するには、次のパスを10試合のフォルダが入ったディレクトリに置き換える。試合の取り違えと行の欠落を検出するため、全生存機の機体ID・ステップ・高度を採点画面と照合する。

```bash
.venv/bin/python experiments/25_rating02_judge/run.py plan --condition paired --trajectory-root "/path/to/strategy_instruction_scenario_v1"
```

## 本文のみを送る

`mental-modeling-openai` のリポジトリ直下で実行する。以下は今回の配布物から作成済みの実行計画を使う手順。送信時にはAPIキーを入力する。xlsxとの比較にはリポジトリの `estimation` オプション依存に含まれる `openpyxl` を使う。

```bash
.venv/bin/python experiments/25_rating02_judge/run.py batch-submit
.venv/bin/python experiments/25_rating02_judge/run.py compare
```

`batch-submit` がOpenAIのResponses Batchに送信する。実験24と同じ `/v1/responses` を使い、応答のJSON Schemaで基準ごとの回答の種類を指定する。`batch-poll` は完了まで待機し、取得後に基準ID、判定、理由を検査する。中断後は同じコマンドで回収を再開できる。送信済みの実行計画に再度 `batch-submit` を実行すると、保存済みのBatch IDで状態確認を再開する。作成要求の直後に中断してIDを保存できなかった場合は、該当するBatch IDを確認して `batch-poll --batch-id <ID>` で再開できる。アップロードしたファイルのIDが一致する場合だけ回収する。

### 配布ファイルからの再作成

配布ディレクトリの既定値は `~/Downloads/rating-02`。次の3コマンドはローカルだけで動く。

```bash
.venv/bin/python experiments/25_rating02_judge/run.py prepare
.venv/bin/python experiments/25_rating02_judge/run.py plan
.venv/bin/python experiments/25_rating02_judge/run.py compare --human-only
```

`prepare` は画面の `data/rubric.js`、`wording.js`、`bundle.js`、各エピソードから基準YAMLとCSVを再生成する。配布物を別の場所に置いた場合は `prepare` と `plan` に `--bundle <ディレクトリ>` を指定する。`compare` は配布ディレクトリ内の `20261127提出分_人手評価.xlsx` を読み、`--workbook <xlsx>` でも指定できる。

`plan` はCSVの全行を配布データと照合し、送信するJSONL、基準YAMLの写し、入力のハッシュと採点対象の一覧を保存する。基準を編集する場合は `prepare` の後に編集し、`plan --run-dir results/round_002` など新しい実行先を指定する。その回の送信・回収・比較にも同じ `--run-dir` を指定する。

## Judgeに渡す材料

E01〜E10の33件を1件ずつ、1本のBatchで送る。各リクエストに、その訳文に適用する全基準を指定する。開始点19件では11項目、変化点14件では13項目について、同じ応答に各項目の判定と日本語の理由が返る。33リクエストで計391判定。EXは練習用である。

**本文のみ（既定、`text_only`）**。モデルに渡す個別の試合資料は、CSVの「本文」と同じ文字列だけである。採点基準と共通の説明はシステム指示に入る。根拠欄、指示、前回の訳文、直前・後続の記録、人の評点は渡さない。本文だけで確認できる表現は採点し、判断に必要な記録が欠けていれば `cannot_judge` と理由を返す。人は採点画面の資料も見ているため、一致度には採点者と入力資料の両方の違いが含まれる。

**画面資料付き（従来の条件、`screen`）**。この条件を選ぶには `plan`、`batch-submit`、`batch-poll`、`compare` の各コマンドに `--condition screen` を付ける。各リクエストには本文・根拠、前回の訳文、指示、警報、履歴、画面のグラフの元数値と集計表を含める。採点に使える記録の範囲は基準によって異なる。

| 画面の基準 | 照合する資料 |
| --- | --- |
| 基準1「今していること」 | 本文と根拠。現在の行動がどこまで具体的に書かれているかを採点する。グラフでだけ確認できる動きは加点しない。 |
| 基準7「これからの計画」、基準12「外的要因の特定」など | 評価時点までの記録・指示・警報。基準12では前回の訳文も参照し、訳文が挙げた要因が記録にあるかを確かめる。 |
| 基準8「計画と後続区間の一致」、基準14「新しい計画と後続区間の一致」 | 評価時点より後の記録。開始点では基準8、変化点では基準14について、訳文に書かれた計画と実際の推移を照合する。 |

Judgeには動画の代わりに画面の時系列値と集計表を渡す。後続の記録は `followup` に分け、その記録を使用できる基準IDを明示した。ほかの基準は時点までの資料だけで先に採点するよう指示している。同一リクエスト内の全記録をモデルが読めるため、後続の情報が他の判定に影響する可能性は残る。人の点数と評価理由はローカルでの照合にだけ使う。

## 出力と一致度

本文のみの既定の保存先は [results/text_only/round_001/](results/text_only/round_001/)。画面資料付きの既存の計画と出力は [results/round_001/](results/round_001/) にある。

| ファイル | 内容 |
| --- | --- |
| `batch_input.jsonl`、`manifest.json`、`judge.yaml` | APIへ送るリクエスト、評価点・基準IDとの対応、使用した基準 |
| `judge_scores.csv` | 全件を回収したときの391判定。1行ごとに評価点、基準ID、モデル、判定、数値得点、日本語の理由を収録 |
| `collection_status.json` | 回収件数、欠落・重複・APIエラー。未完了時に回収できた判定は `judge_scores_partial.csv` に保存 |
| `human_judge_pairs.csv` | 同じ `event_id × criterion_id` に対する人とJudgeの点・理由、完全一致、点差（Judge−人）。3人分で1,173行 |
| `agreement.csv` | 基準別・全基準の、人対Judgeおよび人対人の完全一致率、二次の重み付きκ、有効件数。評価者別の組と全組合計を収録 |
| `human_agreement.csv` | `compare --human-only` で出す人同士の比較。今回のxlsxから作成済み |

一致率の分母は、同じ評価点・基準で双方が1〜5を選んだ組数（`numeric_pairs`）。数値以外の組数を `excluded` に、選択肢別の件数を左右の評価者ごとに記録する。κの計算に必要な2組がそろわない場合や、偶然に期待される不一致が0の場合は空欄になる。`pooled` は各人の判定をそのまま組にしてまとめた値である。3人の多数決は使わない。

今回の人同士の完全一致は、全基準で761/1,128組（67.5%）、基準1「今していること」で93/99組（93.9%）。この基準は人の99回答のうち96件が5点なので、一律に5点を付けた場合の一致率も96/99（97.0%）になる。

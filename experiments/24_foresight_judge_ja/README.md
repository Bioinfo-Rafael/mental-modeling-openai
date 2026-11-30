# 実験24　日本語回答の採点

最終版は「今何をしているか」に第3回、「なぜそうするか」に第2回の基準を採用した。採点用の `configs/working_judge.yaml` にも確定時点の内容を反映した。[確定版のYAML](configs/final_judge.yaml) ／ [差分と採用理由](results/final_rubric/README.md)

実験20の `n=30` 条件で、sol・terra・lunaが書いた回答のうちA0100・A0200を採点する。AとBはシミュレーションのチーム名。6区間 × 2機 × 3モデルで36回答となる。第3回は `gpt-6.1-sol` が各回答を4項目で採点する。[第3回の得点の境界と具体例](results/model_comparison_n+30_A0100_A0200_gpt-6.1-sol/round_003/rubric_changes.md)

| 回 | 基準 | 採点者 | 各モデルの保存先 |
|---|---|---|---|
| 001 | `pilot-5`、23項目 | `gpt-6.2-astra` | [sol](results/sol_n+30_A0100_A0200_astra/round_001/) ／ [terra](results/terra_n+30_A0100_A0200_astra/round_001/) ／ [luna](results/luna_n+30_A0100_A0200_astra/round_001/) |
| 002 | `ja-interval-text-v2`、3項目 | `gpt-6.1-sol` | [sol](results/sol_n+30_A0100_A0200_gpt-6.1-sol/round_002/) ／ [terra](results/terra_n+30_A0100_A0200_gpt-6.1-sol/round_002/) ／ [luna](results/luna_n+30_A0100_A0200_gpt-6.1-sol/round_002/) |
| 003 | `ja-interval-text-v3`、4項目 | `gpt-6.1-sol` | [sol](results/sol_n+30_A0100_A0200_gpt-6.1-sol/round_003/) ／ [terra](results/terra_n+30_A0100_A0200_gpt-6.1-sol/round_003/) ／ [luna](results/luna_n+30_A0100_A0200_gpt-6.1-sol/round_003/) |

第3回の144評定を集計した。[第2回との得点分布比較](results/model_comparison_n+30_A0100_A0200_gpt-6.1-sol/round_003/score_distributions_round_002_vs_003.png) ／ [採点理由を含む分析](results/model_comparison_n+30_A0100_A0200_gpt-6.1-sol/round_003/score_dispersion.md) ／ [比較図14枚のZIP](results/model_comparison_n+30_A0100_A0200_gpt-6.1-sol/round_003/comparison_pngs.zip)

第2回の比較図は、6区間・2機をまとめた[モデル別平均点](results/model_comparison_n+30_A0100_A0200_gpt-6.1-sol/round_002/pooled_steps_aircraft.png)と、区間・機体別の12枚を収めた[図と集計値のフォルダ](results/model_comparison_n+30_A0100_A0200_gpt-6.1-sol/round_002/)から参照できる。

各回の `judge.yaml` が実際の採点基準。`manifest.json` と `preview.json` で採点者、対象、送信内容を確認できる。回収後の `results.jsonl` には回答・項目ごとに評定と採点理由、`collection_status.json` には回収件数やエラーが入る。

## 第3回のBatch送信・監視・分布の確認

第3回の入力は3モデル分とも作成済み。リポジトリのルートで実行する。送信と監視には環境変数 `OPENAI_API_KEY` を使う。未設定のときは、zshの端末で次を実行して非表示で入力できる。

```zsh
if [[ -z ${OPENAI_API_KEY:-} ]]; then
  read -rs 'OPENAI_API_KEY?OpenAI API key: '
  echo
  export OPENAI_API_KEY
fi
```

次のコマンドは、回答モデルごとに12件のBatchを一つずつ送信し、3件すべての送信後に30秒間隔で並行監視する。監視だけを再開するときは2行目を単独で実行できる。送信済みのBatch IDが記録されている場合は、そのBatchを再利用する。

```bash
.venv/bin/python experiments/24_foresight_judge_ja/run.py batch-submit --round 3 --source-model all &&
.venv/bin/python experiments/24_foresight_judge_ja/run.py batch-poll --round 3 --source-model all --interval 30
```

監視は完了したBatchから結果を回収する。全件成功なら各モデル12回答・48評定、計144評定となる。該当なし・判定不能も各1評定として数える。欠損行、無効な評定、APIエラー、Batchの失敗・期限切れ・取消があったときは回収記録を残し、監視コマンドは失敗を返す。ローカルの状態は次のコマンドで確認できる。

```bash
.venv/bin/python experiments/24_foresight_judge_ja/run.py status --round 3 --source-model all
```

回収後、次を実行すると第3回の比較フォルダに `score_distribution_round_002_vs_003.csv` ができる。各点の件数、2・3点の合計、4・5点の合計、数値評定の標本分散を回・項目・回答モデル別に集計する。全体の行は `source_model=all`。該当なしと判定不能はそれぞれ独立した件数で記録する。

```bash
.venv/bin/python experiments/24_foresight_judge_ja/plot_comparison.py --round 3 --distribution-vs 2
```

## 採点基準を次の版に更新するとき

`configs/working_judge.yaml` を更新し、`rubric_version` と次の回番号を使う。`run.py plan --round 4 --source-model all` はAPIを呼ばず、各モデルの新しいフォルダに基準の写し、送信内容を収めた `preview.json`、全文確認用の `dry_run.txt`、ハッシュを含む `manifest.json` を保存する。送信時には保存した写しと入力を検証する。

第1回はXavierの `configs/evaluation/judge.yaml` を採点時点で複製し、各回答と61時点の観測窓を採点者に渡した。第2回は説明の具体性・本文中の関係を測るため、回答と元の出題条件の要約を渡す。観測時点ごとの説明を前提にした旧版の残り20項目は、第1回の結果で参照できる。

# Experiment 23: Aチームのイベント連関・戦略・標的推定

実験20の `targets_v1` を基準とし、状態・行動・ミサイル・時間定義とuserプロンプトを維持する。systemの変更点は `prompts/causal_strategy_v1/changes/system.diff`、変更理由は同じ `changes/README.md` に記録する。実験22と同じ注釈時点と入力形式を使い、`gpt-5.6-sol`、`reasoning_effort=medium`、n=1とn=30、各1回の12リクエストを作る。完全な参照区間を取れないT=311は両条件から除外する。

対象区間は固定の `[T,T+30]`。n=1の入力は `[T-30,T+1]`（32時点）、n=30は `[T-30,T+30]`（61時点）。n=30は後続情報を含む参照記述で、未来予測の成功や正解そのものとは扱わない。注釈ラベルは入力しない。

出力はAチームのみ、次の3つの文字列を持つJSON。各項目は250英単語以内。

1. `状況と戦略`：戦況からAチーム全体の戦略を推定し、その戦略を実行するA0100・A0200の役割と実際の動きを説明する。指示内容が観測できないことは前提とし、最も支持される戦略を答える。
2. `イベントを関連づけた説明`：相手・僚機・自機・ミサイルのイベントを時点とともに結び、戦術上の関係を推定する。各機の位置、機首方位、速度、行動指令、ミサイルの記録と時間変化を統合し、個々の動作が構成する機動や戦術パターンを名づけて説明する。発射後の旋回と距離の拡大を合わせたヒット・アンド・アウェイは、その読み取り方の一例。
3. `狙う対象についての定量的な説明`：標的・追跡相手の推定に利用できる距離・方位・高度・接近傾向などの概算値をstepと単位付きで示す。特定できない場合も最も支持される推定を先に示し、観測値で絞れる範囲と不足している情報を説明する。

数値・イベント間の因果の推定・チーム戦略の妥当性は自動採点せず、`report/review_template.csv` で人手評価する。データから特定できないことと、モデルの推論能力に由来する誤りは、プロンプトの自己申告だけでは区別できない。原記録との照合が必要。

## API送信

`causal_strategy_v1` のdry runは作成済みで、12リクエストは未送信。リポジトリルートから次のコマンドを実行すると、保存済みの12件をOpenAI Batch APIへ送信し、30秒ごとに完了を確認して回答を回収する。`plan` の再実行は不要。

```sh
cd /Users/cls-lab/Git/Matsuo/mental-modeling-openai
.venv/bin/python experiments/23_causal_strategy_LAG/run.py execute --run causal_strategy_v1 --wait --poll-seconds 30
```

環境変数 `OPENAI_API_KEY` が設定されていなければ、`OpenAI API key:` の表示後に端末でキーを入力する。入力した文字は画面に表示されない。送信にはAPIの利用料金が発生する。事前に送信内容を確認するには `results/causal_strategy_v1/report/review.html` を開く。

途中でコマンドを終了し、送信済みBatchの完了確認と回答回収だけを再開する場合は次を実行する。`collect` は新規Batchを送信しない。回収後は同じHTMLと `report/team_a_strategy.csv` で結果を確認できる。

```sh
.venv/bin/python experiments/23_causal_strategy_LAG/run.py collect --run causal_strategy_v1 --wait --poll-seconds 30
.venv/bin/python experiments/23_causal_strategy_LAG/run.py status --run causal_strategy_v1
```

`status` はAPIを呼ばずにローカルの結果を再出力する。既知のBatchは `execute` を再実行しても再送しない。

## 回答の日本語訳

回収済みの12条件・3項目、計36件の訳文を `results/causal_strategy_v1/report/translations_ja.json` に英語原文と対応付けて保存する。`build_japanese_report.py` は原文ファイルのハッシュと各回答の一致を確認し、`report/review_ja.html` と `report/strategy_ja.csv` を再生成する。HTMLでは各訳文の下に英語原文を併記する。

`23_causal_strategy_LAG.xlsx` は「LLM原文」「日本語訳」の2シート。列は `timestep` とJSONの3項目で、各シートに12条件の回答を並べる。同じ時点のn=1とn=30を区別するため、1列目に `46 (n=1)` のように記す。原文シートはモデルの英語出力を保持し、訳文シートは対応する日本語訳のみを記す。訳文はモデルによる推定を翻訳したもので、数値や戦術判断の正しさを評価したものではない。

## dry runの作り直し

API送信前にプロンプトを修正した場合は、既存の未送信runを整理してから `plan --prompt-variant causal_strategy_v1` で入力全文・送信用JSONL・HTMLを作り直す。`plan` はAPIを呼ばない。送信後にプロンプトを変える場合は別版にする。

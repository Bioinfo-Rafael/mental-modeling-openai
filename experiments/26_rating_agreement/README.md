# 実験26　人手3人と本文のみLLMの採点一致度

[round_002の結果・採点基準・再実行手順](../25_rating02_judge/results/paired/round_002/README.md)

基準1〜4について、採点者全員が1〜5点を付けた評価点を使って一致度を計算する。採点者別の平均・分散・得点頻度も同じ評価点から求める。分散の分母は採用件数 $N$ とする。

## 結果ファイル

- [5指標の比較表（Excel）](runs/round_001_text/採点一致度.xlsx)・[CSV](runs/round_001_text/summary.csv)
- [実測・期待不一致度](runs/round_001_text/disagreement.csv)・[採点者別の得点分布](runs/round_001_text/rater_scores.csv)
- [補助指標](runs/round_001_text/auxiliary.csv)・[ペア別の内訳](runs/round_001_text/pairs.csv)

## データと再実行

- [固定の人手評価](human.csv)は rating-02 の「20261127提出分_人手評価.xlsx」の「全回答」から、差し替え済みの回答を除いて抽出した。列は M199808、a_001、m179825。
- [今回のLLM評価](runs/round_001_text/llm.csv)は実験25の [results/paired/round_001/judge_scores.csv](../25_rating02_judge/results/paired/round_001/judge_scores.csv) のうち、gpt-6.1-sol の text_only 条件・基準1〜4の judgement。非整数の判定も入力に保存した。
- 実験26のディレクトリで次を実行する。

~~~sh
python -m pip install -r requirements.txt
python analyze.py runs/round_001_text
python -m pytest -q test_metrics.py
~~~

別のLLMを同じ人手3人と比較するには、新しい実行ディレクトリに同形式の llm.csv を置き、そのディレクトリを引数にする。先頭2列は event_id, criterion_id で、人手データと同じキーを各1回含める。以降は採点者名を列名とし、値は1〜5、cannot_judge、not_applicable。複数のLLM列を同じファイルに置くと、人手を含む全列で一致度を計算する。実行ごとに採用行を決めるため、異なる実行の係数を比較するときは、採用件数と対象の違いに注意する。LLMだけを比較する場合も、[metrics.py](metrics.py) の agreement に対象×LLMの整数行列を渡せる。

## 指標の定義

| 指標 | 採点者を区別したベースライン | 評価値間の距離を考慮 | 採点者数 |
|---|---|---|---|
| Cohen's κ | ○ | × | 2 |
| Conger's κ | ○ | × | 2以上 |
| Weighted Conger's κ | ○ | ○ | 2以上 |
| Fleiss' κ | × | × | 2以上 |
| Krippendorff's α | × | ○（距離関数による） | 2以上 |

$N$ は基準ごとの採用対象数、$M$ は採点者数、$x_{ij}$ は対象 $i$ に対する採点者 $j$ の点。$C=\binom{M}{2}$、$T=NM$、$p_{ja}$ は採点者 $j$ が点 $a$ を付けた割合、$p_a=M^{-1}\sum_j p_{ja}$、$n_a=T p_a$ とする。

**実測値。** 同じ対象を採点した異なる2人の不一致を全ペアで平均する。4者完全一致率はこれとは別に、全列が同値の行の割合として求める。

$$
D_o(d)=\frac{1}{NC}\sum_{i=1}^{N}\sum_{j<k}d(x_{ij},x_{ik}).
$$

距離は $d_0(a,b)=\mathbf{1}[a\ne b]$（二値不一致）、$d_1(a,b)=|a-b|$（絶対誤差）、$d_2(a,b)=(a-b)^2$（二乗誤差）。例えば1点差と3点差の損失は、順に $(1,1)$、$(1,3)$、$(1,9)$ となる。

**偶然補正。** 期待不一致度 $D_e$ は各指標が仮定する偶然の採点で生じる平均距離。下記の各指標は、指定の距離と期待値を次の共通式に代入する。二値不一致なら $P_o=1-D_o$、$P_e=1-D_e$ が実測・期待一致率になる。

$$
K(d)=1-\frac{D_o(d)}{D_e(d)},\qquad
K(d_0)=\frac{P_o-P_e}{1-P_e}.
$$

**Cohen と Conger。** 2人の通常の Cohen は $K(d_0)$ で、期待不一致度は下式の左。Conger は右式で異なる採点者の組だけを平均する。同じ採点者の異なる対象間の比較は含まない。各採点者から独立に引くため、異なる採点者の対象番号は一致してもよい。

$$
D_e^{\mathrm{Cohen}}(d)=\sum_{a,b}p_{1a}p_{2b}d(a,b),\qquad
D_e^{\mathrm{Conger}}(d)=\frac{1}{C}\sum_{j<k}\sum_{a,b}p_{ja}p_{kb}d(a,b).
$$

通常の Conger は $d_0$、線形重み付きは $d_1$、二乗重み付きは $d_2$ を使う。距離を定数で正規化しても比は同じ。実装は NumPy でペア間の期待不一致度を平均してから比を取る。2人の場合の3種類を scikit-learn の cohen_kappa_score と照合した。[Conger (1980)](https://doi.org/10.1037/0033-2909.88.2.322)・[scikit-learn 公式](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.cohen_kappa_score.html)

**Fleiss。** 実測値は $D_o(d_0)$。期待値は全採点をプールした分布から独立に復元抽出するため、同じ採点者の異なる対象間の比較も、同じ回答の再抽出も含む。比較表に示した通常の係数は次式で与えられる。[Fleiss (1971)](https://doi.org/10.1037/h0031619)

$$
D_e^{\mathrm{Fleiss}}=1-\sum_a p_a^2,\qquad
\kappa_F=1-\frac{D_o(d_0)}{D_e^{\mathrm{Fleiss}}}.
$$

**Krippendorff。** 今回の完全データでは実測値は同じ $D_o(d)$。期待値はプールした $T$ 個の回答から2個を非復元抽出する。同じ採点者の異なる対象間の比較は含み、同一回答を二度引く組は除く。

$$
D_e^{\alpha}(d)=\frac{\sum_{a,b} n_a (n_b-\mathbf{1}[a=b])d(a,b)}{T(T-1)},\qquad
\alpha(d)=1-\frac{D_o(d)}{D_e^{\alpha}(d)}.
$$

名義（Nominal）は $d_0$、間隔（Interval）は $d_2$ を使う。実装は krippendorff.alpha に転置した採点者×対象行列を渡す。[公式実装と使用例](https://github.com/pln-fing-udelar/fast-krippendorff)

**低分散と分母。** 特定の点に回答が集中すると、偶然にも小さい距離が出やすく、$D_e$ が小さくなる。$D_e$ を固定すれば、実測不一致度の変化 $\Delta D_o$ が係数を変える幅は次式の通り。採用件数が0、または $D_e=0$ の場合、係数は NaN とする。

$$
\Delta K=-\frac{\Delta D_o}{D_e}.
$$

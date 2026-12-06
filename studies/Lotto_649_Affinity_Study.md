# Lotto 6/49 affinity study

## Result

Occurrence and dispersion forecasts can be combined into one probability for each six-number ticket. The most interpretable combination lets the occurrence model rank tickets within the same shape and lets dispersion adjust the total probability assigned to that shape. A shape is a category based on the ticket’s ordered gaps and span.

In an exploratory chronological backtest on **502 held-out Romanian draws**, this combination improved mean joint log loss by **0.00155 nats per draw over dispersion alone**. It lost **0.00227** to occurrence alone and **0.00121** to the uniform fair-draw forecast. Every paired 95% interval included zero. This pilot found no evidence that the combined model improves predictions over both inputs. Its score decomposition shows where to look for an improvement. The occurrence model helped discriminate among tickets with the same shape. The dispersion forecast weakened the prediction of which shape would occur.

The study builds on the per-number histories in the [Occurrence Study](https://chatgpt.com/library?file_id=libfile_fde3_f-e81a55bf7c2881919817274f4887be15_12ef01ea2d9881918607d20b5917ab2c&account_id=personal) and the ordered ranks, gaps, spread and clusters in the [Dispersion Study](https://chatgpt.com/library?file_id=libfile_fde3_f-0c8c4cc2ada08191ba27becdf2e6a5dc_12ef01ea2d9881918607d20b5917ab2c&account_id=personal).

## 1. Put both studies on the same probability space

At a prediction cutoff, let \(H\) be the available draw history and let \(S=\{x_1<\cdots<x_6\}\) be any candidate draw. All forecasts are conditional on \(H\), omitted below for readability. Every model assigns probability to the same \(N=\binom{49}{6}=13{,}983{,}816\) unordered sets. The fair baseline is \(U(S)=1/N\). Its number inclusion probability is \(6/49\), and its mean joint negative log likelihood is \(\log N=16.453411\) nats per draw.

If the next draw is independent and uniform conditional on history, a forecast’s expected excess log loss is \(D_{\mathrm{KL}}(U\|P)\ge 0\). A historical anomaly can motivate a hypothesis. A predictive improvement requires a persistent, usable departure from the fair reference, measured on future draws. [Coronel-Brizio et al., statistical auditing of lotto games](https://doi.org/10.1016/j.physa.2008.07.017) · [Gneiting and Raftery, strictly proper scoring rules](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf)

### Occurrence forecast

Each number \(i\) gets a historical score \(s_i(H)\) and a positive weight \(w_i=\exp(s_i)\). Recent frequency, time since last hit, completed waiting times or lag transitions can inform \(s_i\). With few draws, pool coefficients across numbers and shrink them toward zero. The first model uses two columns from the study, exponentially weighted frequency and last-hit freshness, with one coefficient per column.

\[
P_O(S)=\frac{\prod_{i\in S}w_i}{\sum_{|T|=6}\prod_{j\in T}w_j}.
\]

If the app’s LSTM supplies binary logits, use a calibrated scale for those logits as number scores and apply this fixed-size normalization. The resulting inclusion probability for a number is the sum of \(P_O(S)\) over tickets that contain it. These marginals sum to six. The product-weight model has a fixed-size sampling precedent in [Chen, Dempster and Liu](https://doi.org/10.1093/biomet/81.3.457) and a conditional Bernoulli treatment in [Chen and Liu](https://www3.stat.sinica.edu.tw/statistica/j7n4/j7n44/j7n44.htm).

### Dispersion forecast

Define the class \(c(S)\) by two measurements from the dispersion study. Cross three span bands with whether any of the five ordinary adjacent gaps is at most two. This yields six mutually exclusive classes.

| Span | No adjacent gap ≤ 2 | At least one adjacent gap ≤ 2 |
|---|---:|---:|
| 5–30 | 333,336 (2.38%) | 2,968,053 (21.22%) |
| 31–40 | 1,542,993 (11.03%) | 4,916,070 (35.16%) |
| 41–48 | 1,386,294 (9.91%) | 2,837,070 (20.29%) |

If \(M_c\) tickets fall in class \(c\), its fair probability is \(q_0(c)=M_c/N\). For a specific span \(r\), all tickets number \((49-r)\binom{r-1}{4}\), and those with every internal gap at least three number \((49-r)\binom{r-11}{4}\), with infeasible binomial coefficients taken as zero. Summing by band gives the table. The classes with a short gap represent **76.67%** of fair tickets. A forecast of 75% for a short gap would slightly **reduce** the per-ticket probability everywhere in that binary class, by a factor of about 0.978, in a proximity-only model with just those two classes.

Forecast a class probability using only past class counts \(n_c\), with shrinkage equivalent to \(\kappa\) prior draws from the fair class distribution. The dispersion-only ticket forecast is uniform within each class.

\[
q_D(c)=\frac{n_c+\kappa q_0(c)}{\sum_d n_d+\kappa},\qquad
P_D(S)=\frac{q_D(c(S))}{M_{c(S)}}.
\]

For a recency-sensitive variant, use discounted class counts. A transition variant can estimate the next class given the previous class, with shrinkage toward the unconditional forecast. These become distinct candidate models whose added predictive value can be evaluated chronologically.

## 2. Combine the two forecasts

### Shape-conditioned affinity

First calculate the shape probability already implied by occurrence alone, \(r_O(c)=\sum_{S:c(S)=c}P_O(S)\). Use a weight \(\lambda\in[0,1]\) to combine that shape forecast with dispersion’s \(q_D(c)\), then distribute the resulting mass across tickets in proportion to their occurrence weights within the class.

\[
q_A(c)=(1-\lambda)r_O(c)+\lambda q_D(c),\qquad
P_A(S)=P_O(S)\frac{q_A(c(S))}{r_O(c(S))}.
\]

For example, if occurrence gives a shape 20% and dispersion gives it 24%, \(\lambda=0.5\) assigns the shape 22%. Every ticket in that shape receives a 1.10 multiplier, retaining its relative rank within the shape. Summing \(P_A\) over a class gives \(q_A(c)\). Summing those class masses gives one. At \(\lambda=0\), the original occurrence forecast is recovered. At \(\lambda=1\), dispersion supplies all of the shape mass and occurrence supplies the conditional distribution within the shape. This type of partition update follows the mathematical form of Jeffrey conditionalization. Choosing the shape and weight for Lotto 6/49 is the application proposed here. [Stanford Encyclopedia of Philosophy, Jeffrey conditionalization](https://plato.stanford.edu/entries/epistemology-bayesian/supplement.html)

The calculation also shows exactly what contributes to the score on an observed draw. Against occurrence, the gain is \(\log[q_A(c)/r_O(c)]\). Against dispersion, it is the sum of the **shape gain** \(\log[q_A(c)/q_D(c)]\) and the **within-shape gain** \(\log[M_cP_O(S\mid c)]\). This distinguishes a better shape forecast from a better ranking of candidates within that shape.

### Other combinations from the forecasting literature

| Method | Application to Lotto 6/49 | External research |
|---|---|---|
| Linear probability pool | \(P_L=a_U U+a_O P_O+a_D P_D\), with nonnegative weights summing to one. Fit the weights on earlier one-step-ahead forecasts by minimizing joint log loss. The uniform component can receive all the weight if the data support it. | [Gneiting and Ranjan, combining predictive distributions](https://arxiv.org/abs/1106.1638) · [Yao et al., predictive stacking](https://arxiv.org/abs/1704.02030) |
| Logarithmic pool | \(P_G(S)\propto U(S)^{a_U}P_O(S)^{a_O}P_D(S)^{a_D}\), with the same weight constraints. Divide by the sum over all tickets. This gives another way to test how agreement between the models changes the forecast. | [Heskes, selecting weights in logarithmic opinion pools](https://papers.neurips.cc/paper_files/paper/1997/hash/59f51fd6937412b7e56ded1ea2470c25-Abstract.html) |
| Shape-conditioned affinity | Adjust the occurrence model’s implied probabilities of the six shape classes, then retain occurrence rankings within each class. This lets the two studies contribute at different levels. | [Jeffrey conditionalization](https://plato.stanford.edu/entries/epistemology-bayesian/supplement.html) · [Wang et al., review of forecast combinations](https://doi.org/10.1016/j.ijforecast.2022.11.005) |

The two forecasts share a draw history and their evidence can overlap. A normalized combination with weights chosen on held-out historical forecasts handles this as an empirical question. The linear pool and affinity model were run in the pilot. The logarithmic pool is a documented comparator for a future run.

## 3. Romanian archive pilot

### Data and chronology

The starting CSV contained 2,504 valid rows from 8 August 1993 to 11 December 2025. The source was the public `LotoRO-AI/loto-ro-data` archive. For a recent overlap, I compared the sets of draws on shared dates with a second public archive and checked discrepancies against Loteria Română’s published results. I corrected two number transcriptions and restored the missing principal draw of 1 December 2024. The corrected sample has 2,505 draws. Earlier archive coverage and procedural changes remain unverified. For all draws on the same date, the forecast used only information from dates before that date. [Starting CSV](https://github.com/LotoRO-AI/loto-ro-data/blob/main/Arhiva_Loto_6_din_49.csv) · [Second archive](https://www.loto49.ro/arhiva-loto49.php) · [Official results table](https://www.loto.ro/storage/2026/01/2026_02-1.pdf#page=4) · [16 January 2025](https://www.loto.ro/storage/2025/01/Loto_649.pdf#page=1) · [13 April 2025](https://www.loto.ro/storage/2025/04/Loto_649-1.pdf#page=1) · [1 December 2024](https://www.loto.ro/storage/2024/12/2024_49.pdf#page=3)

| Stage | Draws | Dates |
|---|---:|---|
| Feature warm-up | 100 | First 100 archive rows |
| Select occurrence and dispersion settings | 1,402 | 1 Oct 1995–31 Mar 2016 |
| Fit forecast-combination weights | 501 | 3 Apr 2016–7 Mar 2021 |
| Score locked settings | 502 | 11 Mar 2021–11 Dec 2025 |

Each forecast rolls forward after scoring that date. Features and class counts update as past outcomes become available. Hyperparameters and pooling weights remain fixed on the evaluation period. This is the one-step leave-future-out principle for a chronological forecast. [Bürkner, Gabry and Vehtari, leave-future-out cross-validation](https://doi.org/10.1080/00949655.2020.1783262)

### Models and tuning choices

- **Occurrence.** Combine an EWMA hit rate with a 25-draw half-life and freshness \(2^{-A/8}\), where \(A\) is the age in draw rows since the end of the last completed date on which the number appeared. Start the EWMA at \(p=6/49\), and give a number with no known hit freshness zero. At a date with \(m\) draws, update the EWMA once using the mean hit indicator for that date and decay \(2^{-m/25}\). Standardize each feature using its fair single-draw reference moments. The EWMA reference has variance \(p(1-p)\alpha/(2-\alpha)\), with \(\alpha=1-2^{-1/25}\). With \(r=2^{-1/8}\), the first and second freshness moments are \(p/[1-(1-p)r]\) and \(p/[1-(1-p)r^2]\). Search each coefficient over \(0,\pm0.01,\pm0.025,\pm0.05,\pm0.10\). The selected coefficients were **+0.010** for EWMA and **−0.025** for freshness.
- **Dispersion.** Compare expanding counts and counts discounted with a 100-draw half-life. For a completed date with \(m\) draws, decay existing counts by \(2^{-m/100}\), then add that day’s class counts. Search \(\kappa\in\{25,100,400,1600,\infty\}\), where \(\infty\) gives the fair class forecast. The selected model used expanding counts and **\(\kappa=1600\)**.
- **Combinations.** Search the linear pool simplex and the affinity weight in increments of 0.05. Calibration selected **all weight on dispersion** for the linear pool and **\(\lambda=1\)** for affinity. These choices explain the equal log losses for the linear pool and dispersion in the table. A boundary weight is a fit to that period’s scores and is subject to sampling variation.

### Held-out probability scores

Lower mean negative log likelihood is better. The gain column gives \(\operatorname{mean}\log(P_A(S_t)/P_B(S_t))\), where \(B\) is the model in the row. Positive gain favors affinity. The intervals use 10,000 circular moving-block bootstrap replicates of 20 consecutive evaluated dates, keeping all draws on a date together. They are individual exploratory intervals conditional on the fitted procedure.

| Model | Joint log loss, nats per draw | Affinity gain | Paired 95% interval |
|---|---:|---:|---:|
| Fair uniform | 16.45341 | −0.00121 | [−0.00621, +0.00410] |
| Occurrence only | **16.45235** | −0.00227 | [−0.00497, +0.00050] |
| Dispersion only | 16.45617 | +0.00155 | [−0.00278, +0.00594] |
| Linear pool | 16.45617 | +0.00155 | [−0.00278, +0.00594] |
| Shape-conditioned affinity | 16.45462 | — | — |

The shape adjustment cost **0.00227 nats per draw** against occurrence. With \(\lambda=1\), the within-shape occurrence ranking provided the entire **0.00155** gain against dispersion. On the untouched original CSV, affinity also trailed occurrence and uniform and led dispersion. The numerical differences are small. The result supports keeping the occurrence and uniform baselines for any expanded experiment and treating the dispersion model as a hypothesis to retest.

### Exact evaluation without scoring all 14 million tickets at each cutoff

The occurrence denominator is the coefficient of \(z^6\) in \(\prod_i(1+w_i z)\). Compute it by keeping coefficients of degrees zero through six and updating them in descending order for each number. To find the six weighted class masses, keep an array \(W_m(f,j)\) of all weights for increasing partial tickets of length \(m\) with first label \(f\) and last label \(j\). Initialize \(W_1(f,f)=w_f\). Extend with \(W_m(f,j)=w_j\sum_{i\le j-d}W_{m-1}(f,i)\). Run this using \(d=1\) for all tickets and \(d=3\) for tickets without a short gap. Bucket the arrays at \(m=6\) by \(j-f\). Subtraction gives the three masses for tickets with a short gap. The pilot checked that class counts computed with all weights one equal the closed-form fair counts, and that weighted class masses sum to the separately computed occurrence denominator at every cutoff.

## 4. Study the interaction and decide whether it improves forecasts

1. **Start from the decomposition.** Track rolling held-out shape gain \(\log(q_A/r_O)\) and within-shape gain \(\log(M_cP_O(S\mid c))\). Also plot forecast class probabilities against observed frequencies by predeclared date blocks. This tests whether a future dispersion signal can improve on the shape distribution the occurrence model already implies.
2. **Test one structural hypothesis at a time.** Possible features from the two studies include the full short-gap count at a single threshold, rank movement relative to the preceding draw, similarity of cluster profiles, or the dispersion of numbers with high occurrence scores. Span and circular wrap encode the same width, since \(\text{wrap}=49-\text{span}\). For pair-level work, only about 10.3 appearances per specific pair are expected in 807 fair draws. Pool by distance bands and shrink toward no interaction.
3. **Test a true interaction against an additive model.** One candidate is the sum of each selected number’s centered occurrence score multiplied by whether it has a neighbor within two units. In a log-linear ticket model, include occurrence and local clustering main effects and add this interaction with one coefficient regularized toward zero. Recompute the normalizer over all valid tickets. Candidate features are computed from each hypothetical ticket and past draws only. The comparison asks whether a high-scoring number has more or less predictive value when placed in a local cluster.
4. **Use a common untouched period.** Freeze shapes, feature windows, model choices and decision rules before looking at final scores. Compare affinity with uniform, occurrence, dispersion and the linear pool on the same draws. Use paired joint log-score differences, report uncertainty, and require consistent gains over the standalone models and the fair baseline before claiming an edge. If many variants are explored, run the complete tuning procedure on independent uniform simulated histories and calibrate the joint comparison. A second later holdout helps distinguish chance from persistence. The pilot used a single public archive holdout and bootstrap intervals.
5. **Add diagnostics for how the app is used.** For suggested numbers, calculate inclusion marginals from the ticket distribution and use the per-draw mean Brier score over the 49 labels. For a single suggested ticket, count matches and compare with the fair hypergeometric distribution, whose mean is \(36/49\). Use exact-ticket log loss as the primary measure when the goal is a better forecast for the full winning set. [Gneiting and Raftery, proper scoring rules](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf) · [Coronel-Brizio et al., lottery auditing](https://doi.org/10.1016/j.physa.2008.07.017)

### Replication record

The uncorrected downloaded CSV had SHA-256 `cd5f582b7f8d2a83e5db5d02a12beacd4d852e71d23eee2cc55eed03165b2022`. The corrections are 2 → 3 on 16 January 2025, 30 → 20 on 13 April 2025, and the addition of the principal draw 36, 27, 16, 46, 23, 32 on 1 December 2024. The bootstrap used NumPy’s default random generator with seed `20261205`. Dates, features, grids and the exact normalizer are specified above. The two occurrence inputs, six shape classes, chronological cutoffs and grids were chosen for this exploratory study. The evaluation does not establish a result for the full feature sets in either source study or for the user’s LSTM.

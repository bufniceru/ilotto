# Dispersion and proximity in a 6/49 lottery

This study models the geometry of each draw on the integer line from 1 to 49 and provides a protocol for comparing that geometry across the Romanian 6/49 draw history. The numerical results are theoretical fair-draw benchmarks. The example draws are illustrative.

## 1. Draw representation and the fair-draw model

Index valid draws chronologically by \(t\). Preserve the draw date and a unique draw identifier, and sort the six distinct integers into \(X_t=(x_{t,1}<\cdots<x_{t,6})\). Position 1 is the smallest number and position 6 is the largest. Physical extraction order, when verified and recorded, can be analyzed separately. Each extraction slot is marginally uniform under the fair model, whereas sorted ranks have different distributions.

The baseline gives equal probability to each of the \(\binom{49}{6}=13{,}983{,}816\) sets and assumes independence across draws. The six values within a draw are sampled without replacement. A feature such as range or cluster count can have an uneven distribution even though every ticket is equally probable. Measure time in draws by default and use dates to mark calendar periods and documented changes in draw procedures.

## 2. Left and right neighbors, the span, and the wrap

Suppress \(t\) for a single draw. Let \(g_i=x_{i+1}-x_i\) for \(i=1,\ldots,5\). For rank \(i\), define \(L_i=g_{i-1}\) when \(i>1\) and \(R_i=g_i\) when \(i<6\). The two missing linear neighbors are null. Each inner gap appears twice across the left and right columns, so use the five unique gaps when aggregating a draw.

The ordinary distance from the last number to the first is the **span** \(S=x_6-x_1=\sum_i g_i\). If the intention is to treat the last and first numbers as neighbors, the **circular wrap gap** is \(w=49-x_6+x_1=49-S\). The circular left gap of rank 1 and right gap of rank 6 both equal \(w\). The resulting six directed gaps sum to 49. For any two labels, the shortest circular distance is \(\min(|a-b|,49-|a-b|)\). The linear model preserves the usual number line. Use the circle when 49 and 1 should be adjacent.

Worked example with \(X=(3,5,6,19,21,45)\).

| Rank | Number | Left gap | Right gap | Nearest linear neighbor distance |
|---:|---:|---:|---:|---:|
| 1 | 3 | — | 2 | 2 |
| 2 | 5 | 2 | 1 | 1 |
| 3 | 6 | 1 | 13 | 1 |
| 4 | 19 | 13 | 2 | 2 |
| 5 | 21 | 2 | 24 | 2 |
| 6 | 45 | 24 | — | 24 |

Here the span is 42 and the circular wrap is 7. The two endpoints are 42 units apart on the line and 7 units apart by the shorter route around the circle. An adjacent difference of 1 means zero unselected numbers lie between those two labels.

### Exact spacing and span baselines

The seven empty-site counts are \((x_1-1,\ g_1-1,\ldots,g_5-1,\ 49-x_6)\). They sum to 43. Every weak composition of 43 into seven ordered parts corresponds to one draw. This makes the parts exchangeable and dependent. Subtracting lower bounds from the appropriate parts gives the joint survival formula
\[
P(g_i\ge d_i\text{ for }i\in I)
=\frac{\binom{49-\sum_{i\in I}(d_i-1)}6}{\binom{49}6},
\qquad d_i\ge1.
\]
Use zero for binomial coefficients with invalid upper arguments. In particular, \(E[g_i]=50/7\approx7.14\). A gap of at least \(d\) has probability \(\binom{50-d}{6}/\binom{49}{6}\). The shortest linear nearest-neighbor distance at rank \(i\) is the minimum over its available gaps. Its survival probability follows from the same formula using one gap at an endpoint and two in the interior.

For span \(s\) there are \(49-s\) choices for the first number and \(\binom{s-1}{4}\) choices for the interior numbers. Thus
\[
P(S=s)=\frac{(49-s)\binom{s-1}4}{\binom{49}6},\qquad 5\le s\le48.
\]
The mean span is \(250/7\approx35.71\), the median is 37, and the 2.5th and 97.5th percentiles are 19 and 47. The wrap has mean \(93/7\approx13.29\). The wrap across the fixed boundary between 49 and 1 has a different distribution from an interior gap. To study exchangeable circular gaps, choose the starting number uniformly from the six drawn numbers and traverse the circle. This produces a uniform positive composition of 49 into six gaps.

## 3. How each sorted position evolves

For rank \(i\), fix the label \(x\) and choose \(i-1\) labels below it and \(6-i\) above it. This yields the finite-population order statistic
\[
P(X_i=x)=\frac{\binom{x-1}{i-1}\binom{49-x}{6-i}}{\binom{49}{6}},\qquad i\le x\le43+i.
\]
Its mean is \(50i/7\), and its variance is \(50\cdot43\,i(7-i)/(7^2\cdot8)\). The ranks are positively correlated within a draw. For \(i\le j\), their covariance is \(50\cdot43\,i(7-j)/(7^2\cdot8)\). Standardizing by rank helps compare movement at the edges and center. See O’Neill’s treatment of finite-population order statistics. [Distribution of Order Statistics Under Sampling Without Replacement](https://doi.org/10.1007/s44199-025-00125-y)

| Sorted position | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|
| Fair expected value | 7.14 | 14.29 | 21.43 | 28.57 | 35.71 | 42.86 |

Track each rank in its own aligned time panel. Overlay its fair median or mean, its exact discrete quantiles for individual draws, and a rolling mean for 50, 100 or 250 draws. For a prespecified window of size \(m\), the fair standard deviation of that rank’s rolling mean is its single-draw standard deviation divided by \(\sqrt m\). Simulate complete independent draws to produce bands when interpreting many ranks and overlapping windows together.

For draw-to-draw movement, record \(\Delta x_{t,i}=x_{t,i}-x_{t-1,i}\). Under the null, its signed distribution is symmetric with variance \(2\operatorname{Var}(X_i)\), and its exact PMF at displacement \(d\) is \(\sum_x p_i(x)p_i(x+d)\). Examine autocorrelation on the rank levels or rank-standardized deviations. Differencing independent levels creates lag-one correlation \(-1/2\) by construction. Even in a fair history, adjacent differences share the middle observation. [NIST Autocorrelation Plot](https://www.itl.nist.gov/div898/handbook/eda/section3/autocopl.htm)

## 4. How clusters form and evolve

Use a threshold \(h\) measured in number-line units. Join consecutive sorted numbers when \(g_i\le h\), and cut whenever \(g_i>h\). This is one-dimensional single-linkage clustering. \(h=1\) finds runs of consecutive integers. Thresholds 2, 3 and 5 give increasingly permissive views. A component may contain one number. Record the total component count and the count with at least two members explicitly. Under single linkage the endpoints of a component can be farther apart than \(h\). If every member must lie within \(h\) of every other, use a diameter-constrained definition with an explicit partition rule.

For \(X=(3,5,6,19,21,45)\) and \(h=2\), the components are \((3,5,6)\), \((19,21)\) and \((45)\). The ordered sizes are \((3,2,1)\), and their spans are \((3,2,0)\). At \(h=1\) the same draw has five components. On the circle, also test the wrap edge. If there are \(m\) gaps above \(h\) across all six circular edges, the circular component count is \(\max(1,m)\).

### Exact cluster-count baseline

On the line, \(K_h=1+\#\{i:g_i>h\}\). For \(m=K_h-1\), inclusion–exclusion gives
\[
P(K_h=m+1)=\frac{\binom5m}{\binom{49}6}
\sum_{j=0}^{5-m}(-1)^j\binom{5-m}j\binom{49-h(m+j)}6.
\]
To see why, require \(m\) specific gaps to exceed \(h\), then exclude outcomes where any of the other \(5-m\) gaps also exceed \(h\). The expected component count is \(1+5\binom{49-h}6/\binom{49}6\). The table includes singleton components.

| \(h\) | 1 component | 2 | 3 | 4 | 5 | 6 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.0003% | 0.0338% | 0.9471% | 9.7077% | 38.8309% | 50.4802% |
| 2 | 0.0095% | 0.4694% | 5.8810% | 26.1946% | 44.1140% | 23.3314% |
| 3 | 0.0678% | 2.0399% | 15.0719% | 38.1667% | 35.0362% | 9.6176% |
| 5 | 0.7598% | 11.1736% | 37.0696% | 37.8623% | 12.1721% | 0.9625% |

With \(h=2\), roughly 76.67% of fair draws have at least one multi-number component. A short gap is therefore common. To compare clustering among draws with the same overall width, condition on \(S=s\). The five inner gaps then form a uniform positive composition of \(s\). In the cluster-count formula replace each ratio \(\binom{49-h(m+j)}6/\binom{49}6\) by \(\binom{s-h(m+j)-1}{4}/\binom{s-1}{4}\).

### Cluster history

Store the count, ordered size profile, largest size, number of singletons and each component’s interval, center, span and members. Display each component as a marked interval on a number-by-draw timeline. For a compact summary plot rolling rates of preselected events such as “largest size at least 3” and a rolling mean of \(K_h\). A span-adjusted clustering signal is \(K_h-E[K_h\mid S]\).

To examine persistence, tabulate transition counts for \(K_h\) or largest size. Under independent draws the expected next state distribution is the same in every row. Fit or interpret transition tables with rare states pooled or appropriately smoothed, and calibrate using full simulated sequences since successive transitions overlap. To analyze movement of specific components, match components in consecutive draws one-to-one by largest total overlap, using interval overlap for location persistence or member Jaccard similarity for exact-label persistence. Specify a minimum similarity and treat unmatched components as appearances or disappearances. Apply the same matching rule to simulated histories because chance alone produces apparent persistence.

## 5. Additional dispersion measures

| Measure | Definition | What it measures |
|---|---|---|
| Close-pair curve | \(C(r)=\sum_{i<j}\mathbf1(x_j-x_i\le r)\) | Proximity at several radii, including nonadjacent pairs |
| Mean pairwise distance | \(\frac1{15}\sum_{i<j}(x_j-x_i)=\frac1{15}\sum_{i=1}^5 i(6-i)g_i\) | Overall spread with greater weight on central gaps |
| Mean nearest-neighbor distance | \(\frac16\sum_i\min(L_i,R_i)\), omitting the missing side | Local isolation, including the contribution of the endpoints |
| Maximum gap and its share | \(\max_i g_i\) and \(\max_i g_i/S\) | The widest internal break and its share of total span |
| Spacing entropy | \(-\sum_{i=1}^5 p_i\log(p_i)/\log 5,\ p_i=g_i/S\) | Evenness inside the span. It equals 1 when all five gaps are equal |
| Densest \(k\)-number interval | \(B_k=\min_{1\le i\le7-k}(x_{i+k-1}-x_i)\) for \(k=2,\ldots,6\) | The tightest pair, triple or larger group. \(B_2=\min_i g_i\) and \(B_6=S\) |
| Sample variance | \(\sum_i(x_i-\bar x)^2/5\) | Squared spread about the draw mean, with fair expectation \(49\cdot50/12\) |
| Wasserstein distance between draws | \(W_1(X_t,X_{t-1})=\frac16\sum_i|x_{t,i}-x_{t-1,i}|\) | Average movement in number units when matching sorted ranks |
| Wasserstein distance between normalized shapes | Use \((x_i-x_1)/S\) in each draw before rank matching | Change of shape after removing shifts and rescaling both spans |

The close-pair curve adapts the pair-count idea behind Ripley’s \(K\) function to this finite one-dimensional lattice. For \(1\le d\le48\), there are \(49-d\) eligible label pairs at distance \(d\). Each pair appears with probability \(15/\binom{49}{2}\), hence
\[
E[C(r)]=15\,\frac{49r-r(r+1)/2}{\binom{49}{2}},\qquad 1\le r\le48.
\]
The fair expectation of the mean pairwise distance is \(50/3\approx16.67\). Compare the full curve against a simultaneous envelope from fair draws if the aim is to detect unusual proximity at any radius. Pair counts at different radii are nested, and the 15 pairs share labels. [spatstat K-function documentation](https://rdrr.io/github/spatstat/spatstat.core/man/Kest.html)

Wasserstein distance treats each draw as six equal point masses. The raw comparison includes shifts along the line. The normalized shape comparison isolates relative spacing. If the second draw in the worked example is \((4,6,7,20,22,46)\), raw \(W_1=1\), normalized \(W_1=0\), and all five inner gaps agree. Consecutive Wasserstein distances reuse a draw and should be evaluated on complete simulated histories. [SciPy Wasserstein distance reference](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wasserstein_distance.html)

## 6. Applying the study to Romanian draw history

1. **Validate and order the data.** Check six distinct labels in 1–49 per record, identify duplicated records by draw identifier or source metadata, and keep repeated combinations from different draws. Identify missing draws or uncertain chronology before treating adjacent records as consecutive.
2. **Generate one feature row per draw.** Include six ranks, five inner gaps, span, wrap, mean nearest-neighbor distance, maximum gap share, spacing entropy, close-pair counts at radii 1, 2, 3 and 5, and cluster profiles at \(h=1,2,3,5\). Use a separate component table for member-level analysis. From draw two onward add rank displacements, Wasserstein distances and cluster matching results.
3. **Choose the comparison that matches the question.** Use exact laws or enumeration of all \(13{,}983{,}816\) sets for single-draw geometry. Simulate independent fair histories of the same length for rolling statistics, lag correlations, changes and cluster transitions. To isolate time ordering while holding the set of observed draws fixed, permute complete draw rows, within documented regimes when appropriate, under an exchangeability assumption. Recompute all lagged and rolling features after each permutation.
4. **Calibrate the search.** Preselect windows, thresholds, lags and features for formal comparisons. If inspecting a collection of curves, compute the same maximum standardized deviation across windows, ranks or thresholds in each simulated history. A Monte Carlo upper-tail p-value with \(b\) simulated values at least as large as observed among \(B\) simulations is \((b+1)/(B+1)\). Report the observed effect size, fair reference and adjusted uncertainty alongside the p-value.
5. **Keep the predictive question chronological.** At the end of draw \(t\), its geometry can enter a model for draw \(t+1\). When forecasting prospective tickets, candidate geometry can be computed from each candidate. Tune thresholds and model settings on earlier draws and evaluate on later untouched draws with walk-forward validation. Under the independent uniform model, any six-number prediction based only on previous draws has expected matches \(36/49\) and exact-match probability \(1/13{,}983{,}816\). For a model predicting a dispersion category, score its forecast against that category’s exact fair distribution with log loss or Brier score.

A practical first view combines six rank panels, a five-gap heatmap, the span and wrap, and rolling cluster rates overlaid with their fair baselines. The span and wrap encode the same information. Likewise, dispersion features such as mean adjacent gap and span are exact rescalings, so retain one of each redundant pair when building a statistical model.

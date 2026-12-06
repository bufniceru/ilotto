# Temporal dispersion of individual numbers in Lotto 6/49

This study specifies how to measure the spacing and clustering of a number’s hits across the Romanian Lotto 6/49 draw history. The primary object is the **timeline of one number**, such as the draws on which 17 appeared. The previous dispersion study examined numerical distances within each draw. Here, all distances are measured along the draw timeline.

**Joint forecast requirement.** For each upcoming draw, the app must align and jointly analyze the temporal dispersion features of all 49 numbers, then use their relationships to produce one forecast containing exactly six distinct numbers.

The formulas below give theoretical references and the worked example uses synthetic draws. Historical clustering and forecast performance remain to be measured on the application’s dataset.

## 1. Represent the history

For number $i$, let $X_t(i)=1$ if it appeared in draw $t$, and $0$ otherwise. Store the chronological hit indices $T_1<\cdots<T_k$ through cutoff $N$. Preserve the official ordering of draws on the same date and validate six distinct integers in 1–49 per draw. Identical winning combinations on different draw IDs are legitimate. Resolve missing draws where possible. If a missing draw remains unresolved, mark a segment break and exclude gaps, clusters, pairs and windows that cross it. Calendar-day distances can be reported separately.

Under independent fair draws, $p=6/49$ and $q=43/49$. A fixed number follows a Bernoulli sequence, while a full draw contains exactly six distinct numbers. This distinction matters when comparing results across all 49 timelines.

## 2. Measure distances between hits

The completed inter-hit distance is $G_j=T_{j+1}-T_j$. There are $G_j-1$ misses between those hits. The current age or freshness is $A=N-T_k$ when the latest hit is known. A hit on the latest draw gives age 0. If there are no hits in the available contiguous history, record an unknown age with a lower bound equal to the observed length. A compatibility adapter can preserve the existing history code’s length sentinel while exposing a separate known-age flag.

| Measurement | Definition | Use |
|---|---|---|
| Median and upper quantiles | Median, 75th and 90th percentiles of completed gaps | Typical return distance and long droughts |
| Gap spread | Interquartile range and standard deviation | How much return distances vary |
| Short-gap share | Fraction of completed gaps with $G\le g$ | How often hits recur quickly |
| Longest completed gap | Maximum of observed completed gaps | Largest drought with both endpoints observed |
| Gap survival | Proportion surviving beyond each lag, estimated with the right-censored final interval if appropriate | Where the tail differs from the fair reference |
| Multi-hit distance | $T_{j+r}-T_j$ for a fixed $r$, such as 2 or 3 | Time needed to accumulate several returns |

Under the fair model, $P(G=g)=q^{g-1}p$ and $P(G>g)=q^g$. The mean is $49/6=8.17$ draws, the median is 6, and the variance is $q/p^2=58.53$ draws squared. The probability of a return within two draws is **22.99%**. The distance to the $r$-th subsequent hit has the negative binomial distribution on total trials, with mean (r/p). Successive estimates of multi-hit distance can share gaps. [Penn State STAT 414, geometric and negative binomial distributions](https://online.stat.psu.edu/stat414/Lesson11)

The final interval has observed age $A$, giving the information $G>A$. The segment opening lacks a recorded preceding hit. Exclude that opening span from completed gaps. For a finite or rolling history, compare summary statistics with simulations using the same cutoff, window and boundary rules. For a default implementation, use linear interpolation for descriptive quantiles and expose the sample size beside each estimate.

## 3. Identify and track clusters

### Gap-based episodes

Choose a maximum gap $g$. Link consecutive hits whenever $T_{j+1}-T_j\le g$. Each maximal chain containing at least two hits is a cluster. Retain single hits as singletons so the proportion of hits assigned to clusters has a clear denominator. Use $g=2$ as an initial reporting setting. It allows up to one missed draw between linked hits. Treat $g=1,3,5$ as sensitivity settings.

For every cluster, store its first and last hit, hit count $m$, span $L=\mathrm{last}-\mathrm{first}+1$, density $m/L$, mean internal gap and largest internal gap. Across clusters, report the clustered-hit share, largest cluster size, and the number of draws between the end of one cluster and the first hit of the next. Define this last distance as the difference between the two hit indices. Subtract 1 when reporting the intervening draws.

Track the state as new draws arrive. A group can still grow while $N-\mathrm{last}<g$, including when it currently has just one hit. After observing $g$ misses since its last hit, finalize the group. Preserve a boundary flag when the start or end of the observation window limits what can be inferred about continuation. Earlier as-of snapshots must retain the state known at their own cutoffs.

Chains can span many draws even if every individual link is short. Use a fixed-width scan when compactness over the entire episode is important. Short links are common under the fair model. Starting at a known group start in an unlimited fair history, the probability of at least $m$ hits in the group is $(1-q^g)^{m-1}$. At $g=2$, a group reaches at least three hits about 5.29% of the time. This is a per-group reference. Simulate the largest cluster when searching an entire archive.

### Fixed-width scan for dense episodes

For each contiguous window of width $W$, compute its hit count $C_{s,W}=\sum_{t=s}^{s+W-1}X_t$. Report $M_W=\max_s C_{s,W}$, the earliest maximizing window and how many windows attained the maximum. Use prefix sums for linear-time scanning at each width. Start with $W=10,20,50$ draws and keep those widths fixed for the initial evaluation. A single fixed window has a binomial count under the fair model. A maximum chosen across overlapping windows needs its own reference distribution. Use simulation of the complete scan when combining widths or comparing numbers. This adapts the moving-window principle from scan statistics to a one-dimensional draw timeline. [Kulldorff, A spatial scan statistic](https://www.satscan.org/papers/k-cstm1997.pdf)

## 4. Additional measurements from time-series and event analysis

| Measurement | Implementation | Interpretation and reference |
|---|---|---|
| Gap coefficient of variation | $r=\mathrm{sd}(G)/\mathrm{mean}(G)$. For the burstiness transform use population SD consistently. | Larger values indicate a wider mix of short and long waits. The fair population value is $\sqrt{q}=0.9368$. |
| Burstiness | $B=(r-1)/(r+1)$, with at least two gaps as a computational minimum | The geometric population reference is about $-0.0326$. Calibrate small samples by matched simulation. [Goh and Barabási](https://arxiv.org/abs/physics/0610233), [Kim and Jo](https://doi.org/10.1103/PhysRevE.94.032311) |
| Gap memory | Pearson correlation of $(G_1,\ldots,G_{m-1})$ and $(G_2,\ldots,G_m)$, where $m$ is the gap count | Measures whether short or long gaps tend to follow similar gaps. Return missing if either side is constant or has fewer than two observations. Interpret sparse estimates against simulation. [Goh and Barabási](https://arxiv.org/abs/physics/0610233) |
| Binary runs | $R=1+\sum_{t=2}^N \mathbf{1}[X_t\ne X_{t-1}]$ on a nonempty contiguous segment | Fewer runs than expected at the same hit count indicate grouping of hits or misses. The conditional expectation is $1+2k(N-k)/N$. Use permutation for sparse counts. [NIST Runs Test](https://www.itl.nist.gov/div898/handbook/eda/section3/eda35d.htm) |
| Hit pairs at lag $\ell$ | $P_\ell=\sum_{t=1}^{N-\ell}X_tX_{t+\ell}$, initially at lags 1, 2 and 5 | Counts all pairs at a given draw distance, including pairs with another hit in between. The fair expected count is $(N-\ell)p^2$. Conditional on $k$ hits in a complete segment, use $(N-\ell)k(k-1)/(N(N-1))$ for $N>1$. |
| Variance-to-mean ratio of window counts | Divide the sample variance of counts in nonoverlapping blocks of $W$ draws by their mean. Anchor blocks at the segment start and exclude an incomplete final block. | Reveals concentration across periods. The fair population ratio is $q$, since a binomial count has variance $Wpq$ and mean $Wp$. Report block count and return missing for fewer than two blocks or a zero mean. |

Gap spread alone discards the ordering of gaps. Gap memory adds information about that ordering. The scan localizes dense periods, while lagged pairs identify the distances at which repeat hits are common. If the analysis also needs to ask which *other* numbers accompany 17 on its hit draws, store that as a separate co-occurrence feature. Under the fair model each specified companion has probability $5/48$ conditional on a hit of 17. Distances still use the original draw indices.

## 5. Worked example

Number 17 appears on draws **3, 4, 6, 15, 18, 19, 36** in a complete 40-draw archive.

| Output | Expected result |
|---|---|
| Completed gaps | 1, 2, 9, 3, 1, 17 |
| Intervening misses | 0, 1, 8, 2, 0, 16 |
| Median and mean completed gap | 2.5 and 5.5 draws |
| Current age | 4 draws since draw 36 |
| Gap clusters at $g=2$ | [3, 4, 6] and [18, 19] |
| Singletons at $g=2$ | 15 and 36 |
| First cluster | 3 hits across 4 draws, density 0.75 |
| Clustered-hit share | $5/7=71.43%$ |
| Short-gap share at $g=2$ | $3/6=50%$ |
| Lag-1 hit pairs | 2, from (3, 4) and (18, 19) |
| Lag-2 hit pairs | 1, from (4, 6) |
| Maximum in a five-draw window | 3 hits, first attained in draws 2–6 |

At cutoff 19 the second cluster is still able to grow. At cutoff 21 it is finalized if both intervening draws were misses. At $g=3$, draw 15 joins the second cluster. That threshold change illustrates why the app should store the threshold with every result.

## 6. Calibration and forecast evaluation

1. **Simulate the complete fair game.** For each historical draw position sample six numbers without replacement from 1–49 independently across rows. Replicate the original mask for missing or excluded observations. Run the same thresholds, windows, eligibility rules and summaries on every simulation. Start with 10,000 seeded replicates for offline analysis and record an empirical percentile or upper-tail probability $(1+\#\{S_b\ge S_{\mathrm{obs}}\})/(B+1)$, where $B$ here is the replicate count. Report which tail was used. For family-wide claims, predeclare the family and calibrate the maximum over comparable standardized statistics on full-game simulations. Use independent pilot simulations to set standardization, with a plan for zero-variance metrics.
2. **Check timing conditional on frequency.** For one contiguous number timeline with $k$ hits, randomly choose $k$ distinct draw indices uniformly from its $N$ rows. This preserves the observed hit count and tests whether its arrangement was unusually clustered. For multiple segments, shuffle within each segment when conditioning on segment counts. For a joint permutation across all 49 numbers, permute whole draw rows within the chosen segments. This preserves each row’s six hits and all marginal counts. Use segment-specific simulations or permutations if known rule or equipment changes define distinct periods.
3. **Measure forecasting separately.** Under the independent fair model, next-draw inclusion remains $6/49$ after any observed age or cluster. Test for added forecast value through chronological replay. Compute features through (t-1), record the forecast for draw $t$, reveal it and then update. Tune feature settings on early history and lock a final holdout. Compare uniform marginals, uniform random six-number tickets, occurrence + freshness, and the same model with temporal dispersion groups added one at a time. Use per-number Brier score and mean top-six hits, with paired draw-level uncertainty and identical ticket budgets. The expected number of hits in one fair six-number ticket is $36/49$. Compare exact-ticket log loss only if the models output normalized probabilities over six-number sets.

## 7. Implementation in the Lotto application

Use a feature extractor shared by charts, replay and model input. Given an ordered history prefix, emit 49 records with as-of draw ID, hit count, known age or lower bound, gap statistics, cluster state and lagged summaries. Keep detailed group lists and window locations for inspection. Represent unavailable values explicitly and generate validity masks where required by the model.

| Stage | Deliverable |
|---|---|
| Reference implementation | Validate history, derive hit indices once, then calculate gaps, clusters and scans. Store configuration, history cutoff and feature version with results. |
| First model experiment | Add three groups to the existing occurrence + freshness baseline. Start with median gap and short-gap share, then current cluster size and active state, then recent-window hit counts or lagged pairs. Compute each historical timestep using its own prefix. |
| LSTM switches | Use a fixed feature schema with enable masks. Train and validate with the combinations the app will allow, or load a checkpoint trained for the chosen combination. Scale using training data only, and use distinct indicators for a disabled feature and a feature missing due to insufficient history. |
| Visualization | Show a hit timeline with shaded cluster spans, a completed-gap histogram with a matched fair reference, and rolling hit counts under the same windows used in the scan. Show age and censoring separately from completed gaps. |
| Optimization | Add incremental trackers only after batch parity. With rolling windows, evict expired hits and recompute any affected boundary cluster, gap or scan state. |

Verify the worked example, consecutive hits, all-zero segments, one-hit histories, equal scan maxima, short windows, a gap exactly $g$, same-day draw ordering, and missing observations. Require batch and incremental outputs to match at each prefix. Mutate a future draw and confirm that all earlier feature rows and forecasts remain identical under a fixed seed. Use seeded fair simulations to test that the calibration procedure controls false alarms across the configured analysis.

## 8. Combine all 49 timelines into one six-number forecast

At each cutoff, assemble the enabled temporal features for all 49 numbers into a single draw-aligned input. Each historical timestep uses the same cutoff for every number. The model can then learn whether the combination of several numbers’ recent gaps, cluster states or hit-count changes carries information about which numbers appear together in the next draw.

A practical implementation assigns a score $u_t(i)$ to each number and a regularized interaction score $v_t(i,j)$ to each pair, using only data through draw $t-1$. Score a candidate set $S$ by

$$
\operatorname{score}_t(S)=\sum_{i\in S}u_t(i)+\lambda\sum_{\substack{i,j\in S\\i<j}}v_t(i,j),\qquad S\subseteq\{1,\ldots,49\},\quad |S|=6.
$$

Return the highest-scoring set among the candidates evaluated, with a deterministic tie-break. An exact search over all six-number sets or a documented candidate search can implement this rule. Use the same candidate pool when comparing scores with and without interactions, and include the individual-score top six in that pool. With $\lambda=0$, the individual-score top six provides the comparison baseline.

A fair draw already constrains the 49 hit indicators to sum to six. For two distinct numbers, their joint inclusion probability is $(6/49)(5/48)$ and their same-draw indicator correlation is $-1/48$. Calibrate any claimed cross-number relationship against full six-number draws sampled without replacement. A correlation between two historical dispersion features is evidence about their past behavior. Whether it improves the selection of a six-number set is a separate question for the locked chronological holdout.

Add tests that every forecast contains six distinct integers from 1 to 49, all 49 inputs share the same cutoff, and a synthetic pair interaction can change the selected set when individual scores are held fixed. Compare the joint score with the same model using individual scores alone and with the uniform six-number baseline.

## Related project studies

- [Lotto_649_Occurrence_Study.md](https://chatgpt.com/library?file_id=libfile_fde3_f-e81a55bf7c2881919817274f4887be15_12ef01ea2d9881918607d20b5917ab2c&account_id=personal)
- [Lotto_649_Dispersion_Study.md](https://chatgpt.com/library?file_id=libfile_fde3_f-0c8c4cc2ada08191ba27becdf2e6a5dc_12ef01ea2d9881918607d20b5917ab2c&account_id=personal)

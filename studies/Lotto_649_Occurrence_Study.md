# Mathematical modeling of number occurrences in Lotto 6/49

A theoretical study for the Romanian 6/49 game and a feature specification for a Lotto analysis app. The examples below use synthetic data or probabilities calculated from the fair-draw model.

## 1. Represent each draw as 49 yes-or-no observations

For draw $t$ let $D_t$ be its set of six winning numbers. For number $i$ define $X_{t,i}=1$ if $i$ is in $D_t$ and $0$ otherwise. Each row of the resulting draw-by-number matrix sums to six. Use the chronological draw index as the time unit. If two official draws share a date, retain their official order. A missing row is a missing observation and should be resolved or treated as a break when computing gaps. [Romanian Lottery game description](https://www.loto.ro/?p=3876)

The reference model gives each of the $\binom{49}{6}=13{,}983{,}816$ unordered sets equal probability and assumes draws are independent over time. For a fixed number, $p=6/49\approx0.122449$ and $q=1-p=43/49$. Each number's time series is therefore Bernoulli under the model. The 49 indicators within a row share a fixed total and are negatively correlated. For distinct $i,j$, $P(i,j\in D_t)=p_2=(6/49)(5/48)$ and $\operatorname{Cov}(X_{t,i},X_{t,j})=-pq/48$. [Coronel-Brizio et al., statistical auditing of lotto games](https://doi.org/10.1016/j.physa.2008.07.017)

## 2. Frequency

At the end of draw $t$, an inclusive window of $W$ draws has count $C_{i,W}(t)=\sum_{s=t-W+1}^t X_{s,i}$ and draw frequency $C_{i,W}(t)/W$. If the denominator is all $6W$ winning slots, the corresponding share is $C_{i,W}(t)/(6W)$ with baseline $1/49$. Use per-draw frequency when interpreting the chance that a number appears in a draw.

Under the reference model, $C_{i,W}\sim\mathrm{Binomial}(W,p)$, with mean $Wp$ and standard deviation $\sqrt{Wpq}$. The standardized count $(C-Wp)/\sqrt{Wpq}$ is a descriptive measure of deviation. Use exact binomial tails for small windows or sparse counts. Overlapping windows give correlated summaries. [Penn State STAT 414, binomial distribution](https://online.stat.psu.edu/stat414/Lesson10)

In 100 draws, the expected count per number is 12.24 with standard deviation 3.28. A count of 18 is a frequency of 18% and sits about 1.76 standard deviations above expectation. Looking for the most extreme count across all 49 numbers requires a joint comparison.

## 3. Gap from the last occurrence

Let $L_i(t)$ be the most recent hit at or before $t$. The current age is $A_i(t)=t-L_i(t)$. A hit on the latest draw gives age 0. If the archive contains no hit for a number across $m$ observed draws, record an unknown age with lower bound $m$, or use a feature mask.

In an indefinitely observed fair process, $P(A\ge a)=q^a$ and $E[A]=q/p=7.17$ draws. At a fixed cutoff, an age of at least 30 has probability 1.99% for a specified number. Across 49 numbers the expected number currently aged at least 30 is about 0.97, by linearity of expectation. For every age, the chance of a hit in the next draw stays at 12.24% under the reference model. Age-tail probability quantifies the rarity of the observed absence. [Penn State STAT 414, geometric distribution](https://online.stat.psu.edu/stat414/Lesson11)

## 4. Gaps between occurrences

If a number appeared at draw indices $T_1<T_2<\dots<T_k$, a completed inter-hit distance is $G_j=T_j-T_{j-1}$. The number of misses inside that interval is $G_j-1$. Consecutive hits have distance 1 and zero inside misses. An interval from a known hit has the fair reference law $P(G=g)=q^{g-1}p$, $g\ge1$. Its mean is $1/p=8.17$ draws and its median is 6. The chance of completing the interval within 20 draws is $1-q^{20}=92.66\%$. The draw distance to the $r$th subsequent hit has a negative binomial distribution. [Penn State STAT 414, geometric and negative binomial distributions](https://online.stat.psu.edu/stat414/Lesson11)

Report the median, upper quantiles, longest completed distance, and number of completed intervals together. The draw history ends with an unfinished interval after the last known hit. Its observed age $a$ tells us $G>a$. The span from the archive start to the first recorded hit lacks a known previous endpoint. Exclude it from completed intervals. When comparing an empirical gap curve with the fair model, simulate archives of the same length and apply identical boundary rules, or use a right-censoring-aware estimate with the known-hit intervals. Dropping every unfinished interval tends to make long gaps look rarer in a finite archive.

### Worked timeline

Suppose number 17 hits on draws 3, 10, 11, and 26 and the latest draw is 32.

| Measure | Value |
|---|---:|
| Full-history count and draw frequency | 4 and 12.5% |
| Last-10-draw count and frequency | 1 and 10% |
| Current age | 6 draws |
| Completed distances | 7, 1, 15 |
| Misses inside completed intervals | 6, 0, 14 |
| Median completed distance | 7 draws |
| Open interval after draw 26 | Distance exceeds 6 draws |

## 5. Three distributions of occurrences

| View | What to measure | Fair reference |
|---|---|---|
| Across numbers | A 49-bar count plot or the spread of total counts | Each marginal count is binomial. Simulate all 49 together for the range, maximum deviation, or simultaneous envelopes. |
| Across time for one number | Counts in consecutive non-overlapping blocks, such as 20 or 50 draws | Each full block count is binomial. Disjoint blocks are independent. Compare the observed block histogram and variance with their reference values. |
| Across gaps for one number | Empirical distribution of inter-hit distances or survival curve $P(G>g)$ | Geometric waiting time with survival $q^g$. Compare with archives of the same length when censoring or finite-sample selection matters. |

An optional fourth view asks where the hits landed within the archive. Conditional on $k$ hits in $T$ draws, every set of $k$ hit positions has the same probability. For a prespecified segment of $m$ draws, its conditional count is hypergeometric with population size $T$, $k$ hit positions, and segment size $m$. This detects time concentration while holding total frequency fixed. [Penn State STAT 414, hypergeometric distribution](https://online.stat.psu.edu/stat414/Lesson07)

## 6. Additional parameters from statistical process monitoring and time-series analysis

| Parameter | Definition and interpretation | Fair reference or comparison |
|---|---|---|
| Exponentially weighted frequency | $E_t=\alpha X_{t,i}+(1-\alpha)E_{t-1}$, initialized at $p$. A half-life of $h$ draws gives $\alpha=1-2^{-1/h}$. This tracks several recent hits with smooth decay. | $E[E_t]=p$. At steady state its variance is $pq\alpha/(2-\alpha)$. For thresholds across many numbers and times, calibrate by simulation. |
| Age-specific hit rate | For a prespecified age band, divide next-draw hits by eligible next-draw opportunities whose age is in that band. Each eligible draw contributes one opportunity for that number. Pool across ages or numbers when individual cells are sparse. | The conditional hazard is $p$ at each age. Simulate complete draw histories to compare age bands jointly. |
| Lagged dependence and transitions | Compute autocorrelation of the binary history at selected lags. At lag 1, compare the observed next-hit rates after a hit and after a miss. | Both transition rates have baseline $p$ and population autocorrelation is zero at each positive lag. Sparse hit-to-hit transition counts make raw rate estimates noisy. |
| Longest absence or hit streak | Measure the longest consecutive run of zeroes or ones per number. Include boundary runs as observed lengths and use the same convention in simulation. | Simulate the maximum over the same archive length and, if scanning all numbers, over the same 49 numbers. |
| Pair co-occurrence | Count draws containing both $i$ and $j$. For a fixed pair the count across $W$ draws has a binomial law with parameter $p_2$. | $p_2=30/(49\cdot48)\approx1.276\%$. In 100 draws the expected count is 1.28 per pair. Account for the 1,176 possible pairs when scanning. |
| Consecutive draw overlap | Count $R=|D_t\cap D_{t-1}|$, the number of repeated labels. Compare its histogram with the expected overlap distribution. | $P(R=r)=\binom6r\binom{43}{6-r}/\binom{49}{6}$. The mean is $36/49\approx0.735$, and about 56.4% of adjacent draws share at least one number. |

Sources for the additional measures include the [NIST treatment of EWMA](https://www.itl.nist.gov/div898/handbook/pmc/section3/pmc324.htm), [NIST autocorrelation guidance](https://www.itl.nist.gov/div898/handbook/eda/section3/autocopl.htm), and [Coronel-Brizio et al. on lotto auditing](https://doi.org/10.1016/j.physa.2008.07.017). Age-specific hit rate follows from the conditional geometric waiting-time model in §4.

## 7. A first experiment for the occurrence and Freshness LSTM

1. Preserve a 49-element hit vector for each draw. At each cutoff, add per-number draw frequencies over 20 and 100 draws, current age, an unknown-age indicator, and an EWMA with a 10-draw half-life. These windows are starting choices for an experiment. A compact first comparison can use the hit vector alone, then add counts, then add age or EWMA to see what each contributes.
2. Keep the two recency interpretations explicit. A last-hit freshness score can be $2^{-A/h}$, which equals 1 immediately after a hit and halves every $h$ draws. EWMA incorporates all earlier hits with decreasing weight. If your app already defines Freshness differently, record the implemented formula in the experiment configuration.
3. Build inputs using draws through $t$ and labels using draw $t+1$. Require complete rolling windows or carry coverage masks. Fit any preprocessing using the training part of each chronological fold. Use rolling-origin evaluation and keep a final contiguous block for one evaluation after feature and hyperparameter selection. [Hyndman and Athanasopoulos, time-series cross-validation](https://otexts.com/fpp3/tscv.html)
4. Compare marginal probabilities with the constant $6/49$ baseline using per-number Brier score or binary log loss, averaged per draw. For top-six ranking, count matches on each test draw. The fair baseline is $36/49$ matches on average for any six-number set chosen solely from past draws. A model's average probability across labels should be checked against the fixed-six total. If reporting probabilities for entire tickets, use a joint distribution supported on six distinct labels.
5. For an audit, choose the main statistic before examining results. Generate full fair histories of the same length by sampling six distinct labels per row. Run the entire scan on each simulated history, including every inspected number, window, or pair. A global Monte Carlo tail estimate for an observed maximum is $(1+b)/(B+1)$, where $b$ of $B$ simulated maxima meet or exceed it. This preserves within-draw dependence and overlapping feature windows. Apply the same chronological model-selection pipeline in simulation if testing a tuned model against the fair reference.

The diagnostic question is whether the historical record differs unusually from the fair model. The forecasting question is whether a feature improves later predictions on held-out draws. Frequency, age, gap distributions, and other features describe past outcomes precisely. Under independent fair draws, every history gives the same next-draw probability $6/49$ for each number.

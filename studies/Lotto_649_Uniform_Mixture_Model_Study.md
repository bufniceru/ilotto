# A fixed-size probability model for Lotto 6/49

## Research question and decision

The app's uniform random predictor reportedly scored better than the earlier occurrence-based model. This study proposes a smaller model that tests whether rolling frequency, recent activity, and age improve next-draw forecasts. It can return the uniform distribution exactly. The reported comparison motivates the study. No draw history or replay output was analyzed for this document, so improved performance remains a hypothesis.

Keep uniform as the default until the proposed model passes the adoption criteria below. Use the existing 161-draw replay for diagnosis if it has already influenced model design. Reserve a later untouched block for the adoption decision.

## 1. What uniform predicts

Let \(D_{t+1}\) be the next unordered set of six distinct labels from 1 to 49. Under fair, independent draws, all \(M=\binom{49}{6}=13{,}983{,}816\) tickets are equally likely, with each label appearing with probability \(6/49\). The expected ticket log loss of any conditional forecast \(P\) under this null is

$$
\log M+\mathrm{KL}(U\Vert P),
$$

where \(U\) is uniform and \(P\) is evaluated at a given history. The extra term is nonnegative, so any departure from uniform incurs an expected log-loss cost if the draw mechanism is fair. Every six-number ticket selected using past draws alone also has the same expected match count under this model. A replay can still favor one forecaster by chance. [Gneiting and Raftery, strictly proper scoring rules](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf)

## 2. Three features to test

At cutoff \(t\), let \(X_{t,i}\) indicate whether number \(i\) appeared in draw \(t\). Compute every input before observing \(D_{t+1}\). Use \(p=6/49\).

| Input | Initial definition | Question |
|---|---|---|
| Rolling frequency deviation | \(\text{hits in the last 100 draws}/100-p\) | Do persistent count differences carry forward? |
| Exponentially weighted frequency deviation | \(E_{t,i}-p\), where \(E_{t,i}=\alpha X_{t,i}+(1-\alpha)E_{t-1,i}\), \(E_{0,i}=p\), and \(\alpha=1-2^{-1/10}\) | Does recent activity add information beyond the rolling count? |
| Current age | \(\log(1+A_{t,i})\), where \(A_{t,i}\) counts draws since the last hit and is zero for a latest-draw hit | Does the next-draw hit rate change with time since the last occurrence? |

The 100-draw window and 10-draw half-life are starting design choices. Require 100 observed draws before the first eligible forecast. For a label unseen since archive start, use the number of observed draws as the lower bound for age and record an unknown-age flag. In the initial three-feature fit the lower bound is the numeric input. Report how often this occurs and check sensitivity if it is common. Fit pooled feature standardization on the training prefix and apply it unchanged to that fold's forecasts. Drop any constant training column. Keep one coefficient per feature, shared across all 49 labels. The optimizer estimates the sign of the age effect. [NIST, exponentially weighted moving averages](https://www.itl.nist.gov/div898/handbook/pmc/section3/pmc324.htm)

Use draw order as the time index. Preserve the official order when multiple draws share a date. Validate that each row has six distinct labels between 1 and 49. Resolve missing draws or exclude windows and age measurements that would span an unresolved break.

## 3. Probability of a complete ticket

For standardized features \(z_{t,i}\), set \(s_{t,i}=\beta^\top z_{t,i}\) and \(w_{t,i}=\exp(s_{t,i})\). The conditional Bernoulli model gives every six-number set \(S\) probability

$$
P_{\beta,t}(S)=\frac{\exp(\sum_{i\in S}s_{t,i})}{Z_t},
\qquad
Z_t=\sum_{|B|=6}\prod_{i\in B}w_{t,i}.
$$

This is a fixed-size distribution with probabilities proportional to products of label weights. A common shift to all scores cancels out, so an intercept is unnecessary. When all coefficients are zero, every label weight is one and \(Z_t=M\). The model captures label-level effects. Its only within-ticket structure comes from conditioning on selecting exactly six labels. [Chen, Dempster and Liu, weighted finite-population sampling](https://doi.org/10.1093/biomet/81.3.457)

### Fit and compute in log space

Fit \(\beta\) by minimizing mean exact-ticket negative log likelihood plus \(\rho\|\beta\|^2/2\), with \(\rho>0\). One term of the negative log likelihood is \(\log Z_t-\sum_{i\in D_{t+1}}s_{t,i}\). The loss is convex in \(\beta\). Select the penalty through chronological validation.

Compute \(\log Z_t\) by dynamic programming. Let \(L_{j,k}\) be the log total weight of selecting \(k\) labels from the first \(j\). Set \(L_{0,0}=0\) and \(L_{0,k>0}=-\infty\). For each \(j=1,\ldots,49\), set \(L_{j,0}=0\) and update

$$
L_{j,k}=\operatorname{logaddexp}(L_{j-1,k},\,s_{t,j}+L_{j-1,k-1}).
$$

The result is \(L_{49,6}\), requiring \(O(49\cdot6)\) operations. The marginal inclusion probability of number \(i\) is \(\pi_{t,i}=\partial\log Z_t/\partial s_{t,i}\). Compute marginals with automatic differentiation or prefix and suffix tables. They must sum to six. For a deterministic ticket that maximizes expected matches under this distribution, select the six highest marginals. With product weights their ordering agrees with the label-score ordering.

## 4. Blend with uniform

$$
P_{\lambda,t}(S)=(1-\lambda)U(S)+\lambda P_{\beta,t}(S),
\qquad 0\le\lambda\le1.
$$

Choose the blend on validation exact-ticket log loss. For a first run, test \(\lambda\in\{0,0.05,0.1,0.25,0.5,1\}\) and prefer the smaller value when validation scores tie. Use log-space mixture evaluation with explicit handling of the two endpoints. The final marginal is \((1-\lambda)6/49+\lambda\pi_{t,i}\).

**The blend controls confidence.** Every positive \(\lambda\) preserves the same top-six ordering, so lowering it can improve calibration and log loss without changing the predicted ticket. At \(\lambda=0\), all labels tie. If the app generates tickets from the blended distribution, flip a weighted coin to choose between the uniform sampler and the fitted sampler, then sample a six-label set from the chosen component. The fitted sampler can traverse the dynamic-programming table backwards, including label \(j\) with probability \(\exp(s_{t,j}+L_{j-1,k-1}-L_{j,k})\) when \(k\) labels remain to be selected from the first \(j\). This yields the intended product-weight distribution.

## 5. Evaluation and adoption

| Metric | Benchmark | Comparison on the same held-out draws |
|---|---|---|
| Exact-ticket log loss | Constant \(\log M\approx16.45\) nats per draw | Report mean gain \(\log M+\log P_{\lambda,t}(D_{t+1})\). Positive is better. |
| Mean top-six hits | \(36/49\approx0.735\) hits per draw | Report mean gain above \(36/49\). The fair match count is hypergeometric with population 49, six winning labels, and six selections. |
| Existing app controls | Each control's forecasts for the same dates | Report paired gains against the existing model and the required controls. A control needs a normalized ticket distribution to enter the exact-ticket log-loss comparison. |

The expected top-six baseline avoids dependence on a single replay seed. Retain the app's sampled random baseline if useful for display. If \(P_{\lambda,t}=U\), report zero log-loss gain and treat top-six results as a uniform tie policy, with no ranking improvement attributed to the model.

1. Reproduce the current comparison on identical draw IDs. Check that features stop before the target, forecasts always contain six distinct labels, and exact-ticket loss uses probabilities of unordered sets. Inspect cumulative gains to see whether a handful of draws drive the difference.
2. Use expanding chronological folds on development data. Compare uniform, frequency alone, EWMA alone, age alone, and all three. Give variants identical cutoff dates. Select the penalty and blend on validation only. Freeze the feature definitions and refit schedule before evaluating the final block. In a sequential test, each observed draw may enter the next training prefix if the frozen schedule permits it. [Hyndman, rolling-origin evaluation](https://robjhyndman.com/uwafiles/5-Cross-validation.pdf)
3. On the final block report the number of draws, each mean gain, and paired 95% intervals. Use a prespecified block-based interval for serially dependent score differences and report the block length. Short replay histories can yield wide or unstable intervals. For a separate fair-null check, simulate full histories of uniform six-sets and repeat feature generation, training, tuning, and scoring. This incorporates the variation introduced by selecting a model.
4. For app adoption, keep the existing two-metric rule where applicable. Require both observed gains and both lower interval bounds to exceed zero against each required control, including uniform. If the candidate clears only one metric, record that result and retain uniform as the default under this rule.

## 6. Implementation checks

- Zero or equal scores produce \(\log Z=\log M\), exact uniform ticket probabilities, and marginals equal to \(6/49\).
- On a small toy game, enumerate every ticket and compare its normalizer, marginals, and sampled frequencies with the dynamic-programming implementation.
- Both mixture endpoints reproduce their components. Positive blends preserve the ranking of the fitted scores.
- Changing any draw after an input cutoff leaves that cutoff's features and forecast fixed when the fitted parameters use only the permitted prefix.
- Save per-draw target IDs, predictions, ticket losses, hit counts, feature configuration, penalty, blend, and training cutoff. These fields are enough to reproduce the comparison.

If the best validated blend is zero, the experiment has selected uniform. If a positive blend passes the final gate, the fitted model earns adoption on the tested period. Dispersion features and an LSTM can then be evaluated as separate additions against the same benchmarks.

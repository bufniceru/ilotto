# Improving the Lotto 6/49 affinity hybrid

## Decision

Keep standalone changing-regime overlap as the current choice for `affinity_implementation`. Test a hybrid that gives occurrence a smaller influence **within each repeat-count group** while keeping the group probabilities from standalone overlap. The replay suggests two different problems. The Frequency comparison lacks precision on exact-ticket log loss. Standalone overlap led the full hybrid on both metrics, so the hybrid also needs a model change.

## What the 161-draw replay showed

Positive gain favors the hybrid. For hits, gain is hybrid minus control. For log loss, gain is control minus hybrid.

| Control and metric | Mean gain per draw | Paired 95% interval | Result |
|---|---:|---:|---|
| Frequency, top-six hits | +0.0393 hits | [+0.0021, +0.0771] | Passed |
| Frequency, exact-ticket log loss | +0.01466 nats | [−0.00393, +0.03317] | Failed |
| Standalone changing-regime overlap, both scores | Standalone led on both | Numbers were unavailable | Failed |

At the same interval width, Frequency would require a mean log-loss gain of about **0.0186 nats per draw**, roughly **0.004** more than observed. If the true gain and effective paired variance stay at their current estimates, a normal approximation puts the typical lower bound near zero at **258 total evaluation draws**. About **527 draws** gives 80% power for this Frequency log-loss comparison alone. These figures are planning estimates, sensitive to the paired dependence and the size of the true gain. They do not estimate the number of draws needed to pass the entire gate. [Diebold and Mariano, comparing predictive accuracy](https://users.ssc.wisc.edu/~behansen/718/DieboldMariano1995.pdf)

## First candidate — shrink the occurrence ranking toward overlap

Let \(R\) be the previous six-number draw, \(S\) a candidate ticket, and \(k=|S\cap R|\). Let \(q(k)\) be the standalone overlap forecast and \(M_k=\binom6k\binom{43}{6-k}\) the number of tickets with exactly \(k\) repeats. Let \(C(S\mid k)\) be the occurrence model’s probability for ticket \(S\), normalized over tickets with that repeat count.

\[
P_\lambda(S)=q(k)\left[(1-\lambda)\frac{1}{M_k}+\lambda C(S\mid k)\right],\qquad 0\leq\lambda\leq1.
\]

- **At \(\lambda=0\)** the candidate exactly reproduces standalone overlap. Use the same fallback on draws without an unambiguous previous draw.
- **At \(\lambda=1\)** occurrence controls the ranking within each repeat group. The result reproduces the full hybrid on eligible draws if that hybrid uses the same overlap masses and occurrence conditional.
- **At intermediate weights**, all seven repeat-count probabilities stay fixed. Only the probabilities of individual tickets within a group change. Fit one weight on earlier chronological development data.

Since the repeat-count mass is shared, the log-loss gain over standalone overlap on observed ticket \(S_t\) is

\[
g_t(\lambda)=\log\!\left[1+\lambda\big(M_{k_t}C(S_t\mid k_t)-1\big)\right].
\]

Use this to check whether the occurrence ranking has any room to help. The mean gain is concave in \(\lambda\). Its slope at zero is the mean of \(M_{k_t}C(S_t\mid k_t)-1\) on development draws. If the slope is zero or negative, no positive weight in this family improves development log loss over standalone overlap. If the slope is positive, fit the weight and check hits before carrying it forward. This check can be made from per-draw probabilities when the two candidates share the same repeat-count probabilities and fallbacks. [Yao et al., combining predictive distributions](https://arxiv.org/abs/1704.02030)

The earlier public-archive trial selected about **1.7% occurrence weight** on 2021–2025 draws. Applied to the later 2026 sample, it gained about **0.00004 nats per draw** over standalone overlap. This was an exploratory log-loss result from a different archive. The app’s 161-draw records were unavailable for fitting or validation, and this result supplies neither an app default weight nor a top-six result. [Markov and Bayesian follow-up](https://chatgpt.com/library?file_id=libfile_fde3_f-cd210859a9648191beec034ab22f066d_12ef01ea2d9881918607d20b5917ab2c&account_id=personal)

## Replay checks and test sequence

1. **Reproduce the existing replay.** Record the draw ID and date, predicted six labels, tie rule, log probability of the winning ticket, and inclusion probabilities for each model. Check that the candidate and all controls use identical dates and cutoffs. With one ticket per model per draw and equal weights, the paired mean hit gain must be a multiple of \(1/161\). The reported `+0.0393` implies 6.3273 hits across 161 draws. Confirm whether tie averaging, weighting, multiple runs, or a different denominator explains the result.
2. **Check the hit selector.** For a forecast with inclusion probabilities \(p_i\), the expected hits of any selected set \(A\) are \(\sum_{i\in A}p_i\). The six largest marginal probabilities therefore maximize expected hits under that forecast. Standalone overlap assigns identical probabilities to many labels. Use a predeclared common tie rule. If the gate currently uses a different selector, run the marginal selector as a matched diagnostic across all models and document any formal change to the protocol before the final replay.
3. **Fit the simplest candidate on development data.** Check the conditional gain, fit one global \(\lambda\), and compare both metrics with the existing controls on earlier chronological folds. If occurrence contributes little within repeat groups, consider one explicit ablation with Frequency as the within-group ranking. The Frequency comparison from the current replay does not establish that Frequency has better conditional rankings. Evaluate that hypothesis on development data before adding more features.
4. **Freeze one candidate and replay chronologically.** Freeze the blend weight, reference-draw rule, selector, tie handling and paired interval method before scoring a fresh period. Generate each forecast from information available at its cutoff. If several draws share an information cutoff, keep them together when pairing and resampling. Use the 161-draw replay for reproduction and diagnosis after inspecting its results. [Bürkner, Gabry and Vehtari, leave-future-out validation](https://arxiv.org/abs/1902.06281)

## Adoption decision

Evaluate the same candidate against **Occurrence, Frequency, Age, EWMA, Occurrence + Dispersion, plain freshness–dispersion concatenation, and standalone changing-regime overlap**, all on the same replay.

For **every** control, report the paired mean gain and paired 95% interval for both **mean top-six hits per draw** and **exact-ticket log loss**. The adoption gate passes only when **both observed gains and both lower bounds are strictly above zero for every control**. A candidate tied with standalone overlap at \(\lambda=0\) cannot pass this gate. If any comparison fails, retain standalone overlap and record the blocking comparison with its paired interval.

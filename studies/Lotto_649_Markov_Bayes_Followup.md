# Markov and Bayesian forecasts for Lotto 6/49

## Result

A **Bayesian Markov model for the number of repeats from the previous draw** gave the strongest new signal in this follow-up. It had the lowest log loss on the 502 draws from the earlier study. On a separate 98-draw continuation from 4 January to 3 December 2026, the combination of this model with occurrence ranking finished first. Its mean joint log loss was **16.43654** nats per draw, compared with **16.44678** for the original occurrence–dispersion affinity and **16.45341** for the uniform fair-draw forecast. Paired intervals still included zero. The result identifies a specific forecasting hypothesis to track on future draws. It leaves the size and persistence of any edge unresolved.

The previous affinity study modeled the shape of one draw. This follow-up tests a different statistic. **Overlap counts how many exact labels carry over between consecutive draws.** A compact draw can have zero repeats, and a dispersed draw can have several. [Original affinity study](https://chatgpt.com/library?file_id=libfile_fde3_f-622aa5cba0008191b56d1c7eca7e562e_12ef01ea2d9881918607d20b5917ab2c&account_id=personal)

## Markov using the previous draw

Given a previous six-number set \(R\), let \(K=|S\cap R|\) for a candidate next set \(S\). Under independent fair 6/49 draws, the number of tickets with exactly \(k\) repeats is

\[
M_k=\binom6k\binom{43}{6-k},\qquad
q_0(k)=\frac{M_k}{\binom{49}{6}}.
\]

The expected overlap is \(36/49\approx0.735\) per draw, so repeats and no-repeat draws both occur frequently by chance. Under the archive’s eligibility rule, the earlier evaluation had a mean of **0.650 repeats across 480 draws**. The 2026 evaluation had **53 repeats across 94 eligible draws**, a mean of **0.564**. These are descriptive statistics for the observed periods. The model tests whether earlier information about overlap improves actual later probability forecasts. [Coronel-Brizio et al., hypergeometric model for lotto auditing](https://arxiv.org/abs/0806.4595)

Use a one-parameter family of transitions around that exact fair law.

\[
q_\theta(k)=\frac{q_0(k)e^{\theta k}}{\sum_{j=0}^6 q_0(j)e^{\theta j}},\qquad
P(S\mid R,\theta)=\frac{q_\theta(|S\cap R|)}{M_{|S\cap R|}}.
\]

A negative \(\theta\) favors fewer repeats. A positive value favors more. At \(\theta=0\) the model returns the uniform ticket distribution. It needs one statistic per eligible draw and produces a normalized probability for all six-number sets. It can express how many repeats to expect. Number histories can still inform *which* labels fill those places.

### Learn the repeat tendency with Bayes

Use the finite grid \(\theta\in\{0,\pm0.025,\pm0.05,\pm0.10,\pm0.20,\pm0.40\}\). The prior puts half its mass on zero and shares the rest equally across the ten alternatives.

- **Static overlap.** Assume one unknown \(\theta\) throughout the archive. Update its probability by the likelihood of each completed date’s overlap observations, then average the forecast over the posterior grid.
- **Changing overlap regimes.** Before each draw date, retain the previous latent state with probability \(1-1/250\). With probability \(1/250\), redraw the state from the grid prior. Average the class forecast over the filtered state distribution. The reset lets the model adjust if repeat behavior changes. It is an assumption about the model’s memory and supplies no evidence of an equipment or procedure change. This finite-state filter is related to Bayesian change-point methods. [Adams and MacKay, Bayesian online changepoint detection](https://arxiv.org/abs/0710.3742)

For example, if the model assigns 50% to **zero repeats**, every eligible no-repeat ticket in the overlap-only model gets probability \(0.50/\binom{43}{6}\). If the next draw has zero repeats, its likelihood updates the repeat state. It updates only the group forecast because every ticket in that group had the same score. For formal audits, use the historical archive’s independently verified rules and procedures for any proposed change point.

### Combine the repeat forecast with occurrence

Keep the previous study’s occurrence weights \(P_O(S)\). Let \(r_O(k\mid R)\) be the total probability those weights already give to tickets with \(k\) repeats. Let \(q_B(k)\) be the new Bayesian Markov overlap forecast. Replace the occurrence model’s group probability while preserving its ranking within each group.

\[
P_{O+B}(S\mid R)=P_O(S)\frac{q_B(|S\cap R|)}{r_O(|S\cap R|\mid R)}.
\]

For product weights \(w_i\), compute \(r_O(k\mid R)=e_k(w_R)e_{6-k}(w_{R^c})/e_6(w)\), where \(e_j\) is the degree-\(j\) elementary symmetric polynomial. The two groups contain six and 43 labels. A coefficient dynamic program gives all seven class probabilities without enumerating tickets. In this experiment the hybrid used full replacement of the overlap probabilities. When the preceding date had multiple draws and provided no unique reference, the hybrid used occurrence alone.

## Other hypotheses evaluated

| Model | Hypothesis and implementation |
|---|---|
| Bayesian static shape | Some gap–span classes have different long-run probabilities. The same six classes from the original study receive a Dirichlet prior centered on their fair frequencies. Within a class, tickets are uniform. |
| Bayesian shape Markov | The previous draw’s class changes the probabilities of the next class. Each row of the six-by-six matrix receives its own fair-centered Dirichlet prior. The posterior mean gives the transition forecast. |
| Bayesian one-ball bias | A single unknown label has a persistent inclusion rate that differs from \(6/49\). Give each label prior probability \(1/49\), use a fair-centered Beta prior for its inclusion rate, and draw the other labels uniformly conditional on its presence or absence. Average over which number is biased and over the Beta posteriors. |
| Bayesian model average | Give the exact fair model 50% prior weight and each of the five alternatives, including static and changing overlap, 10%. Update these weights from the archive and mix posterior predictive distributions. This model combines competing hypotheses and retains a uniform component. |

For the shape, shape Markov and one-ball models, average concentration values 50, 250 and 1,000 using equal prior weights and posterior weights from exact marginal likelihood. The one-ball component tests a specific sparse bias hypothesis. Bias spread across several labels would call for a different prior and enough data to identify it. Bayesian model averaging generalizes the mixture across the candidate hypotheses. [Hoeting et al., Bayesian model averaging](https://doi.org/10.1214/ss/1009212519) · [Examples of Dirichlet transition priors](https://pmc.ncbi.nlm.nih.gov/articles/PMC9041774/)

## Backtest

The historical portion uses the same corrected 2,505-draw public archive as the original study. Five late-December 2025 draws extend the history before the 2026 scores begin. Two public archives agree on all **98** evaluated 2026 draws, including multiple draws on the same date. The earlier series retains the original study’s data and coverage limitations. The user’s app archive remains untested. [Original public CSV](https://github.com/LotoRO-AI/loto-ro-data/blob/main/Arhiva_Loto_6_din_49.csv) · [Loto49 archive](https://www.loto49.ro/arhiva-loto49.php) · [Ponturi 2026 archive](https://ponturi.ro/loto/loteria-romana/6-49/arhiva-2026/) · [Loteria Română results](https://www.loto.ro/loto-new/newLotoSiteNexioFinalVersion/web/app2.php/jocuri/649_si_noroc/rezultate_extragere.html)

Generate all forecasts for a date from information available before that date. Where the immediately preceding date has one draw, use that result as the reference. If that preceding date has multiple draws, use the fair ticket law for the overlap-only and shape-Markov models and skip their transition updates for the target date. The original occurrence and affinity settings are carried forward. The Markov settings use fixed priors and a fixed reset probability while updating posterior state over time. The 2021–2025 interval was already seen in the original work. The separate 2026 continuation is a retrospective out-of-time test, with no search over hyperparameters on its results for the reported specifications. [Bürkner, Gabry and Vehtari, leave-future-out validation](https://arxiv.org/abs/1902.06281)

| Model | 502 draws, Mar 2021–Dec 2025 | 98 draws, Jan–Dec 2026 |
|---|---:|---:|
| Fair uniform | 16.45341 | 16.45341 |
| Original occurrence | 16.45235 | 16.44759 |
| Original occurrence–dispersion affinity | 16.45462 | 16.44678 |
| Bayesian static shape | 16.45701 | 16.45161 |
| Bayesian shape Markov | 16.45533 | 16.45511 |
| Bayesian static overlap | 16.45334 | 16.45226 |
| Bayesian changing overlap regimes | **16.45203** | 16.43752 |
| Bayesian one-ball bias | 16.45347 | 16.45300 |
| Bayesian model average | 16.45357 | 16.45028 |
| Occurrence + changing overlap regimes | 16.45351 | **16.43654** |

Scores are mean joint negative log likelihood in nats per draw. Lower is better. The previous occurrence and affinity scores were reproduced exactly on the earlier period. On the recent period, the hybrid gained **0.01024 nats per draw** over the original affinity, with a paired 95% block-bootstrap interval of **[−0.01148, +0.03420]**. Its gain over the changing overlap model was just **0.00098**, with interval **[−0.00433, +0.00616]**. The incremental value of the occurrence ranking within each overlap class is unresolved. The overlap-only gain over uniform was **0.01589**, with interval **[−0.00999, +0.04458]**. These are exploratory intervals from 10,000 circular bootstrap replicates using consecutive blocks of ten evaluation dates and preserving same-date groups. [Gneiting and Raftery, strictly proper scoring rules](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf)

### Fair-null simulation and sensitivity

I also simulated 30,000 independent fair overlap histories for the 2026 dates, keeping the date schedule, eligibility rule and initial model state fixed. Under the fair reference, conditional on any previous eligible set the next overlap has the same hypergeometric law. The simulated score of the changing-overlap model reached or exceeded its observed score about **1.18%** of the time. This is a focused, unadjusted comparison with the fair null for that model and sample. The block bootstrap addresses a different question about uncertainty in the observed average predictive gain. This follow-up examined several models, so the nominal simulation tail is exploratory.

As a sensitivity check, a new fixed negative repeat tilt of −0.10 at the start of 2026 crossed the simulated 5% fair threshold in **18%** of runs. A tilt of −0.20 crossed it in **40%**, and −0.30 in **67%**. The simulation probes this model and evaluation schedule under specified shifts. It assumes constant tilt within the new window. It shows why a 98-draw test has limited ability to distinguish subtle effects from randomness.

## What to take into the app

The candidate to advance is **changing-regime overlap**, with the original occurrence model retained as a separate comparator. The hybrid is worth logging in parallel because it assigns different scores to tickets within the same overlap class. Keep the fair model in every comparison. Log each date’s seven repeat probabilities, the full-ticket probability of the outcome, and the gain against uniform and occurrence. Freeze the settings before the next prospective evaluation and score each model on the same future draws. That comparison will show whether the recent repeat pattern persists and whether occurrence ranking adds value.

A further Markov experiment can use how long each number has been absent as a small number of pooled states. Fit a shared age-dependent hit-rate model, with shrinkage toward the flat fair rate, and pass its number scores through the same fixed-six normalizer used for occurrence. A full history of 20 hit/miss bits has up to \(2^{20}\) states per label and few repeated contexts in a few hundred draws. Pooling into low-order transition or age states makes the hypothesis testable. Measure the extra joint log-score gain from these features over the occurrence model’s existing freshness term. This further age-state model was outside the measured pilot.

### Replication record

The normalized 2026 data hash is `6337794813179b6d392db69853b4cc29b966a4d5dee262c9f3b138f031a47cb7`. The hashed text contains chronological `YYYY-MM-DD,n1,n2,n3,n4,n5,n6` rows without a header or trailing newline, with sorted number labels and sorted sets on the same date. The bootstrap seed was `20261205` and the Monte Carlo seed was `20261206`. All reported ticket likelihoods use exact normalization. The study uses joint log loss to score the probabilities assigned to the observed six-number sets. Top-six match rates remain unmeasured.

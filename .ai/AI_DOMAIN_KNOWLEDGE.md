# iLotto domain knowledge

## Draws and tickets

- A draw is an observed outcome. A ticket is a proposed selection. Both contain exactly six distinct integers from 1 through 49 inclusive.
- Match selections without regard to the order in which the six numbers are presented. Use a stable order for storage and display.
- Identify a historical draw by its date and a draw identifier or sequence when needed. Validate identities for duplicates and conflicts. Keep same-day ordering metadata explicit and resolve ambiguous ordering from documented source evidence before depending on it.
- Label synthetic histories and preserve their identity through tests, manifests, and reports. Record the source and version of historical data.
- Historical replay requires a verified snapshot and reconciliation sidecar. Match each draw to the official archive and document any month without draws. For a shared date, retain the published main then supplementary sequence. Calendar days without a draw do not advance the draw index.

## Forecasts and features

- The target is the draw being forecast or evaluated. The cutoff is exclusive. Eligible history precedes it.
- Occurrence records whether each number appeared in an observed draw. Freshness counts the completed draws since a number last appeared, as of the feature's cutoff. Give numbers unseen in the available history an explicit, consistently handled state.
- A training sample pairs a window of earlier observations with a later target. Apply the same feature definitions and number ordering at training and inference.
- Use only pre-cutoff observations for features, model fitting, normalization, and tuning. In walk-forward evaluation, set the cutoff to the start of the target date. Make and record that day's forecasts from earlier dates, then add its outcomes to the history available for future forecasts.
- The freshness experiment uses occurrence, 20- and 100-draw frequencies, scaled age with an unseen mask, and an EWMA with a 10-draw half-life. The report also includes last-hit freshness, which halves every ten completed draws since the last hit.

## Baselines and outcomes

- A fair independent draw gives each of the 49 numbers the same marginal inclusion probability of `6/49`. A number's historical absence describes the observed history.
- A hit is a number in both the ticket and the observed draw. Use an equal number of uniform random tickets, the same target draws, and the same duplicate-ticket policy when comparing portfolios.
- Distinguish a ranking score, a marginal estimate for one number, and the probability of a six-number ticket outcome. Report held-out results, evaluation boundaries, and uncertainty appropriate to the number of draws evaluated.

Use the [testing guide](AI_TESTING.md) for examples of what to verify and the [project context](AI_PROJECT_CONTEXT.md) for open requirements.

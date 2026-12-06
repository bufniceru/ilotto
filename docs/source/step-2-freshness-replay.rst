Step 2. Reconcile Lotto history, backtest freshness inputs, and export Excel
============================================================================

:doc:`Step 1 <standalone-lstm-port>` provided the standalone LSTM. This step
connected it to the verified Romanian Lotto 6/49 archive and recorded the
results in a reproducible workbook.

This page records the original four-variant run. See
:doc:`implementation-design` for the current single-model replay.

Plan
----

- Reconcile the supplied YAML against the official Lottery archive. Publish a
  separate verified snapshot with provenance, monthly coverage, corrected
  dates, and official main and supplementary order.
- Compare occurrence, frequency, age, and EWMA inputs using completed
  frequency windows and a fresh LSTM fit on each eligible draw date. Select
  the feature set on development data and evaluate it on a chronological
  holdout against fair-draw baselines.
- Export every draw with its prediction status, all evaluated marginal
  estimates and ticket scores, and the occurrence study's statistics. Include
  the reconciliation evidence and 2,000 simulated fair histories.

Implementation
--------------

**Verified history.** The ``ilotto history reconcile`` command retrieves each
covered month, compares original and published draw identities, and writes
``verified_history.yaml`` with a ``reconciliation.json`` sidecar. The archive's
main and supplementary markers establish same-day order. The official
bulletin resolves the sequence for December 1, 2019. The 2020 suspension is
recorded as evidence of months without draws.

**Causal replay.** The ``ilotto backtest`` command checks the verified
snapshot, precomputes the four nested input sets, and refits by draw date.
The replay saves each forecast's date, model, marginal estimates, and scores.
The report reconstructs training counts from the saved history and settings.
The last 20% of draw dates are held out for the feature set selected by
development Brier score.

**Excel export.** The ``ilotto report-data`` command combines saved forecasts
with the occurrence diagnostics. The bundled spreadsheet runtime builds the
workbook from those tables. The finalizer adds official source links and
checks the saved draw rows, probabilities, scores, and chart bindings before
publishing the workbook.

See :doc:`implementation-design` for the data flow and scoring details and
:doc:`getting-started` for the commands.

Reference run
-------------

The recorded run ``freshness-20261205T155308Z-94805379`` spans January 6,
2019 through December 3, 2026. Reconciliation checked 96 monthly pages
and verified 811 draws on 777 dates. It added four draws, corrected 16
dates, and corrected five draw IDs.

.. list-table::
   :header-rows: 1
   :widths: 31 15 54

   * - Stage
     - Draws
     - Detail
   * - Feature warm-up
     - 119
     - Builds complete frequency sequences.
   * - Training warm-up
     - 64
     - Accumulates eligible training targets.
   * - Development
     - 467
     - Scored from December 24, 2020 through May 25, 2025.
   * - Holdout
     - 161
     - Scored from May 29, 2025 through December 3, 2026.

The four development comparisons selected **Occurrence**. The replay scored
628 draws in total and ran 1,936 date-and-model fits. On holdout, the
Occurrence model had a Brier score of 0.108541 against the fair baseline
of 0.107455. It averaged 0.6894 ticket hits per draw against the fair
expectation of 0.7347. The paired 95% interval for the difference in mean
hits against the fair expectation was -0.174 to 0.086.

Verification
------------

- The 19 CPU tests passed. They covered draw validation, reconciliation,
  feature and target alignment, same-day and future-outcome isolation,
  seeded evaluation, and censoring of open gaps.
- The saved workbook passed checks on all 21 sheets, including 811 draw
  rows and 2,029 forecast detail rows. The checks independently recalculated
  scores and reconciled pair and overlap totals. Workbook formulas and
  worksheet order also passed validation.
- The run manifest records the source fingerprints, cutoffs, configuration,
  seed, and runtime. Use its saved run directory to regenerate the report.

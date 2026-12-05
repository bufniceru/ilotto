Step 3. Dispersion inputs and progressive LSTM backtest
=======================================================

:doc:`Step 1 <standalone-lstm-port>` provided the standalone LSTM.
The Step 2 freshness experiment supplied the verified archive and the Excel
layout used here. Its write-up is on the ``freshness_implementation`` branch
at revision ``d156443``.

.. code-block:: console

   git show d156443:docs/source/step-2-freshness-replay.rst

Plan
----

- Apply the archived chronology to the supplied history and fill the
  documented gaps through November 29, 2026.
- Add 35 proximity and dispersion inputs to the 49 occurrence indicators
  and compare both model specifications on the same target dates.
- Fit each model from scratch at every eligible date, using precomputed
  inputs and an exclusive start-of-date cutoff. Compare both models on
  the final 20% of dates against fair marginal and ticket references.
- Save the replay and export an Excel report with every draw's prediction
  status, both models' scores, and the geometry statistics. Document how
  to reproduce the workbook from the saved run.

Implementation
--------------

**History.** The loader checked the 807 supplied draws against the archived
verification. It applied the official dates and IDs and included the three
archive additions within the replay period. The workbook and replay
snapshot retain the original-to-official draw mapping.

**Model inputs and replay.** :doc:`proximity` defines the 84-column feature
order. The replay cached feature rows and 20-draw windows and began scoring
once 64 eligible training targets were available. Each date and model had
a fresh fit and one set of marginal estimates. Main and supplementary
outcomes on a shared date used the same cutoff and were scored separately.

**Reporting.** ``ilotto backtest`` saved the manifest, validated data, and
forecasts. ``ilotto report-data`` reopened that run and generated the
geometry and forecast tables. The Excel exporter used the freshness
workbook's Summary layout, ticket hit chart, filters, and draw status
columns. See :doc:`getting-started` for the commands and
:doc:`implementation-design` for the data flow.

Recorded results
----------------

Run ``dispersion-20261205T171213Z-b2973bfc`` covered **810 draws on 776
dates**, from January 6, 2019 through November 29, 2026. The first forecast
date was October 24, 2019. Holdout started May 25, 2025. The replay ran
**1,388 fits across 694 eligible dates** in 194.1 seconds with four CPU
threads and base seed 42.

.. list-table::
   :header-rows: 1
   :widths: 36 16 48

   * - Replay stage
     - Draws
     - Status
   * - Feature warm-up
     - 20
     - Awaited a complete 20-draw window.
   * - Training warm-up
     - 64
     - Accumulated eligible training targets.
   * - Development
     - 565
     - Scored for both models.
   * - Holdout
     - 161
     - Scored for both models.

.. list-table::
   :header-rows: 1
   :widths: 43 17 17 23

   * - Holdout comparison
     - Brier score
     - Log loss
     - Mean ticket hits
   * - Occurrence
     - 0.108469
     - 0.376641
     - 0.714286
   * - Occurrence + Dispersion
     - 0.108912
     - 0.378508
     - 0.708075
   * - Exact fair reference
     - 0.107455
     - 0.371776
     - 0.734694

Adding dispersion raised the holdout Brier score by 0.000442, with a paired
95% block-bootstrap interval of 0.000043 to 0.000816. The sampled uniform
ticket averaged 0.720497 hits. The joint rolling comparison against simulated
fair histories had a Monte Carlo p-value of 0.8961. These results describe
the recorded historical replay with one training seed.

Verification
------------

- All 14 CPU tests passed, including the study's worked examples,
  archive mapping, feature ordering, and same-date and future-outcome
  isolation.
- Saved-file checks verified 22 worksheets, 810 draw rows, and 1,452
  forecast rows. The checks independently recalculated ticket intersections
  and marginal scores and verified formula caches, chart bindings, and
  worksheet structure.
- Native Excel automation was unavailable in the Windows session for this
  run. The workbook verification inspected the saved XLSX.

Implementation design
=====================

The CLI coordinates importable Python modules. Reconciliation establishes the
historical record. The replay builds causal features, fits and scores one
full-input LSTM per eligible date, and saves its outputs. The Excel exporter
reads the saved results.

.. code-block:: text

   Source YAML + official monthly results
       -> verified_history.yaml + reconciliation.json
       -> occurrence, frequency, age, and EWMA feature rows
       -> date cutoffs and expanding-window LSTM fits
       -> 49 marginal estimates, six picks, and scores
       -> manifest.json + forecasts.json
       -> report.json + freshness_backtest.xlsx

Module responsibilities
-----------------------

.. list-table::
   :header-rows: 1
   :widths: 31 69

   * - Module
     - Responsibility
   * - ``ilotto.history`` and ``ilotto.reconcile``
     - Parse the YAML, verify published draws, match original and official
       identities, and publish the verified snapshot and evidence.
   * - ``ilotto.features``
     - Build occurrence, rolling frequency, age, mask, and EWMA tensors.
   * - ``ilotto.backtest`` and ``ilotto.models``
     - Prepare cutoff-aligned sequences, fit :py:class:`~ilotto.models.LottoLSTM`,
       turn logits into marginal estimates, and score the walk-forward replay.
   * - ``ilotto.runs`` and ``ilotto.artifacts``
     - Publish completed runs with fingerprints, settings, and saved forecasts,
       then reopen them for reporting.
   * - ``ilotto.diagnostics`` and ``ilotto.reporting``
     - Produce tabular scores, occurrence diagnostics, and fair-history
       simulations from a saved run.
   * - Excel export scripts
     - Author the workbook with the bundled spreadsheet runtime, add official
       source links, and verify the saved workbook.

Verified history
----------------

The input uses ``lotto_results.draws`` rows with a date, a positive draw ID
within that date, and six distinct integers from 1 to 49. Reconciliation
checks the `Romanian Lottery results archive <https://www.loto.ro/loto-new/newLotoSiteNexioFinalVersion/web/app2.php/jocuri/649_si_noroc/rezultate_extragere.html>`_
month by month over the requested date range. It first
matches by date and number set, then resolves an unambiguous date correction
when the same six numbers appear within seven days. It adds published draws
missing from the source and orders each date's main draw before its
supplementary draw. A published bulletin resolves ambiguous order when the
archive needs supporting evidence.

The verified snapshot gets its own directory. Its sidecar records monthly
coverage, official links, retrieval times, row-level changes, and SHA-256
fingerprints. Documented months without draws remain in the coverage
evidence. The replay checks the snapshot bytes, draw count, month coverage,
and official rows against that sidecar before fitting. A verified JSON bundle
contains the draw rows and the same reconciliation evidence. Its snapshot
fingerprint covers the draw data in canonical JSON form, and its evidence
records the source snapshot fingerprint.

Progressive training and evaluation
-----------------------------------

``prepare_replay`` computes the :doc:`feature rows <freshness>` once and
precomputes sequence indices and training tensors. For each draw date, the
cutoff is its first draw's position in the verified history. The sequence
ends immediately before that position. The training prefix contains eligible
labels from earlier dates, including both labels when an earlier date had
two draws. Each eligible date starts with a fresh fit.

The default fits use a 16-unit, single-layer LSTM with 0.1 dropout, 12 epochs,
and batches of 64. AdamW uses a learning rate of 0.003 and weight decay of
0.01. The training loss combines binary cross-entropy on the 49 logits with
a ranking loss weighted by 0.25. For each training draw, the ranking term
averages the softplus of the score differences between the six highest-scoring
wrong picks and the six winning numbers. This encourages the winners to rank
higher near the ticket cutoff. The default base seed is 42. The fit seed adds
the target date's ordinal, and the CLI defaults to four CPU threads.

The final 20% of unique draw dates, rounded up, form the holdout. The same
343-input model and training objective apply throughout both periods. During
holdout, each refit uses the outcomes from earlier dates as they become
available.

Scoring and baselines
---------------------

The LSTM returns 49 logits. A common offset before the sigmoid makes the
49 marginal estimates sum to six. The highest six estimates form a ticket,
with equal estimates ordered by number. All draws on the same date share the
forecast and one seeded uniform ticket. Each draw is scored against its own
winning numbers.

Brier score and log loss average across all 49 numbers. Their fair reference
is a constant estimate of ``6 / 49``. Ticket evaluation compares the match
count with a sampled uniform ticket and the exact fair hit distribution.
The report gives paired 95% holdout intervals using 2,000 bootstrap
replicates of contiguous blocks of ten draw dates. This keeps both outcomes
from a shared date together.

Reports and reproducibility
---------------------------

The run manifest records the history and forecasts fingerprints, split
dates, model settings, training objective, seed, software versions, and
replay runtime. Versions 3 and 4 record 343 inputs per draw. Version 3 saves
the YAML and evidence files, and version 4 saves the verified JSON bundle.
Reporting also reads the 294-input single-model runs in version 2 and the
original feature-set comparisons in version 1. The draw history view uses the
recorded selection from each run.

The occurrence diagnostics include frequencies, open and completed gaps,
gap survival, age-specific hit rates, time blocks, streaks, transitions,
autocorrelation, pairs, and consecutive-draw overlap. The audit repeats the
count, rolling-count, and pair scan on 2,000 fair histories. Each simulated
draw samples six distinct uniform numbers. The observed joint maximum is
compared with the simulated maxima.

See :ref:`export-excel` for the export commands and
:doc:`step-2-freshness-replay` for the verified reference run.

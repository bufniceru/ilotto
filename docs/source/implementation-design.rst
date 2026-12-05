Implementation design
=====================

The CLI coordinates importable Python modules. A historical replay produces
one forecast per eligible date and model. The report verifies the saved
forecasts and builds workbook tables in a separate step.

.. code-block:: text

   Supplied YAML + verified snapshot + reconciliation evidence
       -> draw keys, official order, and inclusive replay date range
       -> 49 occurrence inputs or 84 occurrence and dispersion inputs
       -> cached input windows and earlier training targets
       -> fresh LSTM fits at the start of each eligible date
       -> marginal estimates, tickets, and per-draw scores
       -> saved replay -> report tables -> verified Excel workbook

Module responsibilities
-----------------------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Module
     - Responsibility
   * - ``ilotto.cli`` and ``ilotto.history``
     - Parse commands and validate history, archived identities,
       provenance, and date coverage.
   * - ``ilotto.geometry`` and ``ilotto.features``
     - Calculate draw geometry and construct the ordered occurrence and
       dispersion feature rows as float32 tensors.
   * - ``ilotto.backtest`` and ``ilotto.models``
     - Prepare date-aligned inputs, refit :py:class:`~ilotto.models.LottoLSTM`,
       convert its output to marginal estimates, and evaluate forecasts.
   * - ``ilotto.runs`` and ``ilotto.artifacts``
     - Stage and publish complete runs, bind input and output fingerprints,
       and validate a saved replay on reopen.
   * - ``ilotto.diagnostics`` and ``ilotto.reporting``
     - Compute geometry comparisons, aggregate scores, and write typed
       workbook tables.
   * - Excel export scripts
     - Author the workbook, recalculate its formulas, add source links,
       and check the saved workbook against the report data.

History and date cutoffs
------------------------

The source and verified YAML files use ``lotto_results.draws``. Each row has
an ISO date, a positive draw ID within that date, and six distinct integers
from 1 to 49. The parser sorts the numbers and rejects duplicate draw keys.
The archive supplies official ordering and the mapping back to the supplied
keys.

The loader checks the source and verified fingerprints, monthly counts,
and matching number sets in the reconciliation evidence. It accepts a
match after normalizing CRLF to LF and records raw and LF-normalized hashes
for both YAML files. The replay selects draws within the requested date
range in verified order.

Every draw on a target date shares its exclusive cutoff at midnight in
Europe/Bucharest. If a date has a main and supplementary draw, both
predictions use the same input window ending on an earlier date. The two
outcomes are scored individually and can enter fitting and features for
subsequent dates.

Progressive fitting
-------------------

The replay calculates :doc:`feature rows <proximity>` once and caches the
lookback windows and target indices. A complete window contains 20 earlier
draws. A date becomes eligible for scoring when at least 64 earlier training
targets have complete windows. The fitting step takes the eligible prefix
of each model's cached tensor and uses fresh model and optimizer state.

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Setting
     - Default
   * - Input tensor
     - ``(batch, 20, 49)`` for Occurrence or ``(batch, 20, 84)`` for
       Occurrence + Dispersion
   * - Network
     - One LSTM layer with 16 hidden units, 0.1 dropout, and 49 output logits
   * - Optimization
     - Binary cross-entropy on the logits, AdamW, 12 epochs, batches of 64,
       learning rate 0.003, and weight decay 0.01
   * - CPU execution
     - Four threads and base seed 42

Model initialization and batch shuffling use the base seed plus the date
ordinal. The final 20% of unique draw dates, rounded up, form the holdout.
Both model specifications run throughout development and holdout. Each
fit uses outcomes available at its date cutoff.

Predictions and fair references
-------------------------------

The model returns one logit per number. A common shift to the 49 logits
before the sigmoid makes the marginal estimates sum to six. The model
ticket uses the six largest estimates, with ties resolved by ascending
number. Both models use the same sampled uniform ticket for a date. Its
seed is the base seed multiplied by 1,000,003 plus the date ordinal.

.. list-table::
   :header-rows: 1
   :widths: 23 43 34

   * - Measure
     - What is scored
     - Fair reference
   * - Brier score
     - Mean squared error over the 49 binary inclusion outcomes
     - Constant probability ``6/49`` per number
   * - Log loss
     - Mean negative Bernoulli log likelihood over the same outcomes
     - Constant probability ``6/49`` per number
   * - Ticket hits
     - Count of numbers shared by the ticket and winning set
     - One sampled uniform ticket and the exact hypergeometric distribution,
       with mean ``36/49``

The holdout report estimates paired 95% intervals from 2,000 moving-block
bootstrap replicates of contiguous blocks of ten dates by default. This
keeps outcomes on shared dates together. The geometry audit compares the
largest absolute rolling z-score across ranks, cluster thresholds, and
complete windows of 50, 100, and 250 draws. It repeats that scan on 2,000
seeded fair histories to account for overlapping windows.

Saved runs and workbook regeneration
------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - File
     - Role
   * - ``source_history.yaml``, ``verified_history.yaml``, and
       ``reconciliation.json``
     - Byte-identical copies of the validated inputs and archive evidence.
   * - ``replay_history.json``
     - Frozen replay rows with original and official keys, roles, and
       winning numbers.
   * - ``manifest.json``
     - Version, fingerprints, feature order, cutoff dates, settings, seeds,
       runtime versions, and elapsed replay time.
   * - ``forecasts.json``
     - Per-date and per-model estimates, tickets, fit metadata, and scores
       for the draws on each date.
   * - ``report.json`` and ``dispersion_backtest.xlsx``
     - Typed tables rebuilt from the saved replay and the validated
       spreadsheet published from those tables.

The report command verifies artifact hashes, feature schemas, forecast
identities, tickets, and saved scores before rebuilding the tables. The
:ref:`export workflow <export-dispersion-workbook>` takes these tables as its
input, and :doc:`step-3-dispersion-replay` records the historical run.

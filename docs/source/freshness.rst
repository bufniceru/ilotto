Freshness inputs
================

The Freshness experiment uses a number's recent occurrences to describe the
history available at a forecast cutoff. The time unit is a completed draw.
The feature builder emits one row after each observed draw. Each per-number
feature block contains 49 values in ascending number order.

Occurrence and frequency
------------------------

The occurrence value is 1 when a number appears in the draw and 0 otherwise.
Each draw supplies exactly six hits. A rolling frequency is the number of hits in the
last 20 or 100 draws divided by that window's length, including the draw that
ends the window. **Feature History** records the observed coverage and counts
while a window fills. The corresponding frequency is blank until the full
window is available.

The full-history frequency divides a number's cumulative hits by the number
of observed draws through that feature row. Each draw receives equal weight.
**Feature History** shows this rate in **Full-history frequency**.

Last-hit age and freshness
--------------------------

Age is the number of completed draws since the last hit. It is zero on a
feature row whose draw includes that number. Dates when no draw took place
leave age unchanged.

The model receives the scaled age ``age / (age + 10)`` and a mask for numbers
with no observed hit. An unseen number gets a scaled-age input of zero and a
mask of one. In Excel, its raw age is blank and the number of observed draws
gives the lower bound on its age.

The report also shows last-hit freshness, ``2 ** (-age / 10)``. It is one
immediately after a hit and halves every ten completed draws. For example, in
a synthetic history where number 17 last hit on draw 30 and the latest
observation is draw 40, its age is 10, its scaled age is 0.5, and its last-hit
freshness is 0.5. If number 49 has yet to hit in those 40 draws, its age is
unknown with a lower bound of 40.

Exponentially weighted frequency
--------------------------------

The exponentially weighted moving average (EWMA) combines all observed hits
with more weight on recent draws. It starts at the fair per-number rate of
``6 / 49`` and updates after each observed draw.

.. code-block:: text

   alpha = 1 - 2 ** (-1 / 10)
   ewma_after_draw = alpha * occurrence + (1 - alpha) * ewma_before_draw

An observation's contribution has a half-life of ten draws. The last-hit
freshness score uses the latest hit's age. EWMA incorporates earlier hits as
well.

Inputs to the freshness LSTM
----------------------------

One LSTM receives all seven feature blocks together. Each feature row has
343 values, with 49 values per block.

.. list-table::
   :header-rows: 1
   :widths: 55 45

   * - Feature block
     - Inputs per draw
   * - Occurrence
     - 49
   * - 20-draw frequency
     - 49
   * - 100-draw frequency
     - 49
   * - Scaled age
     - 49
   * - Unseen-number mask
     - 49
   * - EWMA
     - 49
   * - Full-history frequency
     - 49

The LSTM receives a 20-step sequence of these rows. Supplying all 20 rows
with complete frequency windows takes at least ``100 + 20 - 1 = 119`` earlier
draws. The replay also requires 64 eligible earlier training targets before
it issues a forecast.

The forecast cutoff is the start of the target date in Europe/Bucharest.
Main and supplementary draws on that date use the same earlier sequence.
Their recorded outcomes become available to forecasts on later dates.

Interpreting the outputs
------------------------

The model produces 49 experimental marginal estimates, one for each number.
The top six estimates identify the forecast ticket. The report scores
per-number estimates with Brier score and log loss, and scores the ticket
by the number of matching labels. A fair independent draw gives each number
a probability of ``6 / 49`` at every cutoff. Any six picks based on earlier
history have a fair expected hit count of ``36 / 49`` per draw.

See :doc:`implementation-design` for the split and scoring rules,
:doc:`getting-started` for the workbook walkthrough, and the repository's
``studies/Lotto_649_Occurrence_Study.md`` for the occurrence study.

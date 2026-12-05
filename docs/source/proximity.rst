Proximity and dispersion
========================

Proximity describes how close the six winning numbers are on the number line
from 1 through 49. Dispersion describes how those numbers spread out. The
feature builder sorts the numbers and calculates one row of measurements
after each observed draw. The
:download:`dispersion study <../../studies/Lotto_649_Dispersion_Study.md>`
derives the exact fair-draw reference distributions.

Work through one draw
---------------------

Take the study's illustrative draw ``(3, 5, 6, 19, 21, 45)``. Its five gaps
between consecutive ranks are ``(2, 1, 13, 2, 24)``. The **span** from 3 to
45 is 42. On a circle of 49 labels, the **wrap gap** from 45 back to 3 is
7. The five interior gaps and the wrap gap sum to 49.

At each rank, the nearest linear neighbor is the closer adjacent rank.
The endpoints each have one neighbor. The six nearest distances are
``(2, 1, 1, 2, 2, 24)``. There are three pairs within distance 2, including
the pairs ``(3, 5)``, ``(5, 6)``, and ``(19, 21)``.

To find **clusters** at threshold 2, join consecutive ranks across gaps of
2 or less. This produces three components, ``(3, 5, 6)``, ``(19, 21)``,
and ``(45)``. The largest has three members. Its endpoints are three units
apart because each successive gap meets the threshold. Subtract the exact
fair expected count at the same span from the observed component count to
get the **span-adjusted cluster count**.

If the next draw is ``(4, 6, 7, 20, 22, 46)``, each rank moves one unit.
The mean absolute rank displacement, or **Wasserstein distance**, is 1.
The shape distance is 0 because subtracting each minimum and dividing by
its span gives identical relative positions.

Inputs in model order
---------------------

**Occurrence** uses 49 binary indicators in number order.
**Occurrence + Dispersion** appends the following 35 columns to each
occurrence row, giving 84 inputs per draw.

.. list-table::
   :header-rows: 1
   :widths: 37 10 53

   * - Columns
     - Count
     - Encoding
   * - Sorted ranks 1 through 6
     - 6
     - Subtract the exact fair mean for each rank and divide by its fair
       standard deviation.
   * - Five consecutive gaps
     - 5
     - Divide each gap by 48.
   * - Mean nearest distance, maximum gap share, spacing entropy
     - 3
     - Divide the mean nearest distance by 48. The maximum gap share is
       the largest gap divided by span. Entropy measures the evenness of
       the five gap shares on a scale from 0 to 1.
   * - Close-pair counts
     - 4
     - Count the pairs within radii 1, 2, 3, and 5 in that order. Divide
       each count by the 15 possible pairs.
   * - Largest component and span-adjusted cluster count
     - 8
     - For each threshold 1, 2, 3, and 5, divide largest component size by
       6 and the difference from the fair cluster count at that span by 5.
   * - Signed rank changes
     - 6
     - Subtract the previous draw's rank from the current rank and divide
       by 48.
   * - Wasserstein distance, shape distance, lag available
     - 3
     - Divide the raw distance by 48. Calculate the shape distance on
       rescaled ranks. Use a flag of 1 when the previous draw is available.

The first observed draw has zero-filled movement inputs and a lag flag of 0.
Its raw movement measurements appear blank in the workbook. All rows use
the verified date and draw-ID order. See :doc:`implementation-design` for how
complete earlier dates enter a forecast window.

Geometry in the workbook
------------------------

- **Feature History** records ranks, gaps, span, wrap, proximity counts,
  cluster summaries, and movement in their original units. **Model Inputs**
  records the actual scaled values that enter the model.
- **Components** and **Component Movement** show group members, intervals,
  appearances, and disappearances for each threshold. The report matches
  components one-to-one between consecutive draws by maximizing total member
  Jaccard similarity, with a minimum match of one third.
- **Rank and Spacing**, **Close Pairs**, and **Cluster Counts** compare
  observed geometry with exact values under uniformly sampled six-number
  sets. **Rolling Stats** and **Fair Audit** compare historical changes
  with simulated sequences of independent fair draws.

Fair draws can contain short gaps and clusters. The exact and simulated
references show how often those patterns arise by chance. The holdout
scores in :doc:`step-3-dispersion-replay` measure the performance of the two
forecast inputs on later draws.

Getting started
===============

Run the historical replay
-------------------------

Use Python 3.12 and ``uv``. Run the following commands from the repository
root in one PowerShell session.

The example uses ``data/history.yaml`` and the archived
``verified_history.yaml`` from the freshness run. Keep
``reconciliation.json`` beside the verified YAML. The evidence connects the
supplied draw keys and winning numbers to the official dates and draw order.
The inclusive end date in this example is November 29, 2026.

.. literalinclude:: ../dispersion-excel.md
   :language: powershell
   :start-at: uv sync --locked
   :end-before: ```

The last line of the replay output is the new run directory. The example
stores it in ``$ilottoRun`` for reporting. To resume in another terminal,
set ``$ilottoRun`` to the directory containing the saved ``manifest.json``.

Command options
---------------

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - ``backtest`` option
     - What it controls
   * - ``--history``
     - Supplied YAML. Defaults to ``data/history.yaml``.
   * - ``--verified-history``
     - Required path to the archived YAML with the reconciliation sidecar
       in the same directory.
   * - ``--through``
     - Required inclusive end date in ``YYYY-MM-DD`` format, within the
       archive's verified coverage.
   * - ``--output-dir``
     - Parent for the new run directory. Defaults to ``outputs``.
   * - ``--seed``
     - Base seed, an unsigned 32-bit integer. Defaults to 42.
   * - ``--threads``
     - CPU threads, a positive integer. Defaults to four.

Use ``uv run --locked ilotto backtest --help`` or
``uv run --locked ilotto report-data --help`` to check command syntax.

.. _export-dispersion-workbook:

Export and verify the workbook
------------------------------

Pass the saved run directory to the required ``--run`` option. This command
checks the run and builds ``report.json`` from the saved forecasts.

.. literalinclude:: ../dispersion-excel.md
   :language: powershell
   :start-at: uv run --locked ilotto report-data --run $ilottoRun
   :end-before: ```

Use the bundled spreadsheet runtime to export Excel. Set
``$ilottoRuntime`` to your installed Codex workspace dependencies and
``$ilottoStyleTools`` to the installed Spreadsheets skill's
``container_tools`` directory. The example paths identify the runtime used
for the recorded replay.

.. literalinclude:: ../dispersion-excel.md
   :language: powershell
   :start-at: $ilottoRuntime = Join-Path
   :end-before: ```

The exporter renders worksheet previews and writes a draft. The finalizer
publishes ``dispersion_backtest.xlsx`` inside ``$ilottoRun`` after checking
the saved values, formulas, chart, and links. The
:download:`workbook creation guide <../dispersion-excel.md>` lists all 22
worksheets and their contents.

Read the workbook
-----------------

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Worksheet
     - What to look for
   * - Summary
     - Development and holdout Brier scores, log loss, mean ticket hits,
       and the holdout hit distribution.
   * - Draw History
     - One row per draw with its original and official keys, cutoff,
       training count, prediction status, tickets, and scores.
   * - Forecasts
     - One row per scored draw and model. ``P01`` through ``P49`` are
       estimated inclusion probabilities for the individual numbers.
   * - Feature History and Model Inputs
     - Raw draw geometry and the ordered, scaled feature values.
   * - Reconciliation and Run Info
     - Archive corrections, source fingerprints, cutoffs, settings, and
       seeds.

**Feature warm-up** means the date has fewer than 20 earlier draws.
**Training warm-up** means a complete input window is available and the
training prefix has fewer than 64 eligible targets. **Scored** means both
models made predictions. A blank ticket or score marks warm-up. A numeric
zero in a hit column means the ticket matched zero numbers.

.. _rebuild-dispersion-workbook:

Rebuild a saved workbook
------------------------

Set ``$ilottoRun`` to the original run directory, then copy its saved inputs
into a new directory.

.. literalinclude:: ../dispersion-excel.md
   :language: powershell
   :start-at: $ilottoCopy =
   :end-before: ```

Repeat :ref:`export-dispersion-workbook` with the copied run. The report
uses the saved forecasts and the manifest retains the original replay
identity.

Resolve common failures
-----------------------

- For missing evidence or a fingerprint mismatch, use the matching
  supplied YAML, verified snapshot, and reconciliation sidecar.
- If the date range falls outside the archive, choose a covered end date.
  If the replay has insufficient history, use a verified range that
  includes enough draws for both warm-up stages and eligible dates in
  development and holdout.
- If report generation rejects a saved fingerprint, restore the matching
  files from that run or create a fresh replay.
- If workbook export cannot find its library or formatting tools, check
  the bundled runtime paths and the ``node_modules`` junction in the build
  directory. For an existing destination workbook, use
  :ref:`the copy-and-rebuild workflow <rebuild-dispersion-workbook>`.

.. _synthetic-model-example:

Run the model
-------------

Open Python with ``uv run --locked python`` from the repository root. The
example creates two synthetic sequences, each with four time steps and three
features.

.. code-block:: python

   import torch

   from ilotto.models import LottoLSTM

   model = LottoLSTM(input_size=3).eval()
   inputs = torch.zeros(2, 4, 3)

   with torch.inference_mode():
       logits = model(inputs)

   print(logits.shape)

Each row contains one raw logit for each Lotto number, in order from 1 through
49. The model starts with PyTorch-initialized weights, so this example
demonstrates the tensor interface.

.. code-block:: text

   torch.Size([2, 49])

See the :doc:`model-api` for configuration and shape validation.

Run the tests
-------------

The CPU tests use synthetic tensors and small, labeled draw histories.

.. code-block:: console

   uv run --locked pytest

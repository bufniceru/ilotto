Getting started
===============

Use iLotto to reconcile a historical archive, run a walk-forward replay, and
review the forecasts in Excel. The examples below use the historical snapshot
through December 3, 2026 from the :doc:`Step 2 implementation <step-2-freshness-replay>`.
Run the commands from the repository root in the same PowerShell session.

Install iLotto
--------------

Use Python 3.12 and ``uv``. From the repository root, sync the locked
environment.

.. code-block:: console

   uv sync --locked

Reconcile draw history
----------------------

Compare the supplied history with the Romanian Lottery's published monthly
results through the requested date.

.. code-block:: powershell

   $ilottoSnapshot = uv run --locked ilotto history reconcile --history data/history.yaml --through 2026-12-03
   if ($LASTEXITCODE -ne 0) { throw "History reconciliation failed." }
   $ilottoSnapshot

The command prints the path to ``verified_history.yaml`` in a new
``history-...`` directory. Keep ``reconciliation.json`` beside the snapshot. It
binds the snapshot to its source and records the monthly coverage, added draws,
and corrected dates or draw IDs.

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Option
     - What it controls
   * - ``--through``
     - Required inclusive end date in ``YYYY-MM-DD`` format.
   * - ``--from``
     - Inclusive start date. Defaults to the earliest draw in the source YAML.
   * - ``--history``
     - Raw input file. Defaults to ``data/history.yaml``.
   * - ``--output-dir``
     - Parent directory for the new snapshot. Defaults to ``outputs``.

Bundle verified history as JSON
-------------------------------

Put the verified draws and the reconciliation record into one file for use
in the GUI or CLI. The command prints the path to the standalone JSON bundle.

.. code-block:: powershell

   $ilottoSnapshot = uv run --locked ilotto history bundle --history $ilottoSnapshot
   if ($LASTEXITCODE -ne 0) { throw "History bundling failed." }
   $ilottoSnapshot

Run the walk-forward backtest
-----------------------------

Use the verified snapshot from reconciliation. The replay refits one LSTM
with all freshness inputs on each eligible draw date using earlier dates.
The final stdout line is the saved run directory.

.. code-block:: powershell

   uv run --locked ilotto backtest --history $ilottoSnapshot |
       Tee-Object -Variable ilottoReplayOutput
   if ($LASTEXITCODE -ne 0) { throw "Backtest failed." }
   $ilottoRun = $ilottoReplayOutput | Select-Object -Last 1

Use ``--seed`` to change the random seed from its default of 42 and
``--threads`` to change the CPU thread count from its default of four.
``--output-dir`` selects the parent of the new ``freshness-...`` directory.
The run directory holds ``manifest.json``, ``forecasts.json``, and a copy of the
verified history and its reconciliation evidence. See :doc:`freshness` for the
input blocks and :doc:`implementation-design` for the evaluation rules.

.. _export-excel:

Build the Excel report
----------------------

Prepare tables from the saved replay. Assign its directory to ``$ilottoRun``
if you are resuming in a new terminal.

.. code-block:: powershell

   uv run --locked ilotto report-data --run $ilottoRun
   if ($LASTEXITCODE -ne 0) { throw "Report data generation failed." }

This writes ``report.json``, reusing the saved forecasts and computing the
occurrence diagnostics and 2,000 fair-history simulations.

On Windows, use the Codex bundled spreadsheet runtime to author the workbook.
Set ``$ilottoRuntime`` to the bundled dependencies directory for your
installation. The example uses its default location under your user profile.

.. code-block:: powershell

   $ilottoRuntime = Join-Path $env:USERPROFILE ".cache\codex-runtimes\codex-primary-runtime\dependencies"
   $ilottoNode = Join-Path $ilottoRuntime "node\bin\node.exe"
   $ilottoPython = Join-Path $ilottoRuntime "python\python.exe"
   $ilottoPackages = Join-Path $ilottoRuntime "node\node_modules"
   $ilottoBuildName = "workbook-" + [guid]::NewGuid().ToString("N")
   $ilottoBuild = Join-Path (Split-Path -Parent $ilottoRun) $ilottoBuildName
   $ilottoDraftDir = Join-Path $ilottoBuild "draft"

   New-Item -ItemType Directory -Path $ilottoBuild | Out-Null
   New-Item -ItemType Junction -Path (Join-Path $ilottoBuild "node_modules") -Target $ilottoPackages | Out-Null
   Copy-Item -LiteralPath "scripts/export_workbook.mjs" -Destination $ilottoBuild

   & $ilottoNode --max-old-space-size=6144 (Join-Path $ilottoBuild "export_workbook.mjs") $ilottoRun $ilottoDraftDir
   if ($LASTEXITCODE -ne 0) { throw "Workbook export failed." }

   $ilottoDraft = Join-Path $ilottoDraftDir "freshness_backtest.xlsx"
   & $ilottoPython "scripts/finalize_workbook.py" $ilottoRun $ilottoDraft
   if ($LASTEXITCODE -ne 0) { throw "Workbook verification failed." }

The finalizer attaches official source links, reopens and checks the workbook,
and prints the path to ``freshness_backtest.xlsx`` in the run directory.

Regenerate a report from a saved run
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To keep an existing workbook while generating another copy, use a fresh
directory for the report. Copy the saved inputs and reuse
:ref:`export-excel` with that directory. The copied manifest identifies the
original replay.

.. code-block:: powershell

   $ilottoReportName = "report-copy-" + [guid]::NewGuid().ToString("N")
   $ilottoReportCopy = Join-Path (Split-Path -Parent $ilottoRun) $ilottoReportName
   New-Item -ItemType Directory -Path $ilottoReportCopy | Out-Null
   $ilottoFiles = @("manifest.json", "forecasts.json")
   if (Test-Path -LiteralPath (Join-Path $ilottoRun "verified_history.json")) {
       $ilottoFiles += "verified_history.json"
   } else {
       $ilottoFiles += "verified_history.yaml", "reconciliation.json"
   }
   foreach ($ilottoFile in $ilottoFiles) {
       Copy-Item -LiteralPath (Join-Path $ilottoRun $ilottoFile) -Destination $ilottoReportCopy
   }
   $ilottoRun = $ilottoReportCopy

Read the workbook
-----------------

Start with **Summary** for the development and holdout scores and fair-draw
comparisons. To inspect one draw, filter **Draw History** by **Draw key**,
which joins the date and draw ID as ``YYYY-MM-DD:id``.

- **Prediction status** identifies draws used for feature warm-up or training
  warm-up and draws that were scored. A scored row shows the ticket, matches,
  and hit count.
- Find the same key in **Forecasts** to see the ticket, its cutoff, and the 49
  estimates in **P01** through **P49**. Current replays have one forecast row
  per scored draw. The original feature-set comparison has a row for each
  model evaluated on a development draw.
- Find **Last input draw** from **Draw History** in the **After draw** column
  of **Feature History**. This gives the model's most recent feature row before
  the target date. **Full-history frequency** gives each number's hit rate
  across all completed draws through that row in current runs.
- Use **Reconciliation** and **Archive Months** to trace the original and
  official draw keys, source links, and documented months without draws.

Common recovery steps
---------------------

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - If you see
     - What to check
   * - A missing reconciliation file or snapshot fingerprint error
     - Use a verified JSON bundle or the reconciled YAML with its matching
       ``reconciliation.json``. Run reconciliation again to verify updated history.
   * - An unmatched local row or ambiguous official draw order
     - Check the draw against the monthly result and the Lottery bulletin for
       that date. Resolve the discrepancy with official evidence before replay.
   * - A history too short for eligible development and holdout dates
     - Reconcile a longer range of verified history. The sequence warm-up and
       the minimum training prefix both precede the first score.
   * - An existing destination workbook
     - Generate a report in a new copy of the run directory.

Try the standalone model
------------------------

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

The tests generate synthetic tensors in memory and run on CPU.

.. code-block:: console

   uv run --locked pytest

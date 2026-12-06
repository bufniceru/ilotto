Compare LSTM inputs on Windows
==============================

Setup
-----

Use Python 3.12, uv, Bun 1.4.4, and Microsoft Edge WebView2 on Windows.
Run these commands from the iLotto checkout in PowerShell.

.. code-block:: powershell

   uv sync --locked --extra gui
   bun install --cwd frontend --frozen-lockfile --ignore-scripts
   bun run --cwd frontend build
   uv run --locked --extra gui ilotto gui

The optional ``gui`` extra adds the pywebview Windows host. Bun builds the local
React and TypeScript interface with esbuild, Tailwind, and adapted shadcn/ui
components. The desktop window loads those local assets through its Python
bridge. See ``frontend/SHADCN-LICENSE.txt`` for the component license.

Build a portable executable
---------------------------

Build the frontend as above on Windows x64 with Python 3.12, then run the
packaging command.

.. code-block:: powershell

   uv run --locked --extra gui --group packaging pyinstaller --noconfirm ilotto_gui.spec

Double-click ``dist/iLotto.exe`` to open the GUI. The single file bundles
Python, CPU PyTorch, the pywebview host, and the compiled frontend. It uses
the installed Microsoft Edge WebView2 Runtime. At launch, PyInstaller
extracts the bundled files into a temporary folder before opening the window.

The portable app saves comparisons in an ``outputs`` folder beside the
executable. Use ``iLotto.exe --output-dir PATH`` to choose another folder or
reopen comparisons from the source checkout. Choose the verified history JSON
in the window. It contains the draws and their reconciliation evidence.

Run a comparison
----------------

1. Reconcile history using :doc:`getting-started` and bundle it as one JSON
   file. Choose that JSON in the GUI. A verified YAML snapshot also works
   with its matching ``reconciliation.json`` beside it.
2. Name the first group and check the inputs that will train its LSTM together.
   Use **Add group** to compare more selections. Each input can belong to one
   group. To move it, clear its checkbox in the group shown next to the input,
   then check it in the new group. Last-hit age includes the scaled age and unseen
   flag.
3. Choose **Probability accuracy** to rank development results by lower mean
   Brier score or **Ticket hits** to rank by higher mean six-number matches.
4. Run the comparison. All groups replay on the same development dates and
   the same holdout dates. The holdout is the final 20% of unique draw dates,
   rounded up. The Cancel button stops after the current date fit.

Every fit shares the existing replay's warm-up, sequence length, seed, and
cutoff rules. All outcomes from the same date use one pre-date forecast per
group. Earlier holdout outcomes become available to subsequent fits.
Ties in development rank favor fewer inputs, then the feature ID tuple in
catalog order. See :doc:`freshness` for the formulas.

Read and reuse results
----------------------

Results show dates, draw counts, and both metrics. For probability estimates
the fair reference is ``6/49`` per number. A six-number ticket has a fair
expectation of ``36/49`` matches per draw. The same seeded uniform ticket is
used for every group on a given date. The holdout view shows paired 95%
intervals against the fair references using contiguous blocks of whole
dates. Small holdouts use shorter blocks. Results are historical replay
estimates, and rerunning on the same history reuses its holdout dates.

Open **Saved comparisons** to inspect a completed run or use **Reuse groups**
to start another comparison with its saved history, groups, and ranking metric.
Earlier runs show the holdout scores recorded at the time. When reusing groups
from an earlier run, resolve any shared inputs before starting the new comparison.
``ilotto gui --output-dir PATH`` sets the folder for saving and
opening comparisons. Under the default ``outputs/``, each ``comparison-…``
directory contains a copy of the input history and its evidence, a versioned
``manifest.json`` with configuration, rankings, and provenance, and a
``forecasts.json`` with each model forecast and draw score. Cancelled or
failed jobs leave the previous completed comparisons available.

The command-line workflow in :doc:`getting-started` continues to use
``freshness-…`` runs for Excel export.

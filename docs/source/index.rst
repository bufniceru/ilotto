iLotto
======

iLotto is a Python project for research on Romanian Lotto 6/49. Use the command
line to verify draw history, compare Freshness inputs for
:py:class:`~ilotto.models.LottoLSTM`, and export a chronological backtest to
Excel. Start with :doc:`getting-started` to run the workflow, use :doc:`desktop`
to compare named variants on Windows, or read :doc:`freshness` to learn what
the model sees at each cutoff.

.. toctree::
   :caption: Using iLotto
   :maxdepth: 2

   getting-started
   desktop
   freshness

.. toctree::
   :caption: Implementation
   :maxdepth: 2

   implementation-design
   model-api

.. toctree::
   :caption: First Steps
   :maxdepth: 2

   Step 1. Port the standalone Lotto LSTM <standalone-lstm-port>
   Step 2. Reconcile, backtest, and export Excel <step-2-freshness-replay>

Getting started
===============

Install iLotto
--------------

Use Python 3.12 and ``uv``. From the repository root, sync the locked
environment.

.. code-block:: console

   uv sync --locked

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

The tests generate synthetic tensors in memory and run on CPU.

.. code-block:: console

   uv run --locked pytest

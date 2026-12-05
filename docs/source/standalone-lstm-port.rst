Port the standalone Lotto LSTM into iLotto
==========================================

Plan
----

The first implementation milestone was to bring the standalone LSTM into
iLotto. Revision ``af6d444`` of ``lotto_ltsm`` provided the recurrent core and
the 49-output head. The planned interface let Python callers supply their own
sequence tensors while preserving the original model defaults and behavior.
The port also called for keeping the upstream MIT notice and using a locked
CPU-first PyTorch environment.

Implementation
--------------

- Ported the model to ``src/ilotto/models/lstm.py`` and exposed
  :py:class:`~ilotto.models.LottoLSTM` through ``ilotto.models``. The module
  defines its own 49-number output size and carries the upstream MIT notice.
- Kept the batch-first recurrent layers, final-step dropout, and linear output
  head. The model validates the input shape and starts fresh recurrent state
  on each call.
- Added ``uv`` packaging and synthetic tensor tests. PyTorch is the package's
  runtime dependency. The lockfile uses CPU wheels on Windows and Linux.

Verification
------------

- Six CPU tests passed. They exercised finite logits and gradients, shape
  validation, independence between calls, and trainable parameter counts.
  PyTorch reported a warning about optional NumPy support.
- With the same weights and input tensor, the port produced exactly the same
  outputs as the upstream model for both one- and two-layer configurations.
- The package wheel built successfully and included the model and its license
  notice.

Try the model in :doc:`getting-started` and see :doc:`model-api` for its public
interface.

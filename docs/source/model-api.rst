Python API
==========

.. py:currentmodule:: ilotto.models

Import the model with ``from ilotto.models import LottoLSTM``. It processes
caller-supplied sequences with a batch-first PyTorch LSTM, then applies dropout
and a linear layer to the final time step.

Use the :ref:`synthetic example <synthetic-model-example>` to check the
tensor interface. The :doc:`implementation-design` explains how the replay
prepares its two input widths and scores the resulting forecasts.

.. py:class:: LottoLSTM(input_size, hidden_size=16, num_layers=1, dropout=0.1)
   :canonical: ilotto.models.lstm.LottoLSTM

   :param int input_size: Number of features at each time step.
   :param int hidden_size: Size of each recurrent layer's hidden state.
   :param int num_layers: Number of stacked recurrent layers.
   :param float dropout: Dropout probability for the final hidden state during
      training. With multiple recurrent layers, it also applies between layers.

   .. py:method:: forward(inputs)

      Usually called as ``model(inputs)``. Each call starts with fresh recurrent
      state.

      :param inputs: A PyTorch tensor shaped ``(batch, sequence_length,
         input_size)``. Its dtype and device must match the model.
      :returns: A tensor shaped ``(batch, 49)``. Column indices 0 through 48
         correspond to Lotto numbers 1 through 49.
      :raises ValueError: The tensor has the wrong rank or feature width, or
         the sequence length is zero.

   .. py:property:: parameter_count
      :type: int

      Number of trainable parameters. For ``LottoLSTM(input_size=3)`` with the
      other constructor arguments at their defaults, this is 2,177.

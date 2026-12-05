# Adapted from lotto_ltsm at revision af6d444.
#
# MIT License
#
# Copyright (c) 2026 lotto_ltsm contributors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Compact recurrent model for 49 binary marginal outcomes."""

from typing import cast

from torch import Tensor, nn

_NUMBER_POOL = 49


class LottoLSTM(nn.Module):
    """Every forward call starts independent recurrent sequences."""

    def __init__(
        self, input_size: int, hidden_size: int = 16, num_layers: int = 1, dropout: float = 0.1
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.lstm = nn.LSTM(
            input_size,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_size, _NUMBER_POOL)

    def forward(self, inputs: Tensor) -> Tensor:
        """Map batch-first sequences to 49 logits in ascending number order."""
        if inputs.ndim != 3 or inputs.shape[1] == 0 or inputs.shape[2] != self.input_size:
            raise ValueError(f"Expected shape (batch, nonempty sequence, {self.input_size})")
        sequence, _ = self.lstm(inputs)
        return cast(Tensor, self.output(self.dropout(sequence[:, -1, :])))

    @property
    def parameter_count(self) -> int:
        """Return the number of trainable parameters."""
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)

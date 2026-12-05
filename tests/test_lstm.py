import pytest
import torch

from ilotto.models import LottoLSTM


def test_forward_produces_finite_logits_and_gradients() -> None:
    model = LottoLSTM(input_size=3)
    inputs = torch.randn(2, 4, 3, generator=torch.Generator().manual_seed(42))

    logits = model(inputs)

    assert logits.shape == (2, 49)
    assert torch.isfinite(logits).all()
    logits.square().mean().backward()
    for parameter in model.parameters():
        gradient = parameter.grad
        assert gradient is not None
        assert torch.isfinite(gradient).all()


@pytest.mark.parametrize("shape", [(2, 3), (2, 0, 3), (2, 4, 4)])
def test_forward_rejects_invalid_shapes(shape: tuple[int, ...]) -> None:
    model = LottoLSTM(input_size=3)

    with pytest.raises(ValueError, match=r"Expected shape \(batch, nonempty sequence, 3\)"):
        model(torch.zeros(shape))


def test_forward_calls_start_with_fresh_recurrent_state() -> None:
    model = LottoLSTM(input_size=3, num_layers=2).eval()
    inputs = torch.randn(2, 4, 3, generator=torch.Generator().manual_seed(42))

    with torch.inference_mode():
        expected = model(inputs)
        model(torch.ones_like(inputs))
        torch.testing.assert_close(model(inputs), expected, rtol=0, atol=0)


def test_parameter_count_tracks_trainable_weights() -> None:
    model = LottoLSTM(input_size=3)

    assert model.parameter_count == 2_177
    model.output.requires_grad_(False)
    assert model.parameter_count == 1_344

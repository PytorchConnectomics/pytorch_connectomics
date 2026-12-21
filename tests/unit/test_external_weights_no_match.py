"""``load_external_weights`` must not return an untouched model."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from connectomics.training.model_weights import load_external_weights


def _cfg(path, prefix, strict=True):
    return SimpleNamespace(
        model=SimpleNamespace(
            external_weights_path=str(path),
            external_weights_key_prefix=prefix,
            external_weights_strict=strict,
        )
    )


def _save(tmp_path, prefix):
    source = nn.Linear(2, 2)
    path = tmp_path / "weights.ckpt"
    torch.save({"state_dict": {prefix + k: v for k, v in source.state_dict().items()}}, path)
    return path, source


@pytest.mark.parametrize("strict", [True, False])
def test_wrong_prefix_raises_instead_of_keeping_random_weights(tmp_path, strict):
    path, _ = _save(tmp_path, "model.model.")
    with pytest.raises(ValueError, match="nothing would be loaded"):
        load_external_weights(nn.Linear(2, 2), _cfg(path, "model.", strict))


def test_matching_prefix_loads(tmp_path):
    path, source = _save(tmp_path, "model.model.")
    model = load_external_weights(nn.Linear(2, 2), _cfg(path, "model.model."))
    assert torch.equal(model.weight, source.weight)


def _save_edited(tmp_path, edit):
    """Checkpoint of a Linear+BatchNorm net, with ``edit`` applied to its state dict."""
    source = nn.Sequential(nn.Linear(2, 2), nn.BatchNorm1d(2))
    state = dict(source.state_dict())
    edit(state)
    path = tmp_path / "weights.ckpt"
    torch.save({"state_dict": {"model." + k: v for k, v in state.items()}}, path)
    return path, source


def _net():
    return nn.Sequential(nn.Linear(2, 2), nn.BatchNorm1d(2))


def test_complete_checkpoint_loads_under_strict(tmp_path):
    path, source = _save_edited(tmp_path, lambda state: None)
    model = load_external_weights(_net(), _cfg(path, "model."))
    assert torch.equal(model[0].weight, source[0].weight)


def test_strict_raises_when_only_a_buffer_matches(tmp_path):
    """One matching buffer must not pass for a loaded network."""

    def keep_one_buffer(state):
        for key in list(state):
            if key != "1.num_batches_tracked":
                del state[key]

    path, _ = _save_edited(tmp_path, keep_one_buffer)
    with pytest.raises(ValueError, match=r"6 missing.*0\.weight.*external_weights_strict"):
        load_external_weights(_net(), _cfg(path, "model."))


def test_strict_raises_on_unexpected_key(tmp_path):
    path, _ = _save_edited(tmp_path, lambda state: state.update(extra_head=torch.zeros(1)))
    with pytest.raises(ValueError, match=r"1 unexpected.*extra_head.*external_weights_strict"):
        load_external_weights(_net(), _cfg(path, "model."))


def test_non_strict_loads_partial_checkpoint_and_warns(tmp_path, caplog):
    def edit(state):
        del state["0.bias"]
        state["extra_head"] = torch.zeros(1)

    path, source = _save_edited(tmp_path, edit)
    with caplog.at_level("WARNING", logger="connectomics.training.model_weights"):
        model = load_external_weights(_net(), _cfg(path, "model.", strict=False))
    assert torch.equal(model[0].weight, source[0].weight)
    assert "1 missing keys" in caplog.text
    assert "1 unexpected keys" in caplog.text


def test_strict_ignores_lightning_keys_outside_the_prefix(tmp_path):
    source = nn.Linear(2, 2)
    state = {"model." + k: v for k, v in source.state_dict().items()}
    state["loss_functions.0.pos_weight"] = torch.ones(1)
    path = tmp_path / "weights.ckpt"
    torch.save({"state_dict": state}, path)
    model = load_external_weights(nn.Linear(2, 2), _cfg(path, "model."))
    assert torch.equal(model.weight, source.weight)

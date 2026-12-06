"""Exercise the public inference wrapper without downloading model weights."""

import argparse
import json

import pandas as pd
import torch

from clipzyme import CLIPZyme
from clipzyme.lightning.clipzyme import CLIPZymeOutput
from clipzyme.utils.screening import collect_screening_results


def make_model(monkeypatch, tmp_path, *, save=False, device=None):
    """Use a tiny neural module while keeping the real wrapper and file methods."""
    checkpoint = tmp_path / "model.ckpt"
    checkpoint.touch()

    def load_model(self, path, screen_args):
        self.use_as_protein_encoder = False
        self.use_as_reaction_encoder = False
        return torch.nn.Linear(2, 2)

    monkeypatch.setattr(CLIPZyme, "load_model", load_model)
    args = argparse.Namespace(
        checkpoint_path=str(checkpoint),
        dataset_file_path="data.csv",
        inference_dir=str(tmp_path),
        save_hiddens=save,
        save_predictions=save,
        use_as_protein_encoder=False,
        use_as_reaction_encoder=False,
    )
    return CLIPZyme(args=args, device=device), args


def test_explicit_cpu_device_is_supported(monkeypatch, tmp_path):
    model, _ = make_model(monkeypatch, tmp_path, device="cpu")
    assert model.device.type == "cpu"
    assert next(model.model.parameters()).device.type == "cpu"


def test_prediction_and_embedding_ids_round_trip(monkeypatch, tmp_path):
    model, args = make_model(monkeypatch, tmp_path, save=True)
    ids = ["enzyme_B.2", "enzyme_A_1"]
    features = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    model.save_outputs(
        CLIPZymeOutput(torch.tensor([0.25, 0.75]), features, features, ids)
    )
    model.clean_up()
    predictions = pd.read_csv(model.predictions_path)
    assert set(predictions.sample_id) == set(ids)
    assert dict(zip(predictions.sample_id, predictions.score)) == {
        "enzyme_B.2": 0.25,
        "enzyme_A_1": 0.75,
    }
    config = tmp_path / "resolved.json"
    config.write_text(json.dumps(vars(args)))
    result = collect_screening_results(str(config))
    assert result.protein_ids == result.reaction_ids == sorted(ids)
    assert torch.equal(result.protein_hiddens, features.flip(0))
    assert torch.equal(result.reaction_hiddens, features.flip(0))

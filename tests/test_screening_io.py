"""CPU regressions for screening I/O; no model weights or network are needed."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest
import torch
from torch_geometric.data import Data

from clipzyme.datasets import reaction as dataset_module
from clipzyme.datasets.reaction import ReactionDataset
from clipzyme.utils.screening import collect_screening_results, process_mapped_reaction


REACTION = "[CH3:1][OH:2]>>[CH2:1]=[O:2]"


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    """Replace only model loading and protein graph construction."""
    esm = tmp_path / "esm2_t33_650M_UR50D.pt"
    esm.write_bytes(b"model fixture")
    cif = tmp_path / "structure.cif"
    cif.write_text("structure fixture")
    loader = Mock(
        return_value=(object(), SimpleNamespace(get_batch_converter=lambda: None))
    )
    monkeypatch.setattr(dataset_module.pretrained, "load_model_and_alphabet", loader)
    graph = Mock(return_value=Data(x=torch.ones(2, 3)))
    monkeypatch.setattr(ReactionDataset, "create_protein_graph", graph)

    def build(rows=None, **kwargs):
        if rows is None:
            rows = [[REACTION, "AC", "P_1.2", str(cif)]]
        csv = tmp_path / "input.csv"
        pd.DataFrame(
            rows, columns=["reaction", "sequence", "protein_id", "cif"]
        ).to_csv(csv, index=False)
        return ReactionDataset(
            dataset_file_path=str(csv), esm_dir=str(tmp_path), **kwargs
        )

    return SimpleNamespace(build=build, loader=loader, graph=graph, cif=cif, esm=esm)


def test_protein_only_allows_blank_reaction(inputs, monkeypatch):
    parser = Mock(side_effect=AssertionError("reaction processing must not run"))
    monkeypatch.setattr(dataset_module, "process_mapped_reaction", parser)
    monkeypatch.setattr(dataset_module, "get_bond_changes", parser)
    dataset = inputs.build(
        [["", "AC", "P_1.2", str(inputs.cif)]], use_as_protein_encoder=True
    )
    item = dataset[0]
    assert item["sample_id"] == "P_1.2"
    assert "graph" in item and "reactants" not in item
    inputs.loader.assert_called_once()
    parser.assert_not_called()


def test_reaction_only_needs_no_esm_or_protein(inputs):
    dataset = inputs.build([[REACTION, "", "", ""]], use_as_reaction_encoder=True)
    item = dataset[0]
    assert item["sample_id"] == "reaction__row_1"
    assert "reactants" in item and "products" in item and "graph" not in item
    inputs.loader.assert_not_called()
    inputs.graph.assert_not_called()


def test_paired_features_remain_equal_to_direct_processing(inputs):
    dataset = inputs.build()
    item = dataset[0]
    reactants, products = process_mapped_reaction(REACTION)
    assert item["sample_id"] == "P_1.2"
    assert torch.equal(item["reactants"].x, reactants.x)
    assert torch.equal(item["products"].x, products.x)
    assert item["reactants"].bond_changes == reactants.bond_changes
    inputs.graph.assert_called_once()


@pytest.mark.parametrize(
    "reaction", ["", "broken", ">>x", "x>>", "x>>y>>z", "not_smiles>>also_bad"]
)
def test_malformed_reaction_fails_before_loading_weights(inputs, reaction):
    with pytest.raises(ValueError, match="CSV row 2"):
        inputs.build([[reaction, "", "", ""]], use_as_reaction_encoder=True)
    inputs.loader.assert_not_called()


@pytest.mark.parametrize(
    "column,value",
    [(1, ""), (1, "A" * 651), (2, ""), (2, "../unsafe"), (3, "missing.cif")],
)
def test_invalid_protein_fails_before_loading_weights(inputs, column, value):
    row = [REACTION, "AC", "P1", str(inputs.cif)]
    row[column] = value
    with pytest.raises(ValueError, match="CSV row 2"):
        inputs.build([row])
    inputs.loader.assert_not_called()


def test_contradictory_modes_and_no_bond_changes_fail(inputs):
    with pytest.raises(ValueError, match="at most one"):
        inputs.build(use_as_protein_encoder=True, use_as_reaction_encoder=True)
    with pytest.raises(ValueError, match="CSV row 2"):
        inputs.build([["[CH4:1]>>[CH4:1]", "", "", ""]], use_as_reaction_encoder=True)
    inputs.loader.assert_not_called()


def test_empty_dataset_does_not_load_weights(inputs):
    assert len(inputs.build([])) == 0
    inputs.loader.assert_not_called()


def test_duplicate_ids_are_unique_and_preserve_reserved_legacy_ids(inputs):
    rows = [
        [REACTION, "AC", key, str(inputs.cif)]
        for key in ["P1", "P1", "P1__row_1", "P_1.2"]
    ]
    ids = [row["sample_id"] for row in inputs.build(rows).dataset]
    assert len(set(ids)) == 4
    assert ids[2:] == ["P1__row_1", "P_1.2"]
    assert ids == [row["sample_id"] for row in inputs.build(rows).dataset]


def test_conflicting_protein_identity_is_rejected(inputs):
    with pytest.raises(ValueError, match="conflicting protein inputs"):
        inputs.build(
            [[REACTION, sequence, "P1", str(inputs.cif)] for sequence in ["AC", "AD"]]
        )


def test_cache_changes_when_structure_sequence_or_esm_changes(inputs, tmp_path):
    cache = tmp_path / "cache"
    for change in (None, "structure", "sequence", "esm"):
        if change == "structure":
            inputs.cif.write_text("changed structure")
        if change == "esm":
            inputs.esm.write_bytes(b"changed model fixture")
        sequence = "AD" if change in ("sequence", "esm") else "AC"
        dataset = inputs.build(
            [[REACTION, sequence, "P1", str(inputs.cif)]], protein_cache_dir=str(cache)
        )
        dataset[0]
        dataset[0]
    assert inputs.graph.call_count == 4
    assert len(list(cache.glob("protein_*.pt"))) == 4


@pytest.fixture
def results(tmp_path):
    output = tmp_path / "model" / "input"
    output.mkdir(parents=True)
    config = dict(
        inference_dir=str(tmp_path),
        checkpoint_path="model.ckpt",
        dataset_file_path="input.csv",
        save_hiddens=True,
        save_predictions=False,
    )

    def collect(nested=False, **updates):
        config.update(updates)
        content = (
            {"cartesian_hyperparams": {key: [value] for key, value in config.items()}}
            if nested
            else config
        )
        path = tmp_path / "config.json"
        path.write_text(json.dumps(content))
        return collect_screening_results(str(path))

    def save(sample_id, value, modality=None):
        for kind in [modality] if modality else ["protein", "reaction"]:
            torch.save(
                torch.tensor(value, dtype=torch.float32),
                output / f"sample_{sample_id}.{kind}.pt",
            )

    return SimpleNamespace(output=output, collect=collect, save=save)


@pytest.mark.parametrize("nested", [False, True])
def test_collect_sorts_and_preserves_full_ids_and_embedding_alignment(results, nested):
    results.save("z.with_dots", [3, 4])
    results.save("a_b.1", [1, 2])
    pd.DataFrame({"sample_id": ["z.with_dots", "a_b.1"], "score": [0.3, 0.1]}).to_csv(
        results.output / "predictions.csv", index=False
    )
    collected = results.collect(nested=nested, save_predictions=True)
    assert collected.protein_ids == collected.reaction_ids == ["a_b.1", "z.with_dots"]
    assert torch.equal(
        collected.protein_hiddens, torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    )
    assert collected.predictions.sample_id.tolist() == collected.protein_ids
    assert collected.predictions.score.tolist() == [0.1, 0.3]


def test_collect_empty_and_encoder_only_results(results):
    empty = results.collect()
    assert empty.protein_hiddens is empty.reaction_hiddens is None
    assert empty.protein_ids == empty.reaction_ids == []
    results.save("P_1.2", [1, 2], "protein")
    single = results.collect(use_as_protein_encoder=True)
    assert single.protein_ids == ["P_1.2"]
    assert single.reaction_hiddens is None and single.reaction_ids == []


@pytest.mark.parametrize("suffix", ["p", "q", "s"])
def test_collect_orders_prefix_ids_by_id_not_modality_filename(results, suffix):
    ids = ["enzyme", f"enzyme.{suffix}"]
    for index, sample_id in enumerate(ids):
        results.save(sample_id, [index, index + 1])
    pd.DataFrame({"sample_id": ids, "score": [0.1, 0.2]}).to_csv(
        results.output / "predictions.csv", index=False
    )
    collected = results.collect(save_predictions=True)
    assert collected.protein_ids == collected.reaction_ids == ids
    assert collected.predictions.sample_id.tolist() == ids
    expected = torch.tensor([[0.0, 1.0], [1.0, 2.0]])
    assert torch.equal(collected.protein_hiddens, expected)
    assert torch.equal(collected.reaction_hiddens, expected)


def test_collect_rejects_multiple_runs(results, tmp_path):
    path = tmp_path / "multirun.json"
    path.write_text(json.dumps({"cartesian_hyperparams": {"batch_size": [1, 2]}}))
    with pytest.raises(ValueError, match="one run at a time"):
        collect_screening_results(str(path))


def test_collect_rejects_missing_and_corrupt_artifacts(results):
    results.save("P1", [1, 2], "protein")
    with pytest.raises(ValueError, match="IDs do not match"):
        results.collect()
    (results.output / "sample_P1.reaction.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Invalid screening embedding"):
        results.collect()


@pytest.mark.parametrize("value", [None, [[1, 2]], [], [float("nan"), 1], [1, 2, 3]])
def test_collect_rejects_invalid_or_mismatched_embeddings(results, value):
    results.save("P1", [1, 2])
    torch.save(
        None if value is None else torch.tensor(value),
        results.output / "sample_P1.reaction.pt",
    )
    with pytest.raises(ValueError, match="embedding"):
        results.collect()


def test_collect_rejects_prediction_id_mismatch(results):
    results.save("P1", [1, 2])
    (results.output / "predictions.csv").write_text("sample_id,score\nother,1\n")
    with pytest.raises(ValueError, match="Prediction and embedding"):
        results.collect(save_predictions=True)


def test_collect_disabled_outputs_need_no_directory(results):
    result = results.collect(inference_dir="absent", save_hiddens=False)
    assert result == (None, None, None, None, None)


@pytest.mark.parametrize(
    "contents",
    [
        "sample_id,score\nP1,nan\n",
        "sample_id,score\nP1,inf\n",
        "sample_id,score\nP1,1\nP1,2\n",
        "wrong,score\nP1,1\n",
    ],
)
def test_collect_rejects_invalid_predictions(results, contents):
    (results.output / "predictions.csv").write_text(contents)
    with pytest.raises(ValueError):
        results.collect(save_predictions=True)


def test_dataset_failure_is_not_silently_dropped(inputs):
    inputs.graph.return_value = None
    with pytest.raises(RuntimeError, match="Could not load sample P_1.2"):
        inputs.build()[0]


def test_missing_headers_fail_before_weights(inputs, tmp_path):
    csv = tmp_path / "missing.csv"
    csv.write_text("reaction\n")
    with pytest.raises(ValueError, match="CSV file must have headers"):
        ReactionDataset(dataset_file_path=str(csv), use_as_reaction_encoder=True)
    inputs.loader.assert_not_called()


def test_collector_rejects_contradictory_modes_and_missing_directory(results):
    with pytest.raises(ValueError, match="at most one"):
        results.collect(use_as_protein_encoder=True, use_as_reaction_encoder=True)
    with pytest.raises(FileNotFoundError, match="output directory"):
        results.collect(
            use_as_protein_encoder=False,
            use_as_reaction_encoder=False,
            inference_dir="missing",
        )

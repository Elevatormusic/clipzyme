"""Check released-checkpoint screening mechanics on the public example fixture.

Run in an offline environment with prefetched CLIPZyme and ESM checkpoints.
This is an engineering consistency check, not evidence of catalytic activity.
"""

import argparse
import csv
import gc
import hashlib
import importlib.metadata
import json
import time
from pathlib import Path

import torch

from clipzyme import CLIPZyme, ReactionDataset
from clipzyme.utils.loading import default_collate
from clipzyme.utils.screening import collect_screening_results


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, ["reaction", "sequence", "protein_id", "cif"])
        writer.writeheader()
        writer.writerows(rows)


def run_mode(mode, rows, root, checkpoint, esm, device):
    """Run the actual dataset, wrapper, persistence and collection entry points."""
    csv_path = root / f"{mode}.csv"
    write_csv(csv_path, rows)
    protein_only, reaction_only = mode == "protein", mode == "reaction"
    args = argparse.Namespace(
        checkpoint_path=str(checkpoint),
        dataset_file_path=str(csv_path),
        inference_dir=str(root / "results"),
        save_hiddens=True,
        save_predictions=mode == "paired",
        use_as_protein_encoder=protein_only,
        use_as_reaction_encoder=reaction_only,
    )
    dataset = ReactionDataset(
        dataset_file_path=str(csv_path),
        esm_dir=None if reaction_only else str(esm),
        protein_cache_dir=str(root / "graph_cache"),
        use_as_protein_encoder=protein_only,
        use_as_reaction_encoder=reaction_only,
    )
    items = [dataset[index] for index in range(len(dataset))]
    del dataset
    gc.collect()
    batch = default_collate(items)
    model = CLIPZyme(args=args, device=device).eval()
    with torch.inference_mode():
        output = model(batch)
        for values in (output.protein_hiddens, output.reaction_hiddens):
            if values is not None:
                assert values.shape == (len(rows), 1280)
                assert torch.isfinite(values).all()
                torch.testing.assert_close(
                    values.norm(dim=1),
                    torch.ones(len(rows), device=values.device),
                    atol=1e-5,
                    rtol=1e-5,
                )
        if mode == "paired":
            expected = (output.protein_hiddens * output.reaction_hiddens).sum(dim=1)
            torch.testing.assert_close(output.scores, expected, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(
                output.protein_hiddens,
                model.extract_protein_features(batch),
                atol=1e-5,
                rtol=1e-5,
            )
            torch.testing.assert_close(
                output.reaction_hiddens,
                model.extract_reaction_features(batch),
                atol=1e-5,
                rtol=1e-5,
            )
            individual = [model(default_collate([item])).scores for item in items]
            torch.testing.assert_close(
                output.scores,
                torch.cat(individual),
                atol=1e-5,
                rtol=1e-5,
            )
        model.save_outputs(output)
    model.clean_up()
    ids = list(output.sample_ids)
    assert len(ids) == len(rows) == len(set(ids))
    scalar = root / f"{mode}.resolved.json"
    scalar.write_text(json.dumps(vars(args), indent=2))
    nested = root / f"{mode}.dispatcher.json"
    nested.write_text(
        json.dumps({"cartesian_hyperparams": {k: [v] for k, v in vars(args).items()}})
    )
    for config in (scalar, nested):
        result = collect_screening_results(str(config))
        for name in ("protein", "reaction"):
            values = getattr(output, name + "_hiddens")
            found = getattr(result, name + "_hiddens")
            if values is None:
                assert found is None
            else:
                expected = {
                    sample_id: value.cpu() for sample_id, value in zip(ids, values)
                }
                assert getattr(result, name + "_ids") == sorted(ids)
                torch.testing.assert_close(
                    found, torch.stack([expected[k] for k in sorted(ids)])
                )
        if mode == "paired":
            expected_scores = dict(zip(ids, output.scores.cpu().tolist()))
            assert set(result.predictions.sample_id) == set(ids)
            for row in result.predictions.itertuples():
                assert abs(row.score - expected_scores[row.sample_id]) < 1e-6
    summary = {
        "mode": mode,
        "rows": len(rows),
        "sample_ids": ids,
        "scores": output.scores.cpu().tolist() if output.scores is not None else None,
        "finite_unit_embeddings": True,
        "flat_and_nested_round_trip": True,
    }
    del model, output, batch, items
    gc.collect()
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--esm-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu"], default="cpu")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(0)
    start = time.monotonic()
    repository = Path(__file__).resolve().parents[1]
    with (repository / "files/new_data.csv").open(newline="") as stream:
        reference = next(csv.DictReader(stream))
    reference["cif"] = str(repository / reference["cif"])
    repeated = dict(reference, protein_id="public_fixture.1")
    reverse = dict(
        repeated, reaction=">>".join(reference["reaction"].split(">>")[::-1])
    )
    modes = [
        run_mode(
            "paired",
            [repeated, repeated, reverse],
            args.output,
            args.checkpoint,
            args.esm_dir,
            args.device,
        ),
        run_mode(
            "protein",
            [dict(repeated, reaction="")],
            args.output,
            args.checkpoint,
            args.esm_dir,
            args.device,
        ),
        run_mode(
            "reaction",
            [dict(repeated, sequence="", protein_id="", cif="")],
            args.output,
            args.checkpoint,
            args.esm_dir,
            args.device,
        ),
    ]
    report = {
        "status": "passed",
        "device": args.device,
        "modes": modes,
        "elapsed_seconds": time.monotonic() - start,
        "versions": {
            p: importlib.metadata.version(p)
            for p in (
                "torch",
                "pytorch-lightning",
                "torch-geometric",
                "rdkit",
                "fair-esm",
            )
        },
        "fixture_sha256": hashlib.sha256(
            Path(reference["cif"]).read_bytes()
        ).hexdigest(),
        "scope": (
            "Public example fixture; execution/consistency only, "
            "no catalytic validation."
        ),
    }
    (args.output / "checkpoint_smoke.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

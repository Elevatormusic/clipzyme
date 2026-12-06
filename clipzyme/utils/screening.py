import json
import os
from typing import List, NamedTuple, Optional, Tuple, Union
from pathlib import Path
import torch
from torch_geometric.data import Data as pygData
import pandas as pd
from clipzyme.utils.wln_processing import get_bond_changes
from clipzyme.utils.pyg import from_mapped_smiles


class ScreeningResults(NamedTuple):
    predictions: Optional[pd.DataFrame]
    protein_hiddens: Optional[torch.Tensor]
    reaction_hiddens: Optional[torch.Tensor]
    protein_ids: Optional[List[str]]
    reaction_ids: Optional[List[str]]


def load_hidden(hiddens_dir: Path, file: str) -> Union[torch.Tensor, None]:
    """
    Load hidden representation from a file

    Parameters
    ----------
    hiddens_dir : Path
        directory where hidden representations are saved
    file : str
        file name of hidden representation

    Returns
    -------
    Union[torch.Tensor, None]
        hidden representation tensor or None if file does not exist
    """
    try:
        return torch.load(
            hiddens_dir.joinpath(file), map_location="cpu", weights_only=True
        )
    except FileNotFoundError:
        return None


def collect_screening_results(config_path: str) -> ScreeningResults:
    """
    Collect screening results from a screening experiment

    Parameters
    ----------
    config_path : str
        path to screening experiment configuration file

    Returns
    -------
    ScreeningResults
        Predictions, embedding tensors, and the IDs aligned with their rows
    """
    with open(config_path, "r") as config_file:
        config = json.load(config_file)
    if config.get("paired_hyperparams") or config.get("tune_hyperparams"):
        raise ValueError(
            "Collect one resolved run at a time for paired or tuned configurations"
        )
    if "cartesian_hyperparams" in config:
        resolved = {}
        for key, values in config["cartesian_hyperparams"].items():
            if not isinstance(values, list) or len(values) != 1:
                raise ValueError(
                    "Collect one run at a time: cartesian_hyperparams "
                    "must contain singleton lists"
                )
            resolved[key] = values[0]
        config = resolved
    for key in ("save_hiddens", "save_predictions"):
        if not isinstance(config.get(key), bool):
            raise ValueError(f"{key} must be a resolved boolean")
    protein_only = config.get("use_as_protein_encoder", False)
    reaction_only = config.get("use_as_reaction_encoder", False)
    if not isinstance(protein_only, bool) or not isinstance(reaction_only, bool):
        raise ValueError("Encoder-only flags must be resolved booleans")
    if protein_only and reaction_only:
        raise ValueError("Choose at most one encoder-only mode")
    if (protein_only or reaction_only) and config["save_predictions"]:
        raise ValueError("Encoder-only runs do not produce paired predictions")
    inference_dir = config["inference_dir"]
    save_hiddens = config["save_hiddens"]
    save_predictions = config["save_predictions"]
    if not (save_hiddens or save_predictions):
        return ScreeningResults(None, None, None, None, None)
    checkpoint_path = Path(config["checkpoint_path"])
    dataset_path = Path(config["dataset_file_path"])
    # get directory where hiddens are saved
    hiddens_dir = Path(inference_dir) / checkpoint_path.stem / dataset_path.stem
    if not hiddens_dir.is_dir():
        raise FileNotFoundError(
            f"Screening output directory does not exist: {hiddens_dir}"
        )

    predictions = None
    if save_predictions:
        # get path to predictions (screening scores)
        predictions_path = os.path.join(hiddens_dir, "predictions.csv")
        predictions = pd.read_csv(
            predictions_path, dtype={"sample_id": str}, keep_default_na=False
        )
        if not {"sample_id", "score"}.issubset(predictions.columns):
            raise ValueError("predictions.csv must contain sample_id and score columns")
        if (
            predictions.sample_id.eq("").any()
            or predictions.sample_id.duplicated().any()
        ):
            raise ValueError("predictions.csv contains empty or duplicate sample IDs")
        predictions["score"] = pd.to_numeric(predictions["score"], errors="raise")
        if not torch.isfinite(torch.tensor(predictions.score.to_numpy())).all():
            raise ValueError("predictions.csv contains non-finite scores")
        predictions = predictions.sort_values("sample_id").reset_index(drop=True)

    protein_hiddens: Optional[torch.Tensor] = None
    reaction_hiddens: Optional[torch.Tensor] = None
    protein_ids: Optional[List[str]] = None
    reaction_ids: Optional[List[str]] = None
    if save_hiddens:

        def collect_modality(modality: str) -> Tuple[List[str], Optional[torch.Tensor]]:
            suffix = f".{modality}.pt"
            files = sorted(
                hiddens_dir.glob(f"sample_*{suffix}"),
                key=lambda file: file.name[len("sample_") : -len(suffix)],
            )
            ids: List[str] = []
            hiddens: List[torch.Tensor] = []
            for file in files:
                sample_id = file.name[len("sample_") : -len(suffix)]
                try:
                    hidden = load_hidden(hiddens_dir, file.name)
                    if not sample_id or not isinstance(hidden, torch.Tensor):
                        raise ValueError("expected a sample ID and tensor")
                    if (
                        hidden.ndim != 1
                        or hidden.numel() == 0
                        or not torch.isfinite(hidden).all()
                    ):
                        raise ValueError("expected a nonempty finite embedding vector")
                    if hiddens and (
                        hidden.shape != hiddens[0].shape
                        or hidden.dtype != hiddens[0].dtype
                    ):
                        raise ValueError("embedding shapes or dtypes differ")
                except Exception as e:
                    raise ValueError(f"Invalid screening embedding: {file}: {e}") from e
                ids.append(sample_id)
                hiddens.append(hidden)
            return ids, torch.stack(hiddens) if hiddens else None

        protein_ids, protein_hiddens = collect_modality("protein")
        reaction_ids, reaction_hiddens = collect_modality("reaction")
        if (protein_only and reaction_ids) or (reaction_only and protein_ids):
            raise ValueError(
                "Embedding files contradict the configured encoder-only mode"
            )
        if not (protein_only or reaction_only) and protein_ids != reaction_ids:
            raise ValueError("Protein and reaction embedding sample IDs do not match")
        if protein_hiddens is not None and reaction_hiddens is not None:
            if protein_hiddens.shape != reaction_hiddens.shape:
                raise ValueError("Protein and reaction embedding shapes do not match")
        if predictions is not None and predictions.sample_id.tolist() != protein_ids:
            raise ValueError("Prediction and embedding sample IDs do not match")

    # collect
    output = ScreeningResults(
        predictions=predictions,
        protein_hiddens=protein_hiddens,
        reaction_hiddens=reaction_hiddens,
        protein_ids=protein_ids,
        reaction_ids=reaction_ids,
    )

    return output


def process_mapped_reaction(
    reaction: str, bond_changes=None, use_one_hot_mol_features: bool = False
) -> Tuple[pygData, pygData]:
    """
    Process a mapped reaction string into a PyG data object

    Parameters
    ----------
    reaction : str
        mapped reaction string
    bond_changes : list, optional
        list of bond change t (i,j,t) associated with edges (i,j), by default None
    use_one_hot_mol_features : bool, optional
        whether to use one-hot features for molecules , by default False

    Returns
    -------
    tuple of PyG data objects
        reactants and products as PyG data objects
    """
    reactant_smiles, product_smiles = reaction.split(">>")

    reactants, atom_map2new_index = from_mapped_smiles(
        reactant_smiles,
        encode_no_edge=True,
        use_one_hot_encoding=use_one_hot_mol_features,
    )
    products, _ = from_mapped_smiles(
        product_smiles,
        encode_no_edge=True,
        use_one_hot_encoding=use_one_hot_mol_features,
    )

    if bond_changes is None:
        bond_changes = get_bond_changes(reaction)

    bond_changes = [
        (atom_map2new_index[int(u)], atom_map2new_index[int(v)], btype)
        for u, v, btype in bond_changes
    ]
    bond_changes = [(min(x, y), max(x, y), t) for x, y, t in bond_changes]
    reactants.bond_changes = bond_changes
    return reactants, products

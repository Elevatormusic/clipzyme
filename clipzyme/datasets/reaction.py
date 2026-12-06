import os
import argparse
from typing import Dict, List, Optional, Tuple, Union
from rich import print
from tqdm import tqdm
import hashlib
from collections import Counter
import pandas as pd
import Bio
import Bio.PDB
from Bio.Data.IUPACData import protein_letters_3to1
import torch
from torch.utils import data
from torch_geometric.data import Data as pygData
from esm import pretrained
from clipzyme.utils.registry import register_object
from clipzyme.utils.wln_processing import get_bond_changes
from clipzyme.utils.screening import process_mapped_reaction
from clipzyme.utils.protein_utils import (
    read_structure_file,
    filter_resolution,
    build_graph,
    compute_graph_edges,
    compute_node_embedding,
)

protein_letters_3to1.update({k.upper(): v for k, v in protein_letters_3to1.items()})


@register_object("reactions_dataset", "dataset")
class ReactionDataset(data.Dataset):
    use_as_protein_encoder: bool
    use_as_reaction_encoder: bool

    def __init__(
        self,
        args: Optional[argparse.Namespace] = None,
        dataset_file_path: Optional[str] = None,
        esm_dir: Optional[str] = None,
        protein_cache_dir: Optional[str] = None,
        use_as_protein_encoder: bool = False,
        use_as_reaction_encoder: bool = False,
    ) -> None:
        """
        Create a dataset of reactions and proteins from a CSV file

        Parameters
        ----------
        args: argparse.Namespace
            Arguments from command line
        dataset_file_path: str
            Path to CSV file with headers ['reaction', 'sequence', 'protein_id', 'cif']
        esm_dir: str
            Path to ESM model directory
        protein_cache_dir: str
            Directory to save/load protein graphs
        use_as_protein_encoder: bool
            Use the protein encoder without reaction filtering
        use_as_reaction_encoder: bool
            Use the reaction encoder without protein filtering

        Raises
        ------
        ValueError
            If a required CSV header or an enabled modality's input is missing
        """
        super(ReactionDataset, self).__init__()

        if args is None:
            csv_path = dataset_file_path
            esm_dir = esm_dir
            protein_cache_dir = protein_cache_dir
            self.use_as_protein_encoder = use_as_protein_encoder
            self.use_as_reaction_encoder = use_as_reaction_encoder
        else:
            csv_path = args.dataset_file_path
            esm_dir = args.esm_dir
            protein_cache_dir = args.protein_cache_dir
            self.use_as_protein_encoder = args.use_as_protein_encoder
            self.use_as_reaction_encoder = args.use_as_reaction_encoder

        if any(
            not isinstance(flag, bool)
            for flag in (self.use_as_protein_encoder, self.use_as_reaction_encoder)
        ):
            raise ValueError("Encoder-only flags must be booleans")
        if self.use_as_protein_encoder and self.use_as_reaction_encoder:
            raise ValueError("Choose at most one encoder-only mode")

        print("Preparing dataset")
        csv_dataset = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
        if not {"reaction", "sequence", "protein_id", "cif"}.issubset(
            csv_dataset.columns
        ):
            raise ValueError(
                "CSV file must have headers 'reaction', 'sequence', "
                "'protein_id', and 'cif'"
            )
        self.dataset = self.create_dataset(csv_dataset)

        self.protein_cache_dir = protein_cache_dir
        if self.dataset and not self.use_as_reaction_encoder:
            if esm_dir is None:
                raise ValueError("esm_dir is required for protein inputs")
            print("Loading ESM model")
            esm_path = os.path.join(esm_dir, "esm2_t33_650M_UR50D.pt")
            self.esm_model, self.alphabet = pretrained.load_model_and_alphabet(esm_path)
            self.batch_converter = self.alphabet.get_batch_converter()
            if protein_cache_dir:
                esm_stat = os.stat(esm_path)
                self.esm_cache_identity = (
                    os.path.realpath(esm_path),
                    esm_stat.st_size,
                    esm_stat.st_mtime_ns,
                )
                os.makedirs(protein_cache_dir, exist_ok=True)

        print(self.SUMMARY_STATEMENT)

    def create_dataset(self, csv_dataset: pd.DataFrame) -> List[dict]:
        """
        Create dataset of reactions and proteins from CSV file

        Parameters
        ----------
        csv_path : str
            Path to CSV file with headers ['reaction', 'sequence', 'cif']

        Returns
        -------
        List[dict]
            _description_
        """

        dataset = []

        protein_inputs: Dict[str, Tuple[str, str]] = {}
        for rowid, row in tqdm(
            csv_dataset.iterrows(),
            desc="Building dataset",
            total=len(csv_dataset),
            ncols=100,
        ):
            reactants, products, bond_changes = [], [], []
            if not self.use_as_protein_encoder:
                sides = row["reaction"].split(">>")
                if len(sides) != 2 or not all(side.strip() for side in sides):
                    raise ValueError(
                        f"CSV row {rowid + 2}: expected reactants>>products"
                    )
                reactants, products = [side.split(".") for side in sides]
                try:
                    bond_changes = get_bond_changes(row["reaction"])
                except Exception as e:
                    raise ValueError(
                        f"CSV row {rowid + 2}: invalid mapped reaction"
                    ) from e
            if not self.use_as_reaction_encoder:
                if not all(
                    row[key].strip() for key in ("protein_id", "sequence", "cif")
                ):
                    raise ValueError(
                        f"CSV row {rowid + 2}: protein_id, sequence "
                        "and cif are required"
                    )
                if not os.path.isfile(row["cif"]):
                    raise ValueError(
                        f"CSV row {rowid + 2}: cif file does not exist: {row['cif']}"
                    )
                identity = (row["sequence"], os.path.abspath(row["cif"]))
                previous = protein_inputs.setdefault(row["protein_id"], identity)
                if previous != identity:
                    raise ValueError(
                        f"CSV row {rowid + 2}: conflicting protein inputs "
                        f"for {row['protein_id']}"
                    )
            if any(char in row["protein_id"] for char in ("/", "\\", "\x00")):
                raise ValueError(
                    f"CSV row {rowid + 2}: protein_id must be a filename component"
                )
            sample = {
                "protein_id": row["protein_id"],
                "sequence": row["sequence"],
                "reaction": row["reaction"],
                "reactants": reactants,
                "products": products,
                "cif_path": row["cif"],
                "sample_id": row["protein_id"],
                "bond_changes": bond_changes,
            }

            if self.skip_sample(sample):
                raise ValueError(
                    f"CSV row {rowid + 2}: screening requires sequence length <=650 "
                    "and a mapped reaction with bond changes for each enabled modality"
                )

            # add reaction sample to dataset
            dataset.append(sample)

        # Keep legacy IDs where unique. Reserve them before generating row IDs,
        # so a user-supplied ID cannot collide with a generated one.
        counts = Counter(sample["protein_id"] for sample in dataset)
        used_ids = {key for key, count in counts.items() if key and count == 1}
        for index, sample in enumerate(dataset):
            if not sample["protein_id"] or counts[sample["protein_id"]] > 1:
                sample_id = f"{sample['protein_id'] or 'reaction'}__row_{index + 1}"
                while sample_id in used_ids:
                    sample_id += "_"
                sample["sample_id"] = sample_id
                used_ids.add(sample_id)
        return dataset

    def skip_sample(self, sample: dict) -> bool:
        """
        Skip sample if criteria are not met

        Parameters
        ----------
        sample : dict
            Sample dictionary from dataset

        Returns
        -------
        bool
            True if sample should be skipped
        """
        # if dataset is not used only as reaction encoder
        if not self.use_as_reaction_encoder:
            # if sequence is unknown
            sequence = sample["sequence"]
            if len(sequence) == 0:
                return True

            if len(sequence) > 650:
                return True

            # check if cif file exists
            if not os.path.exists(sample["cif_path"]):
                return True

        # if dataset is not used only as protein encoder
        if not self.use_as_protein_encoder:
            # if no bond changes
            if len(sample["bond_changes"]) == 0:
                return True

        return False

    def create_protein_graph(self, sample: dict) -> Union[pygData, None]:
        """
        Create pyg protein graph from CIF file

        Parameters
        ----------
        sample : dict
            dataset sample

        Returns
        -------
        data
            pygData object with protein graph
        """
        try:
            raw_path = sample["cif_path"]
            sample_id = sample["sample_id"]
            if raw_path[-3:] == "pdb":
                protein_parser = Bio.PDB.PDBParser()
            elif raw_path[-3:] == "cif":
                protein_parser = Bio.PDB.MMCIFParser()
            protein_resolution = "residue"
            graph_edge_args = {"knn_size": 10}
            center_protein = True

            # parse pdb
            all_res, all_atom, all_pos = read_structure_file(
                protein_parser, raw_path, sample_id
            )
            # filter resolution of protein (backbone, atomic, etc.)
            atom_names, seq, pos = filter_resolution(
                all_res,
                all_atom,
                all_pos,
                protein_resolution=protein_resolution,
            )
            # generate graph
            data = build_graph(atom_names, seq, pos, sample_id)
            # kNN graph
            data = compute_graph_edges(data, **graph_edge_args)
            if center_protein:
                center = data["receptor"].pos.mean(dim=0, keepdim=True)
                data["receptor"].pos = data["receptor"].pos - center
                data.center = center

            sequence = sample["sequence"]
            data.structure_sequence = sequence

            node_embeddings_args = {
                "model": self.esm_model,
                "model_location": "",
                "alphabet": self.alphabet,
                "batch_converter": self.batch_converter,
            }
            node_embedding = compute_node_embedding(data, **node_embeddings_args)
            # Fix sequence length mismatches
            if len(data["receptor"].seq) != node_embedding.shape[0]:
                print("Computing seq embedding for mismatched seq length")
                AA_seq = ""
                for char in seq:
                    AA_seq += protein_letters_3to1[char]

                data.structure_sequence = AA_seq
                data["receptor"].x = compute_node_embedding(
                    data, **node_embeddings_args
                )
            else:
                data["receptor"].x = node_embedding

            if len(data["receptor"].seq) != data["receptor"].x.shape[0]:
                return None

            if hasattr(data, "x") and not hasattr(data["receptor"], "x"):
                data["receptor"].x = data.x

            if not hasattr(data, "structure_sequence"):
                data.structure_sequence = "".join(
                    [protein_letters_3to1[char] for char in data["receptor"].seq]
                )

            keep_keys = {
                "receptor",
                "structure_sequence",
                ("receptor", "contact", "receptor"),
            }

            data_keys = data.to_dict().keys()
            for d_key in data_keys:
                if d_key not in keep_keys:
                    delattr(data, d_key)

            coors = data["receptor"].pos
            feats = data["receptor"].x
            edge_index = data["receptor", "contact", "receptor"].edge_index
            assert coors.shape[0] == feats.shape[0], (
                f"Number of nodes do not match between coors ({coors.shape[0]}) "
                f"and feats ({feats.shape[0]})"
            )

            assert (
                max(edge_index[0]) < coors.shape[0]
                and max(edge_index[1]) < coors.shape[0]
            ), "Edge index contains node indices not present in coors"

            return data

        except Exception as e:
            print(
                f"Could not create protein graph for: {sample['protein_id']} "
                f"because of the exception {e}"
            )
            return None

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict:
        sample = self.dataset[index]
        sample_id = sample["sample_id"]
        try:
            protein_id = sample["protein_id"]

            item = {
                "protein_id": protein_id,
                "sample_id": sample_id,
                "cif_path": sample["cif_path"],
                "sequence": sample["sequence"],
            }
            if not self.use_as_protein_encoder:
                item["reactants"], item["products"] = process_mapped_reaction(
                    sample["reaction"], sample["bond_changes"]
                )
            if self.use_as_reaction_encoder:
                return item

            if self.protein_cache_dir:
                # Cache the actual protein input, not its display ID. Old ID-only
                # caches can contain graphs from another sequence or structure.
                digest = hashlib.sha256()
                digest.update(repr(self.esm_cache_identity).encode())
                sequence_bytes = sample["sequence"].encode()
                digest.update(len(sequence_bytes).to_bytes(8, "big"))
                digest.update(sequence_bytes)
                with open(sample["cif_path"], "rb") as structure:
                    for chunk in iter(lambda: structure.read(1024 * 1024), b""):
                        digest.update(chunk)
                graph_path_cache = os.path.join(
                    self.protein_cache_dir, f"protein_{digest.hexdigest()}.pt"
                )
                try:
                    data = torch.load(graph_path_cache)
                    if data is None:
                        data = self.create_protein_graph(item)
                        torch.save(data, graph_path_cache)
                except Exception:
                    data = self.create_protein_graph(item)
                    if data is None:
                        raise ValueError(
                            f"Could not create protein graph for:  {protein_id}"
                        )
                    torch.save(data, graph_path_cache)
            else:
                data = self.create_protein_graph(item)

            if data is None:
                raise ValueError(f"Could not create protein graph for: {protein_id}")
            item["graph"] = data

            return item

        except Exception as e:
            raise RuntimeError(f"Could not load sample {sample_id}: {e}") from e

    @property
    def SUMMARY_STATEMENT(self) -> str:
        reactions = [d["reaction"] for d in self.dataset]
        proteins = [d["sequence"] for d in self.dataset]

        statement = f""" 
        DATASET CREATED:
        * Number of samples: {len(self.dataset)}
        * Number of reactions: {len(set(reactions))}
        * Number of proteins: {len(set(proteins))}
        """
        return statement

"""Model and input helpers; gene mappings always follow live GPRs."""
from __future__ import annotations

from pathlib import Path
import numpy as np
from scipy import sparse
from cobra.io import load_json_model, load_matlab_model, read_sbml_model


def load_matlab_model_rxnGeneMat(infile_path, variable_name=None, inf=np.inf):
    model = load_matlab_model(str(infile_path), variable_name=variable_name, inf=inf)
    rows, cols = [], []
    gene_index = {g.id: i for i, g in enumerate(model.genes)}
    for i, rxn in enumerate(model.reactions):
        for gene in rxn.genes:
            rows.append(i)
            cols.append(gene_index[gene.id])
    # Rebuild rather than assume the MAT file's gene order survived parsing.
    model.rxnGeneMat = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)),
                                       shape=(len(model.reactions), len(model.genes)))
    return model


def load_model(path, variable_name=None):
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".mat":
        return load_matlab_model_rxnGeneMat(path, variable_name)
    if suffix == ".json":
        return load_json_model(str(path))
    if suffix in {".xml", ".sbml"}:
        return read_sbml_model(str(path))
    raise ValueError("Model must be .mat, .json, .xml or .sbml")


def batch_input_preprocess(data_dir, prefix_name, medium):
    """Return deterministic, aligned data/prefix/medium lists for *_genes.* files."""
    pairs = []
    for path in sorted(Path(data_dir).iterdir()):
        if path.is_file() and path.stem.endswith("_genes"):
            stem = path.stem[:-6]
            pairs.append((str(path.with_name(stem + path.suffix)), f"{prefix_name}_{stem}"))
    pairs = list(dict.fromkeys(pairs))
    return [p[0] for p in pairs], [p[1] for p in pairs], [medium] * len(pairs)

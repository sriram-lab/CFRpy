import json
import subprocess
import sys

import cobra
import numpy as np
import pandas as pd
import pytest

from cfrpy import batch_input_preprocess, load_matlab_model_rxnGeneMat, process_flux


def small_model():
    cobra.Configuration().solver = "glpk"
    model = cobra.Model("io_test")
    r = cobra.Reaction("r", lower_bound=0, upper_bound=2)
    r.gene_reaction_rule = "123 and 456"
    model.add_reactions([r])
    model.objective = r
    return model


def test_matlab_matrix_follows_loaded_ids(tmp_path):
    model = small_model()
    path = tmp_path / "model.mat"
    cobra.io.save_matlab_model(model, str(path))
    loaded = load_matlab_model_rxnGeneMat(path)
    assert loaded.rxnGeneMat.shape == (len(loaded.reactions), len(loaded.genes))
    for i, r in enumerate(loaded.reactions):
        for j, g in enumerate(loaded.genes):
            assert loaded.rxnGeneMat[i, j] == int(g in r.genes)


def test_batch_pairs_remain_aligned(tmp_path):
    for name in ["z_genes.csv", "a_genes.csv", "notes.txt"]:
        (tmp_path / name).touch()
    data, prefixes, media = batch_input_preprocess(tmp_path, "study", "DMEMF12")
    assert data == [str(tmp_path / "a.csv"), str(tmp_path / "z.csv")]
    assert prefixes == ["study_a", "study_z"]
    assert media == ["DMEMF12", "DMEMF12"]


def test_cli_continuous_flux_and_provenance(tmp_path):
    model = small_model()
    model_path = tmp_path / "model.json"
    expression = tmp_path / "expression.csv"
    output = tmp_path / "flux.csv"
    cobra.io.save_json_model(model, str(model_path))
    pd.DataFrame({"cell": [3, 3]}, index=["123", "456"]).to_csv(expression)
    command = [sys.executable, "-m", "cfrpy", "--model", str(model_path),
               "--expression", str(expression), "--output", str(output), "--solver", "glpk"]
    result = subprocess.run(command, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr + result.stdout
    assert pd.read_csv(output, index_col=0).loc["r", "cell"] == pytest.approx(2)
    record = json.loads(output.with_suffix(".provenance.json").read_text())
    assert record["solver"] == "glpk" and len(record["model_sha256"]) == 64
    assert pd.read_csv(output.with_suffix(".diagnostics.csv"), index_col=0).loc["cell", "Status"] == "optimal"
    again = subprocess.run(command, capture_output=True, text=True, timeout=30)
    assert again.returncode != 0 and "already exists" in again.stderr


def test_binary_processing_retains_metadata_and_handles_zero():
    model = small_model()
    flux = pd.DataFrame({"Reaction": ["test"], "cell": [0.]}, index=["r"])
    output = process_flux(model, flux, baseline=pd.Series([0.], index=["r"]))
    assert output.loc["r", "Reaction"] == "test" and output.loc["r", "cell"] == 0
    with pytest.raises(ValueError, match="all model reactions"):
        process_flux(model, flux.iloc[:0])


def test_legacy_imports():
    from CFRpy.cfr_suite import cfr_optimize
    import cfrpy
    assert cfr_optimize is cfrpy.cfr_optimize

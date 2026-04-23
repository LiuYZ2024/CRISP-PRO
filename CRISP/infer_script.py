"""Generic inference entrypoint for CRISP checkpoints."""

from __future__ import annotations

import argparse

import pandas as pd
import scanpy as sc
import yaml

from CRISP.trainer import Trainer


def load_yaml(path: str):
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def resolve_path(config_path: str, maybe_path: str) -> str:
    import os
    from pathlib import Path

    if os.path.isabs(maybe_path):
        return maybe_path
    return str((Path(config_path).resolve().parent / maybe_path).resolve())


def main():
    parser = argparse.ArgumentParser(description="CRISP inference script")
    parser.add_argument("--config", required=True, help="Training/eval config YAML.")
    parser.add_argument("--model_path", required=True, help="Checkpoint path.")
    parser.add_argument("--adata_path", default=None, help="Optional override for h5ad path.")
    parser.add_argument("--drug_emb", default=None, help="Optional override for drug embedding parquet.")
    parser.add_argument("--cell_type_value", default=None, help="Control cell type to select.")
    parser.add_argument("--dose", type=float, default=None, help="Dose override.")
    parser.add_argument("--drug_name", default=None, help="Drug name override.")
    parser.add_argument("--smile", default=None, help="SMILES override.")
    args = parser.parse_args()

    config = load_yaml(args.config)
    dataset_cfg = config["dataset"]
    model_cfg = config["model"]

    adata_path = args.adata_path or resolve_path(args.config, dataset_cfg["adata_obj"])
    drug_emb_path = args.drug_emb or resolve_path(args.config, model_cfg["drug_emb"])

    adata = sc.read(adata_path)
    smile_df = pd.read_parquet(drug_emb_path)
    obs = adata.obs

    control_key = dataset_cfg["control_key"]
    celltype_key = dataset_cfg["celltype_key"]
    perturbation_key = dataset_cfg["perturbation_key"]
    smiles_key = dataset_cfg["smiles_key"]
    dose_key = dataset_cfg["dose_key"]
    fm_key = dataset_cfg["FM_key"]

    control_obs = obs[obs[control_key] == 1]
    if len(control_obs) == 0:
        raise RuntimeError("No control samples found for inference.")

    selected_cell_type = args.cell_type_value or control_obs[celltype_key].iloc[0]
    adata_ctrl = adata[
        (obs[control_key] == 1) & (obs[celltype_key] == selected_cell_type)
    ].copy()

    treated_obs = obs[obs[control_key] != 1]
    if len(treated_obs) == 0:
        raise RuntimeError("No treated samples found to infer default drug/dose.")

    treated_row = treated_obs.iloc[0]
    dose = args.dose if args.dose is not None else float(treated_row[dose_key])
    smile = args.smile or treated_row[smiles_key]
    drug_name = args.drug_name

    exp = Trainer()
    exp.load_model(args.model_path)
    adata_pred, adata_lat, adata_mu = exp.get_prediction(
        adata_ctrl=adata_ctrl,
        dose=dose,
        drug_name=drug_name,
        smile=smile,
        smile_df=smile_df,
        FM_emb=fm_key,
    )

    print("infer_ok", True)
    print("selected_cell_type", selected_cell_type)
    print("pred_shape", adata_pred.shape)
    print("lat_shape", adata_lat.shape)
    print("mu_shape", adata_mu.shape)


if __name__ == "__main__":
    main()

"""Minimal reproducible smoke tests for CRISP and multimodal drug encoding."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd
import scanpy as sc
import torch
import yaml

from CRISP.trainer import Trainer


def load_yaml(path: str):
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def resolve_path(config_path: str, maybe_path: str) -> str:
    if os.path.isabs(maybe_path):
        return maybe_path
    return str((Path(config_path).resolve().parent / maybe_path).resolve())


def select_inference_inputs(adata, config):
    dataset_cfg = config["dataset"]
    obs = adata.obs

    control_key = dataset_cfg["control_key"]
    celltype_key = dataset_cfg["celltype_key"]
    perturbation_key = dataset_cfg["perturbation_key"]
    smiles_key = dataset_cfg["smiles_key"]
    dose_key = dataset_cfg["dose_key"]
    fm_key = dataset_cfg["FM_key"]

    control_obs = obs[obs[control_key] == 1]
    if len(control_obs) == 0:
        raise RuntimeError("Smoke inference requires at least one control sample.")
    selected_celltype = control_obs[celltype_key].iloc[0]
    adata_ctrl = adata[
        (obs[control_key] == 1) & (obs[celltype_key] == selected_celltype)
    ].copy()
    adata_ctrl = adata_ctrl[: min(32, adata_ctrl.shape[0])].copy()

    treated_obs = obs[obs[control_key] != 1]
    if len(treated_obs) == 0:
        raise RuntimeError("Smoke inference requires at least one treated sample.")
    treated_row = treated_obs.iloc[0]

    return {
        "adata_ctrl": adata_ctrl,
        "dose": float(treated_row[dose_key]),
        "smile": treated_row[smiles_key],
        "drug_name": treated_row[perturbation_key],
        "FM_emb": fm_key,
    }


def save_checkpoint(model: Trainer, save_dir: str) -> str:
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    checkpoint_path = os.path.join(save_dir, "model.pt")
    torch.save(
        (
            model.autoencoder.state_dict(),
            model.autoencoder.init_args,
            model.autoencoder.history,
        ),
        checkpoint_path,
    )
    return checkpoint_path


def main():
    parser = argparse.ArgumentParser(description="CRISP smoke tests")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument("--save_dir", required=True, help="Output directory.")
    parser.add_argument(
        "--drug_encoder_mode",
        default="original",
        choices=["original", "multimodal"],
        help="Drug encoder mode for smoke test.",
    )
    parser.add_argument(
        "--use_fake_modal_data",
        type=int,
        default=0,
        choices=[0, 1],
        help="Use deterministic fake image/graph modal inputs.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=8,
        help="Batch size override for the smoke training step.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed.",
    )
    args = parser.parse_args()

    config = load_yaml(args.config)
    model_cfg = config.setdefault("model", {})
    config["dataset"]["adata_obj"] = resolve_path(args.config, config["dataset"]["adata_obj"])
    model_cfg["drug_emb"] = resolve_path(args.config, model_cfg["drug_emb"])
    model_cfg["seed"] = args.seed
    model_cfg["drug_encoder_mode"] = args.drug_encoder_mode
    multimodal_cfg = dict(model_cfg.get("multimodal_drug", {}))
    multimodal_cfg["use_fake_modal_data"] = bool(args.use_fake_modal_data)
    model_cfg["multimodal_drug"] = multimodal_cfg

    exp = Trainer()
    exp.init_dataset(**config["dataset"], seed=args.seed)
    exp.init_drug_embedding(chem_model="rdkit", chem_df=model_cfg["drug_emb"])
    exp.init_model(
        hparams=json.dumps({"batch_size": args.batch_size}),
        mmd_co=model_cfg.get("mmd_co", 0.1),
        celltype_co=model_cfg.get("celltype_co", 1),
        seed=args.seed,
        drug_encoder_mode=args.drug_encoder_mode,
        multimodal_drug_config=multimodal_cfg,
    )
    exp.load_train()

    batch = next(iter(exp.datasets["loader_tr"]))
    stats = exp.autoencoder.iter_update(
        genes=batch[0],
        cell_embeddings=batch[1],
        drugs_idx=batch[2],
        dosages=batch[3],
        degs=batch[4],
        celltype_idx=batch[5],
        covariates=batch[12],
        neg_genes=batch[6],
        neg_cell_embeddings=batch[7],
        neg_drugs_idx=batch[8],
        neg_dosages=batch[9],
        neg_degs=batch[10],
        neg_celltype_idx=batch[11],
        neg_covariates=batch[13],
    )
    checkpoint_path = save_checkpoint(exp, args.save_dir)

    reloaded = Trainer()
    reloaded.load_model(checkpoint_path)

    adata = sc.read(config["dataset"]["adata_obj"])
    smile_df = pd.read_parquet(model_cfg["drug_emb"])
    infer_inputs = select_inference_inputs(adata, config)
    adata_pred, adata_lat, adata_mu = reloaded.get_prediction(
        adata_ctrl=infer_inputs["adata_ctrl"],
        dose=infer_inputs["dose"],
        drug_name=None,
        smile=infer_inputs["smile"],
        smile_df=smile_df,
        FM_emb=infer_inputs["FM_emb"],
        return_adata=True,
    )

    print("smoke_mode=train+infer")
    print("drug_encoder_mode", args.drug_encoder_mode)
    print("use_fake_modal_data", bool(args.use_fake_modal_data))
    print("train_step_ok", True)
    print("loss", stats["loss"])
    print("checkpoint_path", checkpoint_path)
    print("infer_ok", True)
    print("pred_shape", adata_pred.shape)
    print("lat_shape", adata_lat.shape)
    print("mu_shape", adata_mu.shape)


if __name__ == "__main__":
    main()

import scanpy as sc
import pandas as pd
import CRISP.trainer as ct

nips = sc.read("/home/u2023312303/nature子刊/刘耀泽实验/CRISP-PRO/CRISP_assets/CRISP_data/nips_pp_scFM_resplit-003.h5ad")
smile_df = pd.read_parquet("/home/u2023312303/nature子刊/刘耀泽实验/CRISP-PRO/data/drug_embeddings/rdkit2D_embedding_lincs_nips.parquet")
drug_to_smile = dict(zip(nips.obs['condition'], nips.obs['SMILES']))

adata_ctrl = nips[(nips.obs['control'] == 1) & (nips.obs['cell_type'] == 'B cells')].copy()

drug = 'Palbociclib'
dose = 0.07092198581560284
smile = drug_to_smile[drug]

exp = ct.Trainer()
exp.load_model("/home/u2023312303/nature子刊/刘耀泽实验/CRISP-PRO/CRISP_assets/CRISP_data/CRISP_data-20260422T044646Z-3-001/CRISP_data/model_weights/nips_split_model.pt")

adata_pred, adata_lat, adata_mu = exp.get_prediction(
    adata_ctrl=adata_ctrl,
    dose=dose,
    smile=smile,
    smile_df=smile_df,
    FM_emb='X_scGPT'
)

print("Prediction finished")
print("pred:", adata_pred.shape)
print("lat:", adata_lat.shape)
print("mu:", adata_mu.shape)
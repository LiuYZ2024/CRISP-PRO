#!/usr/bin/env bash
set -euo pipefail

# Unified launcher for CRISP v1 experiments.
# Adjustable parameters:
MODE="${MODE:-smoke}"                      # train | infer | smoke
CONDA_ENV="${CONDA_ENV:-crisp_env}"
DEVICE="${DEVICE:-0}"                      # maps to CUDA_VISIBLE_DEVICES
SEED="${SEED:-0}"
CONFIG="${CONFIG:-experiments/results/sciplex3_split_seed0/config.yaml}"
SAVE_DIR="${SAVE_DIR:-outputs/v1_smoke}"
MODEL_PATH="${MODEL_PATH:-${SAVE_DIR}/model.pt}"
ADATA_PATH="${ADATA_PATH:-}"
DRUG_EMB_PATH="${DRUG_EMB_PATH:-}"
DRUG_ENCODER_MODE="${DRUG_ENCODER_MODE:-original}"   # original | multimodal
USE_FAKE_MODAL_DATA="${USE_FAKE_MODAL_DATA:-0}"      # 0 | 1
BATCH_SIZE="${BATCH_SIZE:-8}"
SPLIT="${SPLIT:-split}"
MMD="${MMD:-0.1}"
CELLTYPE_CO="${CELLTYPE_CO:-1}"
HPARAMS_JSON="${HPARAMS_JSON:-{\"batch_size\": ${BATCH_SIZE}}}"

mkdir -p "${SAVE_DIR}"

run_train() {
  CUDA_VISIBLE_DEVICES="${DEVICE}" conda run -n "${CONDA_ENV}" python -u CRISP/train_script.py \
    --config "${CONFIG}" \
    --split "${SPLIT}" \
    --seed "${SEED}" \
    --savedir "${SAVE_DIR}" \
    --MMD "${MMD}" \
    --celltype_co "${CELLTYPE_CO}" \
    --drug_encoder_mode "${DRUG_ENCODER_MODE}" \
    --use_fake_modal_data "${USE_FAKE_MODAL_DATA}" \
    --hparams_json "${HPARAMS_JSON}" \
    ${DRUG_EMB_PATH:+--drug_emb "${DRUG_EMB_PATH}"} \
    ${ADATA_PATH:+--data_path "${ADATA_PATH}"}
}

run_infer() {
  CUDA_VISIBLE_DEVICES="${DEVICE}" conda run -n "${CONDA_ENV}" python -u CRISP/infer_script.py \
    --config "${CONFIG}" \
    --model_path "${MODEL_PATH}" \
    ${ADATA_PATH:+--adata_path "${ADATA_PATH}"} \
    ${DRUG_EMB_PATH:+--drug_emb "${DRUG_EMB_PATH}"}
}

run_smoke() {
  CUDA_VISIBLE_DEVICES="${DEVICE}" conda run -n "${CONDA_ENV}" python -u CRISP/smoke_test.py \
    --config "${CONFIG}" \
    --save_dir "${SAVE_DIR}" \
    --seed "${SEED}" \
    --batch_size "${BATCH_SIZE}" \
    --drug_encoder_mode "${DRUG_ENCODER_MODE}" \
    --use_fake_modal_data "${USE_FAKE_MODAL_DATA}"
}

case "${MODE}" in
  train)
    run_train
    ;;
  infer)
    run_infer
    ;;
  smoke)
    run_smoke
    ;;
  *)
    echo "Unsupported MODE=${MODE}. Use train|infer|smoke." >&2
    exit 1
    ;;
esac

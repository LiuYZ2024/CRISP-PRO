# CRISP-PRO 项目讲解

这份文档面向“准备开始修改代码”的开发视角，重点讲清楚这个仓库当前的代码组织、数据组织、训练与推理入口、实验版图、配置文件、主要模型文件，以及它依赖的预训练/预计算特征。

说明：
- 以下内容以当前仓库根目录 `CRISP-PRO/` 下的主代码为准。
- 仓库里还存在一份嵌套副本 `CRISP_assets/CRISP_data/CRISP-PRO-main/`，结构与主包相似，但实际开发时建议统一以根目录 `CRISP/` 为准，避免两套代码混用。
- 这份总结是基于当前代码、配置、日志和现有文件路径梳理出来的，不是论文复述。

## 1. 数据在哪里？数据的构成、维度和使用方式是什么？

### 1.1 数据在哪里

这个项目训练和推理的核心输入不是原始文本或表格，而是：

1. `h5ad` 格式的单细胞数据集
2. `parquet` 格式的药物化学 embedding 文件
3. 训练后保存的 `model.pt` 或已有的预训练权重

当前仓库中常见的数据路径来源有三类：

- 文档说明路径：
  - `README.md`
  - `data/README.md`
- 训练模板配置：
  - `experiments/configs/nips.yaml`
  - `experiments/configs/sci.yaml`
- 实际运行过的一次配置快照：
  - `experiments/results/sciplex3_split_seed0/config.yaml`

当前仓库里已经出现过的真实数据/权重路径包括：

- SciPlex3 训练数据：
  - `/home/u2023312303/nature子刊/刘耀泽实验/CRISP-PRO/CRISP_assets/CRISP_data/CRISP_data-20260422T044646Z-3-004/CRISP_data/sciplex3_pp_hvgenes_scFM_resplit.h5ad`
- NIPS 推理示例数据：
  - `/home/u2023312303/nature子刊/刘耀泽实验/CRISP-PRO/CRISP_assets/CRISP_data/nips_pp_scFM_resplit-003.h5ad`
- SciPlex3 药物 embedding：
  - `/home/u2023312303/nature子刊/刘耀泽实验/CRISP-PRO/data/drug_embeddings/embeddings_lincs_sciplex3.parquet`
- NIPS 药物 embedding：
  - `/home/u2023312303/nature子刊/刘耀泽实验/CRISP-PRO/data/drug_embeddings/rdkit2D_embedding_lincs_nips.parquet`
- 一个已有模型权重：
  - `/home/u2023312303/nature子刊/刘耀泽实验/CRISP-PRO/CRISP_assets/CRISP_data/CRISP_data-20260422T044646Z-3-001/CRISP_data/model_weights/nips_split_model.pt`

另外，README 也说明了项目作者提供了 Google Drive 下载链接，里面包含预处理好的数据和模型参数。

### 1.2 数据的核心载体是什么

训练和推理的核心载体是 `AnnData`，即 `h5ad` 文件。

在代码里，`CRISP/data.py` 的 `Dataset` 类负责读取这个对象：

- 如果传入的是路径，就 `scanpy.read(...)`
- 如果传入的是 `AnnData` 对象，就直接使用

项目实际依赖的数据结构主要是：

- `adata.X`：基因表达矩阵
- `adata.obs[...]`：每个细胞的元信息
- `adata.obsm[...]`：预计算好的 foundation model embedding
- `adata.uns[...]`：每个扰动组合对应的 DEG 字典

### 1.3 项目真正依赖哪些字段

这些字段不是写死在代码里的，而是通过 yaml 配置传入，但主流配置里字段基本一致。

#### `adata.X`

- 存放基因表达矩阵
- 训练时会转成 `torch.Tensor`
- 推理时 `get_prediction()` 也会把 `adata_ctrl.X` 转成 tensor

#### `adata.obsm`

最重要的是 FM embedding：

- 默认键名：`X_scGPT`
- 也可能是 `X_scGPT_human`

这是模型真正使用的“细胞表示”输入，而不是在训练时再现场跑 scGPT。

#### `adata.obs`

常见且关键的列有：

- `condition`：药物名/扰动名
- `dose_val`：剂量
- `cell_type`：细胞类型
- `SMILES`：药物 SMILES
- `split`：训练/测试/OOD 划分
- `control` 或 `neg_control`：是否为对照组
- `cov_drug_name` 或 `cov_drug_dose_name`：用于分组训练/评估
- `pc_cov` 对应的列，例如 `cell_type` 或 `type_donor`：用于寻找配对 control 组

#### `adata.uns`

最重要的是：

- `rank_genes_groups_cov`

这是一个字典，保存每个扰动组对应的 DEG 列表。训练中的 DE-focused loss 和评估中的 DE 指标都会依赖它。

### 1.4 数据是怎么被使用的

数据处理主逻辑在 `CRISP/data.py`。

#### 第一步：读取全量数据

`Dataset.__init__()` 会：

1. 读取 `adata.X`
2. 读取 `adata.obsm[FM_key]`
3. 读取 `adata.obs` 中的 perturbation、dose、cell type、SMILES、split 等列
4. 读取 `adata.uns[degs_key]`

#### 第二步：构造 paired control representation

这个项目一个关键设计是：不是直接把每个细胞自己的 control embedding 喂给模型，而是根据 `pc_cov + split` 找到匹配的 control 组，对 control 的 FM embedding 求均值，再作为 paired control embedding。

对应函数：

- `get_groups()`
- `get_paired_mean()`

这一步生成：

- `self.paired_cell_embeddings`

它是训练和推理时非常关键的输入。

#### 第三步：构造药物索引与剂量

`Dataset` 会根据 `condition` 列：

- 生成 `drugs_idx`
- 生成唯一药物列表
- 把药物名映射到 canonicalized SMILES

对应函数：

- `drug_to_idx()`
- `drug_names_to_once_canon_smiles()`

#### 第四步：构造负样本

训练中还有一类“同扰动、不同细胞类型”的负样本，用于对比学习。

对应逻辑：

- `sample_neg(...)`
- `self.neg_idx`

#### 第五步：切成训练/测试/OOD 子集

`Trainer.init_dataset()` 会把全量 `Dataset` 切成：

- `training`
- `test_treated`
- `test_control`
- `ood_treated`
- `ood_control`

具体是否有 OOD，取决于 `split_ood` 配置。

### 1.5 数据维度怎么看

这个项目的维度有“固定超参”和“由数据决定”两类。

#### 由数据决定的维度

- 基因维度：`adata.X.shape[1]`
- FM embedding 维度：`adata.obsm[FM_key].shape[1]`
- 药物 embedding 维度：`parquet` 中每行向量长度
- 细胞类型类别数：训练集里唯一 cell type 数量

#### 代码默认的重要超参维度

在 `CRISP/model.py` 的 `PertAE.set_hparams_()` 里可以看到：

- latent dimension：`128`
- doser width：`64`
- 还有 encoder/decoder width、depth、dropout 等

#### 当前仓库里能确认到的一些实际维度

通过真实推理测试，NIPS 示例的一次输出维度是：

- `pred_shape = (12507, 18211)`
- `lat_shape = (12507, 256)`
- `mu_shape = (12507, 128)`

这说明在那个示例中：

- 输入 control 细胞数是 `12507`
- 输出基因维度是 `18211`
- `mu` 的 latent 维度是 `128`
- `latent_treated` 是 `256`，因为它包含了拼接后的多块 latent

### 1.6 数据准备要求

`data/README.md` 里对训练前的数据要求写得很清楚：

1. 准备同时包含 perturbed / unperturbed 样本的 `h5ad`
2. 做 normalization 和 `log1p`
3. 准备 condition / cell type / 组合组列
4. 可选子集高变基因以节省显存
5. 为每个组合组准备 DEGs
6. 为每个样本准备 SMILES
7. 准备药物 embedding 文件
8. 为每个样本准备 scFM embedding

对推理来说要求更少：

1. 一份预处理好的 control 数据
2. 对应的 scFM embedding
3. 扰动条件（药物名索引或 SMILES + 药物 embedding）

## 2. 训练从哪个脚本开始？训练配置参数在哪里？

### 2.1 训练入口脚本

训练主入口是：

- `CRISP/train_script.py`

README 里的标准命令也是从这里开始：

```bash
python CRISP/train_script.py --config [path/to/config.yaml] --split split --seed 0 --savedir [path/to/save/folder]
```

### 2.2 命令行参数

`train_script.py` 支持的核心参数有：

- `--config`：配置文件路径
- `--split`：数据划分列名/取值入口
- `--seed`
- `--savedir`
- `--MMD`
- `--celltype_co`
- `--FM_key`
- `--drug_emb`
- `--data_path`

这意味着：yaml 是基础配置，命令行还可以再覆盖一层。

### 2.3 配置文件在哪里

主要配置文件有三类。

#### 训练模板配置

- `experiments/configs/nips.yaml`
- `experiments/configs/sci.yaml`

这两份是“模板/复现实验”的配置入口。

#### 实际运行后的配置快照

- `experiments/results/sciplex3_split_seed0/config.yaml`

这是一次真实运行时落盘后的最终配置，里面可以看到绝对路径版本的数据文件、药物 embedding 路径等。

#### 训练脚本输出配置

`train_script.py` 每次运行时都会把最终合并后的配置保存到：

- `{save_dir}/config.yaml`

这样你以后回看结果目录，就知道那次训练具体用了什么参数。

### 2.4 配置参数大类

#### `training`

控制训练循环：

- `checkpoint_freq`
- `num_epochs`
- `max_minutes`
- `save_dir`

#### `dataset`

控制数据读法：

- `perturbation_key`
- `pert_category`
- `dose_key`
- `celltype_key`
- `smiles_key`
- `adata_obj`
- `degs_key`
- `control_key`
- `split_key`
- `split_ood`
- `pc_cov`
- `FM_key`

#### `model`

控制模型外部输入和部分损失系数：

- `drug_emb`
- `mmd_co`
- `celltype_co`
- `seed`

### 2.5 训练流程在代码里怎么走

`train_script.py` 的主流程是：

1. 读取 yaml
2. 用命令行参数覆盖 yaml
3. 创建日志目录
4. 写 `log.txt`
5. 写最终 `config.yaml`
6. `exp = Trainer()`
7. `exp.init_dataset(...)`
8. `exp.init_drug_embedding(...)`
9. `exp.init_model(...)`
10. `exp.load_train()`
11. `exp.train(...)`

### 2.6 真正训练循环在哪里

在：

- `CRISP/trainer.py`

`Trainer.train()` 的核心流程是：

1. 遍历 epoch
2. 从 `loader_tr` 取 batch
3. 解包正样本和负样本
4. 调 `self.autoencoder.iter_update(...)`
5. 汇总各类 loss
6. 定期做 `evaluate(...)`
7. 在结束时保存模型和评估结果

### 2.7 训练输出会保存什么

输出目录由 `training.save_dir` 决定。

通常会出现：

- `log.txt`
- `config.yaml`
- `model.pt`
- `eval_stats.pkl`
- `eval_stats_all.pkl`
- `pred_mean.pkl`

当前仓库里已经看到：

- `experiments/results/sciplex3_split_seed0/log.txt`
- `experiments/results/sciplex3_split_seed0/config.yaml`

而 `log.txt` 里还能看到该实验至少已经跑到 `epoch 5`。

## 3. 推理的调用流程是什么？

### 3.1 最常见的推理入口

最直接的例子是：

- `predict_test.py`

这个脚本展示了完整推理流程：

1. 读 `h5ad`
2. 读药物 embedding parquet
3. 从数据中选 control 细胞
4. 构造 `Trainer`
5. `load_model(...)`
6. `get_prediction(...)`

### 3.2 推理主调用链

从用户调用角度，主链路是：

`Trainer.load_model()`  
-> `Trainer.get_prediction()`  
-> `compute_prediction_CRISP()`  
-> `PertAE.predict()`

### 3.3 `load_model()` 做了什么

`Trainer.load_model(model_path)` 在 `CRISP/trainer.py` 里：

1. `torch.load(...)` 读取 checkpoint
2. 用 checkpoint 里保存的 `init_args` 重新构造 `PertAE`
3. 恢复 `drug_embeddings.weight`
4. `load_state_dict(...)`

也就是说，checkpoint 里不只是参数，还带了模型初始化所需的结构信息。

### 3.4 `get_prediction()` 需要什么输入

`Trainer.get_prediction()` 的核心输入是：

- `adata_ctrl`
- `dose`
- `FM_emb`

然后药物信息有两种给法：

#### 方式 A：给训练时见过的药物

- `drug_name`
- `ref_drug_dict`

这里 `ref_drug_dict` 必须和训练时的药物索引体系一致。

#### 方式 B：给新的药物/任意药物的化学表示

- `smile`
- `smile_df`

这里 `smile_df` 是一个以 SMILES 为索引的 embedding 表。

### 3.5 `get_prediction()` 内部做了什么

在 `CRISP/trainer.py` 里，它会：

1. 把 `adata_ctrl.obsm[FM_emb]` 转成 `cell_embs`
2. 把 `adata_ctrl.X` 转成 `genes`
3. 根据 `drug_name/ref_drug_dict` 或 `smile/smile_df` 构造药物输入
4. 调 `compute_prediction_CRISP(...)`
5. 返回：
   - `adata_pred`
   - `adata_lat`
   - `adata_mu`

### 3.6 `compute_prediction_CRISP()` 做了什么

在 `CRISP/eval.py` 里，这个函数本身很薄，只是统一调用：

- `autoencoder.predict(...)`

然后把结果 `detach()`

返回：

- `gene_pred`
- `latent_treated`
- `mu`

### 3.7 `PertAE.predict()` 做了什么

在 `CRISP/model.py` 中，核心推理逻辑是：

1. 用 `encoder_FM` 把 paired FM embedding 编码成 latent 分布
2. 重参数化得到 base latent
3. 计算药物 latent
4. 拼接各类 latent
5. 用 decoder 生成基因表达预测

### 3.8 推理输出是什么

默认 `return_adata=True`，返回三个 `AnnData`：

- `adata_pred`：预测表达矩阵
- `adata_lat`：扰动后的 latent
- `adata_mu`：control 编码出的 latent 均值

### 3.9 推理相关的现成示例在哪里

- `predict_test.py`
- `tutorials/zeroshot_prediction.ipynb`
- `experiments/zeroshot_predictions/cross_tissue_prediction.ipynb`
- `tutorials/drug_screening/gsea_proc.py`

其中：

- `zeroshot_prediction.ipynb` 更偏教程
- `cross_tissue_prediction.ipynb` 更偏跨数据集实验
- `gsea_proc.py` 是批量药物预测后做通路分析

## 4. 实验都包括哪些？

### 4.1 训练复现实验

主目录：

- `experiments/`

关键文件：

- `experiments/train.sh`
- `experiments/configs/nips.yaml`
- `experiments/configs/sci.yaml`

`train.sh` 是一个 Slurm 风格脚本，会循环：

- 多个 `seed`
- 多个 `split`
- 多个 `MMD`

然后调用 `CRISP/train_script.py`

### 4.2 零样本预测实验

主要在：

- `tutorials/zeroshot_prediction.ipynb`

这个实验展示：

- 加载已训练模型
- 选取 control 细胞
- 指定药物/剂量
- 直接做 perturbation prediction

### 4.3 跨组织/跨数据集预测实验

主要在：

- `experiments/zeroshot_predictions/cross_tissue_prediction.ipynb`

这个 notebook 展示对多个数据集的 control 样本进行预测，例如：

- PC9
- SciPlex
- NIPS
- PBMC-bench

### 4.4 药物筛选 / GSEA 实验

主要在：

- `tutorials/drug_screening/gsea_proc.py`
- `tutorials/drug_screening/gsea_evaluation.ipynb`

这里的思路是：

1. 对大量药物做预测
2. 对预测结果与真实结果做 GSEA 或相关分析

### 4.5 数据预处理实验/文档

主要在：

- `data/nips_data.ipynb`
- `data/sciplex_dataprocess.ipynb`
- `data/README.md`

这些内容负责说明：

- 数据如何从原始格式加工成 `h5ad`
- split 如何构造
- DEG 怎么生成
- foundation model embedding 怎么加入

### 4.6 仓库中当前可见的已跑结果

当前根目录下明确可见的一份结果目录是：

- `experiments/results/sciplex3_split_seed0/`

里面当前能看到：

- `config.yaml`
- `log.txt`

从 `log.txt` 可以确认：

- SciPlex3 数据被正常读取
- 训练已经至少跑到了 `epoch 5`

## 5. 参数文件有哪些？分别怎么配置？

### 5.1 模板配置文件

#### `experiments/configs/nips.yaml`

面向 NIPS 数据集，关键特点：

- `pert_category: cov_drug_name`
- `control_key: neg_control`
- `pc_cov: type_donor`
- `FM_key: X_scGPT`
- 药物 embedding：`rdkit2D_embedding_lincs_nips.parquet`

#### `experiments/configs/sci.yaml`

面向 SciPlex3，关键特点：

- `pert_category: cov_drug_dose_name`
- `control_key: control`
- `pc_cov: cell_type`
- `FM_key: X_scGPT`
- 药物 embedding：`embeddings_lincs_sciplex3.parquet`

### 5.2 训练运行时落盘配置

例如：

- `experiments/results/sciplex3_split_seed0/config.yaml`

这是最值得参考的一份配置，因为它不是模板，而是真实跑过的最终参数版本。

### 5.3 脚本参数和 yaml 的关系

训练时的优先级可以理解为：

1. 先读 yaml
2. 再用命令行参数覆盖 yaml
3. 再把最终合并结果写回输出目录

其中最常见的覆盖项有：

- `split_key`
- `save_dir`
- `seed`
- `mmd_co`
- `celltype_co`
- `FM_key`
- `drug_emb`
- `adata_obj`

### 5.4 还有哪些“隐式参数”

除了 yaml 和 CLI 参数，这个项目还有一批直接写在模型代码里的默认超参数，位于：

- `CRISP/model.py`

例如：

- `lat_dim`
- `encoder_width`
- `encoder_depth`
- `decoder_width`
- `decoder_depth`
- `dropout`
- `lr`
- `wd`

如果你准备改模型结构，这部分比 yaml 更关键。

## 6. 哪些是主要模型文件？调用的预训练模型有哪些？在哪里？

### 6.1 主要模型文件

最核心的几个文件如下。

#### `CRISP/model.py`

这是主模型文件，定义了：

- `MLP`
- `PertAE`

里面包含：

- encoder
- decoder
- drug embedding encoder
- doser
- 可选 covariate embedding
- cell type predictor
- `predict()`
- `iter_update()`

#### `CRISP/losses.py`

定义损失函数，例如：

- `AFMSELoss`
- `MMDloss`
- `loss_adapt`

#### `CRISP/data.py`

定义训练数据读取与组织方式：

- `Dataset`
- `SubDataset`
- `custom_collate`

#### `CRISP/trainer.py`

定义训练器和对外 API：

- `init_dataset`
- `init_drug_embedding`
- `init_model`
- `load_model`
- `get_prediction`
- `train`

#### `CRISP/eval.py`

定义：

- `compute_prediction_CRISP`
- `evaluate`
- 一系列指标计算逻辑

#### `CRISP/embedding.py`

负责把外部准备好的药物 embedding 文件读成 `torch.nn.Embedding`

#### `CRISP/utils.py`

负责：

- 读配置
- 负样本采样
- SMILES canonicalization
- 以及一些预处理辅助函数

### 6.2 调用的“预训练模型”到底有哪些

这个项目有两类“外部知识来源”。

#### 第一类：单细胞 foundation model embedding

例如：

- `scGPT`

注意：训练主流程里**不会现场跑 scGPT**，而是假定你已经提前把 embedding 算好，放在：

- `adata.obsm['X_scGPT']`

对应辅助代码在：

- `CRISP/scFM.py`

所以更准确地说，它依赖的是“预计算好的 scGPT embedding”，不是在训练时端到端微调 scGPT。

#### 第二类：药物化学 embedding

例如：

- RDKit 2D embedding

同样地，训练主流程也不是现场调用 RDKit 算 embedding，而是直接读取 parquet 文件。

对应代码：

- `CRISP/embedding.py`

也就是说，这里依赖的是“预计算好的药物 embedding 表”。

### 6.3 这些外部特征在哪里接入模型

#### scFM embedding 的接入位置

来源：

- `adata.obsm[FM_key]`

接入位置：

- `Dataset.FM_emb`
- `self.paired_cell_embeddings`
- `PertAE.encoder_FM`

#### 药物 embedding 的接入位置

来源：

- `model.drug_emb` 指向的 parquet

接入位置：

- `Trainer.init_drug_embedding()`
- `get_chemical_representation()`
- `PertAE.drug_embeddings`
- `PertAE.drug_embedding_encoder`

### 6.4 预训练权重在哪里

这个仓库里已经出现过的一个真实模型权重路径是：

- `/home/u2023312303/nature子刊/刘耀泽实验/CRISP-PRO/CRISP_assets/CRISP_data/CRISP_data-20260422T044646Z-3-001/CRISP_data/model_weights/nips_split_model.pt`

而训练自己产出的权重一般保存为：

- `{save_dir}/model.pt`

### 6.5 需要特别注意的代码点

#### 1. 评估里有硬编码 `.to('cuda')`

`CRISP/eval.py` 里有若干地方直接写了 `.to('cuda')`，这意味着：

- 没有 GPU 的环境会更脆弱
- 如果以后你想改成更通用的 device 管理，这里是重点排查对象

#### 2. 项目里有两套近似源码

- 根目录 `CRISP/`
- 嵌套目录 `CRISP_assets/CRISP_data/CRISP-PRO-main/`

改代码时一定要确认你改的是根目录这套。

#### 3. foundation model 不是端到端训练的一部分

这个项目的训练重点是：

- 用预计算细胞 embedding 做 encoder 输入
- 用预计算药物 embedding 做扰动表示

所以如果你要改“上游预训练模型”，大概率不是改 `Trainer.train()`，而是改数据准备链路。

## 7. 建议你开始修改前优先读哪些文件

如果你要进入代码修改阶段，建议按这个顺序读：

1. `README.md`
2. `data/README.md`
3. `CRISP/train_script.py`
4. `CRISP/trainer.py`
5. `CRISP/data.py`
6. `CRISP/model.py`
7. `CRISP/eval.py`
8. `experiments/configs/sci.yaml`
9. `experiments/configs/nips.yaml`
10. `predict_test.py`

如果你只准备改：

- 数据接口：重点读 `CRISP/data.py`
- 模型结构：重点读 `CRISP/model.py`
- 训练策略：重点读 `CRISP/trainer.py` 和 `CRISP/losses.py`
- 推理 API：重点读 `CRISP/trainer.py` 的 `load_model()` / `get_prediction()`
- 实验配置：重点读 `experiments/configs/*.yaml` 和结果目录下的 `config.yaml`

## 8. 一句话总结

CRISP-PRO 当前的工程结构可以理解为：

- 用预处理好的 `h5ad` 提供基因表达、细胞元信息和 scFM embedding
- 用预计算好的药物 embedding parquet 提供药物表示
- 用 `Trainer` 组织数据、模型、训练和推理
- 用 `PertAE` 把 control 细胞表示和药物扰动表示融合，预测扰动后的基因表达
- 用 `experiments/` 和 `tutorials/` 组织训练复现、零样本预测、跨数据集预测和药物筛选实验

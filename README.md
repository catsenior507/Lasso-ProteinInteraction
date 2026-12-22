# LPI-A 与 LPI-B 两版（`lpiA` / `lpiB`）及 advlasso

- **LPI-B（`lpiB`，LPI-Lasso）**：以 ESM-2 和 LassoESM 编码序列，经双线性注意力网络（BAN）融合后回归 AutoDock Vina 对接分数。
- **LPI-A（`lpiA`，PRP49）**：独立的实验包，支持分类、回归、交叉验证与结果评估；配置、数据列和检查点格式与 `lpiB` 不通用。
- **advlasso**：AutoDock Vina 的 Lasso 肽 PDBQT 处理与对接工具。

两版为并列实现：`lpiA` 为 PRP49 的相互作用预测与候选筛选流水线（原 `prp49` 目录），`lpiB` 为 LPI-Lasso 结合能回归基线。

**注意：** `lpiB` 的 `energy` 是计算得到的 Vina 对接分数，不是实验测定的结合自由能或亲和力。`lpiA` 的标签含义取决于所用数据集与任务。

## 仓库结构

下面列出 Git 跟踪的主要代码和数据，以及运行时需要另行准备的本地资源。不在 Git 中的辅助脚本不属于公开运行入口。

```text
.
├── lpiB/                    # LPI-Lasso 回归基线
│   ├── train.py             # 训练与验证
│   ├── pred.py              # 推理与测试指标
│   ├── lpiLasso.py          # LPILasso 模型定义
│   ├── dataset.py           # CSV 数据集、分词与批处理
│   └── ban.py               # BAN 实现
├── lpiA/                   # 配置驱动的独立实验包（PRP49，原 prp49）
├── advlasso/                # PDBQT 处理及对接工具
├── data/                    # Git 跟踪的 train.csv、test.csv、pairs.csv
├── LassoESM/                # 本地预训练编码器，不随克隆提供
├── model_weight/            # 本地 LPI-Lasso 检查点，不随克隆提供
└── README.md
```

## 安装

```bash
git clone https://github.com/LioXue/Lasso-ProteinInteraction.git
cd Lasso-ProteinInteraction
python -m pip install torch transformers pandas numpy
```

以下 Python 命令均默认从**仓库根目录**执行。建议使用独立虚拟环境，并使用同一个解释器安装依赖和运行模块。PyTorch 请根据 CPU/CUDA 环境按[官方安装说明](https://pytorch.org/get-started/locally/)选择版本。仓库没有依赖锁文件；复现实验时请记录实际 Python、PyTorch、Transformers 与数据版本。

`lpiB` 的默认资源：

| 资源 | 获取或放置方式 |
|---|---|
| 蛋白编码器 | `facebook/esm2_t6_8M_UR50D`，由 Transformers 下载或从已有 Hugging Face 缓存加载。 |
| Lasso 肽编码器 | 将完整的 LassoESM 模型文件放在根目录的 `LassoESM/`，包括模型配置与权重。仅克隆仓库不会得到它。 |
| 已训练检查点 | 推理默认读取 `model_weight/lpiLasso1.pth`；可从[项目权重页面](https://huggingface.co/LioXue/lpi/tree/main)获取匹配的权重，或通过 `--weights` 指定已有检查点。 |

编码器和检查点单个文件可达数 GB，不建议将它们直接提交到 Git。`lpiA` 还需要 PyYAML、scikit-learn 和 SciPy；Vina 和 MGLTools 仅用于 `advlasso`，运行 `lpiB` 不需要安装它们。

## LPI-B：LPI-Lasso（`lpiB`）

### 模型结构

```mermaid
flowchart LR
    P["Protein sequence"] --> E["ESM2 t6 8M<br/>320-d residue features"]
    L["Lasso sequence"] --> LS["LassoESM<br/>1280-d residue features"]
    E --> F1["Remove special tokens<br/>retain amino-acid tokens"]
    LS --> F2["Remove special tokens<br/>retain amino-acid tokens"]
    F1 --> BAN["BAN bilinear attention<br/>h_dim=256, h_out=3, k=2"]
    F2 --> BAN
    BAN --> FUSED["Fused representation<br/>256-d"]
    FUSED --> MLP["MLP regression head<br/>256 → 512 → 128 → 1"]
    MLP --> OUT["Predicted AutoDock Vina score"]
```

模型实现位于 [lpiLasso.py](lpiB/lpiLasso.py)，BAN 位于 [ban.py](lpiB/ban.py)。

| 组件 | 实现 |
|---|---|
| 蛋白质编码器 | ESM2 `facebook/esm2_t6_8M_UR50D`，320 维残基特征，参与微调 |
| Lasso 肽编码器 | LassoESM，1,280 维残基特征；其参数默认冻结，仅最后一个编码器层参与训练 |
| 输入长度 | 蛋白序列最多 512 tokens；Lasso 序列最多 128 tokens |
| 特殊 token | 保留 `input_ids >= 4` 的氨基酸 token，去掉 `<CLS>`、`<EOS>`、`<PAD>`，再按 batch 补齐 |
| 融合层 | BAN：`h_dim=256`、`h_out=3`、`k=2`、`ban_dropout=0.3`；输入经 FCNet 投影到 512 维后计算低秩双线性注意力 |
| 融合输出 | 多注意力头汇总并经 BatchNorm 后得到 256 维向量 |
| 回归头 | `Linear(256, 512) → ReLU → Dropout(0.4) → Linear(512, 128) → ReLU → Dropout(0.4) → Linear(128, 1)` |
| 输出 | 一个标量，对应 AutoDock Vina 对接得分（kcal/mol） |

实现说明：

- 当前前向传播调用 BAN 时没有传入 `softmax=True`，注意力图不经过 softmax。
- 模型只使用序列信息，不使用蛋白质结构、结合口袋、配体三维结构或文件名等额外特征。
- `ban.py` 中的 BAN 层基于原 BAN 方法及 MultiPPIMI 中的实现改写。

### 数据格式

CSV 需要包含以下列：

| 列名 | 说明 |
|---|---|
| `protein seq` | 蛋白质氨基酸序列 |
| `lasso seq` | Lasso 肽氨基酸序列 |
| `energy` | AutoDock Vina 对接得分，单位 kcal/mol；预测时可不提供 |
| `filename` | 原始结构/对接结果文件名，可选 |

仓库中的文件：

| 文件 | 行数 | 说明 |
|---|---:|---|
| [data/train.csv](data/train.csv) | 243 | 训练与验证；训练脚本内部按 80/20 随机划分 |
| [data/test.csv](data/test.csv) | 24 | 测试与指标计算 |
| [data/pairs.csv](data/pairs.csv) | 1,152 | 32 条蛋白序列 × 36 条 Lasso 序列的全部配对 |

当前数据有以下需要在使用时注意的特点：

- `energy` 是 AutoDock Vina 对接结合能得分，不是实验测定的结合自由能或结合亲和力。
- `data/train.csv` 共 243 条，但只有 236 个不同的 `(protein seq, lasso seq)` 序列对，存在 7 组重复序列对。
- `data/test.csv` 共 24 条，测试集的 23 条蛋白序列和 19 条 Lasso 序列也都在训练集中出现过，因此不是冷启动划分。
- `data/pairs.csv` 包含训练数据中出现过的配对。用于独立筛选时，应先排除训练集中出现过的序列对。

### 训练

训练入口为 [train.py](lpiB/train.py)，它导入 [lpiLasso.py](lpiB/lpiLasso.py) 和 [dataset.py](lpiB/dataset.py)。

| 配置项 | 设置 |
|---|---|
| 标签文件 | `data/train.csv`；脚本中该路径为硬编码 |
| 训练/验证划分 | 80/20 行级随机划分，随机种子 42 |
| 优化器 | Adam |
| 学习率 | 8e-5 |
| 学习率调度 | `CosineAnnealingWarmRestarts(T_0=20, T_mult=2, eta_min=5e-7)` |
| 损失函数 | 均方误差（MSE） |
| batch size | 32 |
| 最大 epoch | 500 |
| 梯度裁剪 | 全局范数 1.0 |
| Dropout | MLP 0.4；BAN 0.3 |
| 早停 | 连续 100 个 epoch 未出现 `R² > best_R² − 0.05` 时停止 |
| 检查点保存 | 按验证集 R² 保留 Top-3（`lpiLasso1..3.pth`）；另保存 `TrainLoss × ValLoss` 最小对应的 `lpiLassoLoss.pth` |

```bash
# 新克隆需要先创建权重输出目录；目录已存在时跳过 mkdir。
mkdir model_weight
python -m lpiB.train --device auto
```

`auto` 优先使用 CUDA，不可用时回退到 CPU；也可指定 `--device cpu`、`--device cuda` 或 `--device cuda:0`。训练从仓库根目录读取 `data/train.csv` 和 `LassoESM/`，不会读取测试 CSV。当前训练入口没有输入路径和输出路径参数，也不会自动创建输出目录；训练结束时会写入 `model_weight/`，**同名检查点会被覆盖**。

### 推理

推理入口为 [pred.py](lpiB/pred.py)。请显式提供 `--csv` 和 `--output`；默认读取 `model_weight/lpiLasso1.pth` 和 `LassoESM/`，可以分别用 `--weights` 和 `--lassoesm-path` 覆盖。默认模型结构参数为 `h_dim=256`、`n_heads=3`、`k=2`。

| 模式 | 输出列 | 行为 |
|---|---|---|
| `--mode predict` | `predicted_energy` | 对输入配对执行预测 |
| `--mode test` | `pred_energy` | 执行预测，并在存在 `energy` 列时打印 MSE、RMSE、MAE、R² 等指标 |

```bash
# 新克隆需要先创建输出目录；目录已存在时跳过 mkdir。
mkdir outputs

# 先用仓库自带的测试 CSV 验证权重能加载并输出指标。
python -m lpiB.pred --mode test --csv data/test.csv --output outputs/test_predictions.csv --weights model_weight/lpiLasso1.pth --device auto

# 对已有配对表做推理。
python -m lpiB.pred --mode predict --csv data/pairs.csv --output outputs/pairs_predictions.csv --weights model_weight/lpiLasso1.pth --device auto
```

若检查点对应不同的结构参数，需要通过 `--h-dim`、`--n-heads`、`--k` 显式覆盖。权重会先加载到 CPU，再迁移到指定设备；同一份权重可用于 CPU 或 CUDA 推理。CPU 推理可用，但计算量较大。

## advlasso

### 原理

AutoDock Vina 使用的配体 PDBQT 通常通过可旋转键树描述构象自由度。对于 Lasso 肽，这会将其骨架部分当作柔性的可旋转链，容易在构象搜索中破坏套索拓扑。

`advlasso` 不修改 Vina 源码，而是在 PDBQT 生成后重写其原子分支拓扑：

- 通过主链原子与环区域 Cα 原子的距离识别穿过大环的 plug 残基；
- 将 N 端至 plug 的主链原子放入 `ROOT`，使其在 Vina 中保持刚性；
- 将 C 端尾部主链和氨基酸侧链保留为可旋转的 `BRANCH`；
- 保留原 Vina 的受体准备、结合盒生成和打分流程。

相关实现：[advlasso/translasso.py](advlasso/translasso.py)、[advlasso/TailBackbone.py](advlasso/TailBackbone.py)、[advlasso/amino_acid_sidechain.py](advlasso/amino_acid_sidechain.py)。

### 单对对接

[advlasso/advlassoQ.py](advlasso/advlassoQ.py) 封装了受体准备、配体准备、Lasso PDBQT 转换、Vina 配置生成和 Vina 调用。脚本默认使用 Windows 路径，在其他环境中应显式传入 MGLTools、Vina 和脚本路径。

```powershell
# 在仓库根目录执行
$env:PYTHONPATH = "."

python advlasso\advlassoQ.py `
  --rp C:\path\to\receptor.pdb `
  --wd C:\path\to\workdir `
  --lp lasso.pdb `
  --o C:\path\to\workdir\complex.pdbqt `
  --compute `
  --mgltools-python "C:\Program Files (x86)\MGLTools-1.5.7\python.exe" `
  --prepare-receptor "C:\Program Files (x86)\MGLTools-1.5.7\Lib\site-packages\AutoDockTools\Utilities24\prepare_receptor4.py" `
  --prepare-ligand "C:\Program Files (x86)\MGLTools-1.5.7\Lib\site-packages\AutoDockTools\Utilities24\prepare_ligand4.py" `
  --vina C:\path\to\vina.exe `
  --seed 42
```

常用参数：

- `--wd`：工作目录；`--lp` 是相对于工作目录的配体文件名；
- `--compute`：根据受体自动计算对接盒；
- 不使用 `--compute` 时，通过 `--x/--y/--z` 和 `--size-x/--size-y/--size-z` 手动指定对接盒；
- `--notlock`：关闭 Lasso 主链锁定，用于对照；
- `--exhaustiveness`、`--num-modes`、`--energy-range`：传递给 Vina 的搜索参数；
- `--seed`：写入 Vina 配置文件的随机种子，必须为正整数；不指定时配置中不写 `seed`，Vina 将使用默认随机行为。

如果出现 `ModuleNotFoundError: No module named 'advlasso'`，请确保仓库根目录位于 `PYTHONPATH`（上面的示例已设置）。也可单独运行 PDBQT 转换：

```bash
python -m advlasso.translasso default.pdbqt lasso_friendly.pdbqt
```

[advlasso/advlassoF.py](advlasso/advlassoF.py)、[advlasso/advlassoH.py](advlasso/advlassoH.py)、[advlasso/advlassoJ.py](advlasso/advlassoJ.py) 提供批量对接封装。它们的默认 `--script` 路径和工具路径也带有 Windows 本机路径假设，使用前应检查并覆盖相关参数。批量脚本的 `--seed` 同时用于 Python 的随机抽样，并会作为 `--seed` 传给 `advlassoQ.py`。

### 随机种子与可复现性

- `advlassoQ.py --seed N` 会向生成的 Vina 配置文件写入 `seed = N`；不指定时不会写入 seed，Vina 使用默认随机行为。
- 批量脚本的 `--seed` 同时固定 Python 随机抽样（`random.seed`）和每个 Vina 子任务的种子；不指定时两者都保持随机。
- 种子只影响之后的运行，不能使此前已经生成的对接结果变得可复现。此外，相同种子也不保证在不同 Vina 版本、不同 CPU 数量或不同对接参数下得到逐位相同的结果。严格复现应同时固定工具版本、CPU 设置、全部 Vina 参数和种子。

### 依赖与限制

- AutoDock Vina 和 MGLTools 需要单独安装；仓库不包含这两个工具。
- 脚本默认路径对应 Windows 下的 MGLTools 1.5.7 和 Vina 1.2.7，其他系统需要修改参数。
- 该工具将套索环区域近似为刚性，只保留 C 端尾部与侧链的旋转自由度，因此不能描述环区柔性、受体诱导契合和溶剂重排。
- 如不显式指定 `--seed`，批量抽样与 Vina 搜索均保留随机性。需要严格复现时，应显式设置种子并固定 Vina 版本、全部对接参数和运行环境。

## 第三方组件与许可

- **双线性注意力（BAN）层声明**：[lpiB/ban.py](lpiB/ban.py) 与 [lpiA/ban.py](lpiA/ban.py) 中的 BAN 层改编自开源的 BAN 方法及 MultiPPIMI 项目公开实现，相关著作权归原作者与原项目所有；本项目仅作应用，不主张该部分著作权。
- ESM2、LassoESM、AutoDock Vina 和 MGLTools 均属于第三方组件，遵循各自的上游许可。
- `ban.py` 改编自 MultiPPIMI 中的 BAN 实现，使用或再分发时应遵循原始 BAN 与 MultiPPIMI 的许可要求。
- 本仓库当前没有显式的 `LICENSE` 文件；在公开复用或再发布前，应明确选择并添加许可证。
- 本代码仅用于计算研究，不构成医疗、临床或药物开发建议。

## LPI-A 预测与筛选流水线（`lpiA`，PRP49）

`lpiA/` 是 PRP49 项目的 Python 包（原 `prp49` 目录）。它与 **LPI-Lasso** 共用同一双编码器 + 双线性注意力设计
（ESM-2 编码蛋白、LassoESM 编码 Lasso 肽），但输出为**相互作用概率（分类）与亲和力（回归）**，
并补齐了分组交叉验证、全矩阵扫描与候选排序模块。

### 模块

| 文件 | 说明 |
|---|---|
| `config.py` | YAML 配置加载 |
| `data.py` | 数据加载（配对样本、对齐标注、消融集） |
| `model.py` | `InteractionPredictor`：ESM-2 + LassoESM + BAN 融合；可选双头与拓扑通道 |
| `ban.py` | 双线性注意力层实现 |
| `losses.py` | 二元交叉熵（含 PU 加权）+ 注意力对齐损失 |
| `train.py` | 交叉验证训练、早停、检查点 |
| `eval.py` | 留出集评估、消融与基线 |
| `calibrate.py` | 概率校准与决策阈值选择 |
| `scan.py` | 肽 × 靶点全矩阵打分 |
| `candidates.py` | 候选排序：结合分、排序分、Lasso 判分与对接分的加权融合 |
| `ckpt.py` | 检查点保存与断点续训 |
| `lasso_id.py` | Lasso 肽判别层 |
| `pretrain_contrastive.py` | 肽编码器对比预训练 |
| `train_mtl.py` | 多任务训练（跨域辅助任务） |
| `train_pair.py` | 成对排序训练 |
| `train_reg_bound.py` | RMSE 约束的亲和力回归 |
| `train_targetrank.py` | 靶点内配对排序损失 |
| `retrospective.py` | 回顾性验证 |
| `eval_crossdomain.py` | 跨域泛化检验 |
| `targetrank_baseline.py` | 靶点分组基线评估 |

### 用法

以下是入口示例，不是开箱即用的实验命令：仓库没有随附 PRP49 的 YAML 配置、实验输入或检查点。运行前请准备相应文件；建议传入绝对路径，或从仓库根目录运行并核对配置内的相对路径。`lpiB` 的 `.pth` 权重不能直接作为 `lpiA` 检查点。

```bash
# 交叉验证训练
python -m lpiA.train --config config.yaml --device cuda

# 肽 × 靶点矩阵扫描
python -m lpiA.scan --config config.yaml --ckpt run/checkpoints/fold0_best.pt \
    --peptides peptides.csv --targets targets.fasta

# 候选排序
python -m lpiA.candidates --config config.yaml \
    --peptides peptides.csv --targets targets.fasta \
    --cls_ckpt run/checkpoints/fold0_best.pt --out candidates.csv

# 评估与 Lasso 肽判别
python -m lpiA.eval --config config.yaml --ckpt run/checkpoints/fold0_best.pt
python -m lpiA.lasso_id -i seqs.csv -o lasso_probs.csv --checkpoint lasso_cls.pt
```

> **数据与检查点提示**：`lpiA` 的配对表使用 `prot_seq` / `pep_seq`，分类需要 `label`，回归使用配置指定的数值列（默认 `energy`）。仓库自带的 CSV 使用 `protein seq` / `lasso seq`，且对接分数不能当作二元标签。[通用评估加载器](lpiA/eval.py) 同时支持训练保存的封装检查点（`foldN_best.pt`）、续训用的 partial 检查点以及裸 `state_dict`；格式差异由 `ckpt.load_state` / `ckpt.load_model_state` 统一处理。

### 交叉验证与评估约定

- `python -m lpiA.train` 的早停和最佳轮选择使用从训练折中切出的 inner validation（`cfg.train.inner_val_frac`，默认 0.1；设为 0 时回退为用测试折早停，并打印警告）；测试折只在最后评估一次。
- `cv_summary.json` 的每个 fold 记录 `fold`、`n_test` 与 `early_stop` 来源；`--fold N` 时 `overall_*` 只统计该折真正预测过的行，并带 `single_fold` / `overall_scope`。
- `energy + dual_head` 模式下指标由 affinity head 计算；`eval.py` 读取 `data.energy_col` 指定的数值标签列。

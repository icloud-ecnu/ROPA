# TinyLlama 四组小规模真实数据流程

这是 **5 个独立入口：1 个准备脚本 + 4 个训练脚本**，不是一次自动运行所有实验。
下载真实英文 C4，使用真实 TinyLlama-1.1B 架构和 tokenizer。默认每组只训练
5 步，序列长度 256，每卡 batch size 1。用于检查环境、数据、扩展、训练、保存流程，
不是论文复现，也不是收敛结果或方法优劣验证。

## 0. 文件放在哪里

将更新包解压到 **GitHub 项目根目录**，保留目录结构，不要把全部文件堆进 `scripts/`。

```text
ROPA/
├── ropa/demo.py                 # 共用流程实现
├── ropa/prepare_c4.py           # C4 下载和文本转换
├── ropa/data.py                 # 配套训练数据解析
├── requirements-data.txt
└── scripts/demo/
    ├── 00_prepare.sh            # 配置环境、下载配置/tokenizer 和 C4
    ├── 01_source_scratch.sh     # 1.1B 从头训练
    ├── 02_zero_padding_continue.sh
    ├── 03_ropa_continue.sh
    ├── 04_target_scratch.sh     # 目标模型从头训练
    ├── common.bash              # 共用环境激活，不单独执行
    └── README.md
```

不需要给 `.sh` 加执行权限，以下命令都用 `bash` 调用。
`ropa/train.py`、`ropa/expand.py` 等现有项目文件仍然需要保留。

## 1. 服务器条件

- Linux；已安装 Conda、Git 和 NVIDIA 驱动。脚本创建 Conda 环境，但不安装 Conda 本身。
- 可访问 Conda、PyPI、PyTorch 和 Hugging Face。下载失败会停止，不会改用人工数据。
- 两张或三张空闲、支持 BF16 的 GPU；默认短测每张至少 20 GiB 可用显存。
  这是检查阈值，不是所有硬件/软件组合均不会 OOM 的保证。
- 建议两卡准备至少 64 GiB 可用 CPU 内存，三卡至少 96 GiB；扩展和随机初始化会占用 CPU 内存。
- 保留四组模型、两个扩展初始化模型和依赖时，建议至少 100 GiB 空闲磁盘。
  少量训练步不会减少模型文件大小。
- 安装 PyTorch 2.6.0/CUDA 12.4 wheel；服务器驱动需兼容。无需自己编译 CUDA 或 FlashAttention。

**“2 倍”的含义：**沿用项目的宽度扩展规则，Q/K 头维度从 64 扩到 128，
hidden size 从 2048 到 4096，FFN intermediate size 从 5632 到 11264，
层数和头数不变。目标约 4.1B，**不是 2.2B**。实际参数量在扩展的 `expansion.json` 中记录。

## 2. 克隆与准备（只需要一次）

```bash
git clone https://github.com/icloud-ecnu/ROPA.git
cd ROPA
bash scripts/demo/00_prepare.sh
```

默认创建 `ropa-demo` 环境，并下载 256 篇 C4 文档。无需手动激活环境。
只下载公开 TinyLlama 的配置和 tokenizer，**不下载其预训练权重**，因为第一组要求从头训练。
模型与数据下载版本会记录在本地文件中。

如果提示环境已存在，确认允许在其中安装依赖后执行：

```bash
REUSE_ENV=1 bash scripts/demo/00_prepare.sh
```

找不到 Conda 时可以指定：

```bash
CONDA_EXE=/你的路径/miniconda3/bin/conda bash scripts/demo/00_prepare.sh
```

准备阶段不训练、不使用 GPU。遵守 TinyLlama 与 C4 的使用条款，不要上传数据、模型或访问令牌。

## 3. 选择 GPU，然后依次运行四组

先查看空闲 GPU：

```bash
nvidia-smi
export GPUS=0,1
```

`GPUS` 使用 `nvidia-smi` 的编号。三卡可以改为 `export GPUS=0,1,5`，但必须确认这些卡空闲。
不要照抄编号去占用别人的卡。脚本不会终止任何其他用户进程；若检测到显存已占用超过 1 GiB，会停止。
四组尽量使用相同卡数；改变卡数会改变全局 batch size。

**第一组：随机初始化 TinyLlama-1.1B，并从头训练。**

```bash
bash scripts/demo/01_source_scratch.sh
```

等待 `SUCCESS`。源 checkpoint 位于 `runs/four-way-demo/source-train/final/`。
这里只训练 5 步，确实执行了反向传播和参数更新，但不能称为充分预训练的模型。

**第二组：从第一组 checkpoint 做 Zero-Padding 扩展，再继续训练。**

```bash
bash scripts/demo/02_zero_padding_continue.sh
```

**第三组：从同一份第一组 checkpoint 做 ROPA 扩展，再继续训练。**

```bash
bash scripts/demo/03_ropa_continue.sh
```

这两组互不接续，也不会修改源 checkpoint。ROPA 使用当前局部子集 DP；
2 倍配置采用 `L=8, alpha=0, r=1`，不是历史启发式版本。

**第四组：随机初始化目标架构，从头训练。**

```bash
bash scripts/demo/04_target_scratch.sh
```

第四组只依赖准备步骤，不加载第一、二、三组的权重；也可以在准备后直接运行。
默认四组都用相同 C4 文本，且每组均为 5 个优化器更新步骤。

## 4. 常用调整

在运行任何脚本前统一设置（所有步骤都使用同一终端，或在新终端重新设置）：

```bash
export ENV_NAME=ropa-demo
export DEMO_DIR="$PWD/runs/four-way-test2"
export DOCUMENTS=128
export GPUS=0,1
export STEPS=3
export SEQ_LENGTH=256
export SEED=1234
REUSE_ENV=1 bash scripts/demo/00_prepare.sh
# 然后运行 01、02、03、04。
```

`DOCUMENTS` 只控制准备步骤；训练数据不足时会循环读取。
`DEMO_DIR` 更换后需要重新运行准备步骤。已有输出不会被覆盖；失败的目录也不会自动删除。
改变数据预算、重新训练或重试失败阶段时，建议新建 `DEMO_DIR`。

已有训练好的、本地 HF 格式 TinyLlama-1.1B checkpoint 时，可跳过第一组：

```bash
export SOURCE_CHECKPOINT=/绝对路径/训练好的TinyLlama1.1B
bash scripts/demo/02_zero_padding_continue.sh
bash scripts/demo/03_ropa_continue.sh
```

仍需先运行准备步骤。外部 checkpoint 必须使用相同 TinyLlama 架构和 tokenizer/词表；
包含 `config.json`、`model.safetensors` 或完整的 safetensors 分片。
两组应保持同一个 `SOURCE_CHECKPOINT`。不要指向仅有配置或尚未保存完成的文件夹。

## 5. 输出与注意事项

```text
runs/four-way-demo/
├── prepared.json                 # 模型版本及准备配置
├── data/manifest.json            # C4 版本、文档/token 数和文件哈希
├── source-config/                # 源架构和 tokenizer，不含权重
├── target-config/                # 目标架构和 tokenizer，不含权重
├── source-train/{run.json,train.jsonl,final/}
├── expanded-zero_padding/        # 扩展后的初始化模型
├── zero_padding-train/{run.json,train.jsonl,final/}
├── expanded-ropa/                # 扩展后的初始化模型
├── ropa-train/{run.json,train.jsonl,final/}
├── target-train/{run.json,train.jsonl,final/}
└── *-summary.json                # 每组完成状态、命令和耗时
```

- `train.jsonl` 每步保存 loss、学习率和累计训练时间，可用于绘制短测曲线。
  summary 的训练命令耗时包含加载与最后保存，`train.jsonl` 的计时不包含这两部分。
- `final/` 保存完整 HF 模型和 tokenizer，**不含优化器恢复状态**；此流程不提供断点续训。
- 训练使用 BF16、FSDP、SDPA、gradient checkpointing，单机每卡一个进程。
- 当前整数比 ROPA 的非 Q/K 模块使用 cloning，而纯 Zero-Padding 分支使用 padding；
  它们并不是仅替换 Q/K 的严格消融对照。纯 Zero-Padding 的新增全零 FFN 单元存在零梯度限制，
  脚本会明确提示并传入确认参数，未偷偷加入噪声或改变初始化来修复它。
- 脚本与数据辅助代码只做静态检查；按本次要求，没有运行这套五脚本下载/训练流程。
  几步短测不能用于宣称收敛精度、论文训练成本或方法优势。
- 建议在 `tmux new -s ropa-demo` 中执行；离开按 `Ctrl-b` 再按 `d`，返回执行
  `tmux attach -t ropa-demo`。同一 `DEMO_DIR` 的四组应顺序运行。

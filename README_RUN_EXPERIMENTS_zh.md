# 代跑说明：TinyLlama-1.1B → 约 11B 的四组训练与下游评测

这份说明供负责服务器运行的同学直接使用。**请按顺序执行，每条长任务正常结束后再执行下一条，
不要同时启动四组训练。** 不需要手动扩展权重，第二、三组脚本会自动完成扩展。

这批实验使用仓库的正式入口 `scripts/experiments/`，**不要使用 `scripts/demo/`**。
请在开始前拿到包含本文件的最新代码包/仓库版本；开始运行后不要更新代码、依赖或改实验配置。

## 一、实验与命令对照表

以下命令均在**项目根目录**执行，并要求先完成后文的环境和数据准备。

| 编号 | 实验内容 | 运行命令 | 默认步数 | 结果子目录 |
| --- | --- | --- | ---: | --- |
| 1 | 1.1B 源模型从随机权重训练 | `bash scripts/experiments/01_source_scratch.sh` | 20K | `source/` |
| 2 | 上述源模型经 Zero-Padding 扩展到约 11B，继续训练 | `ACKNOWLEDGE_PADDING=1 bash scripts/experiments/02_zero_padding_continue.sh` | 10K | `zero_padding/` |
| 3 | 同一源模型经 ROPA 扩展到约 11B，继续训练 | `ACKNOWLEDGE_PADDING=1 bash scripts/experiments/03_ropa_continue.sh` | 10K | `ropa/` |
| 4 | 约 11B 目标模型从随机权重训练 | `bash scripts/experiments/04_target_scratch.sh` | 30K | `target/` |
| 5 | 七份 checkpoint 的完整十任务 Harness 评测 | `ALLOW_DATASET_CODE=1 bash scripts/experiments/05_harness.sh` | 全量评测 | `harness11b/` |
| 6 | 汇总并打包 Harness 结果 | `bash scripts/experiments/06_collect_harness.sh` | 不训练 | `harness11b/` |

**注意第四组**：如果已经按第五节跑过 100 步试运行，正式执行第四组时应加 `RESUME=auto`，
不能用表格里的首次启动命令重新开始。下文已给出对应命令。

依赖关系：第 2、3 组依赖第 1 组完整完成；第 4 组独立；第 5 组等四组训练全部完成后再跑。
四组训练均使用同一组四张 A100，不是每个实验分别需要四张不同的卡。

## 二、先确认资源与实验范围

- 训练：同一服务器 **4 张空闲 A100，每张至少 40GB**。
- 评测：默认只使用 **1 张空闲 A100 40GB**，逐个模型评测；不用再占四张卡。
- CPU 内存：目标阶段启动要求**实际可用内存至少 112 GiB**，不只是物理内存总量。
- 磁盘：整批实验输出建议预留 **至少 600 GiB**，HF 缓存另外留余量。
- 需要 Conda、Git，以及下载公开模型配置/tokenizer、C4 和 benchmark 的网络条件。

默认训练是 BF16 + FSDP FULL_SHARD + 梯度检查点；每卡 micro-batch 1、累积 8，
全局 batch 32，序列长度 1024。其他超参数统一在 `configs/llama11b.json`，**不要各组自行调整**。
源/目标参数量约为 1.10B/11.07B；Q/K 头维度 64 → 212 是非整数比，故基线为 Zero-Padding。

`ACKNOWLEDGE_PADDING=1` 确认当前研究构造的已知限制：两种扩展的非 Q/K 部分均用 padding，
部分新增全零 FFN 单元会保持零梯度。这不是要由代跑同学修复的问题，请保持两组构造一致。
本实验是有限预算研究对比，不代表充分预训练了一个 11B 模型。

目前代码通过了离线 CPU 测试，**尚未完成真实四卡 11B 验证**。必须先跑 100 步检查，
有 OOM/非有限 loss 等异常请联系实验负责人，不要擅自改配置后继续。

## 三、代码、目录与环境（只做一次）

### 1. 获取最新代码并进入根目录

如果使用 GitHub（需负责人已上传本次完整更新）：

```bash
git clone https://github.com/xshen-maker/ROPA.git
cd ROPA
```

如果已有代码目录，直接进入该目录，不要重复 clone。
如果收到的是压缩包，按原目录结构解压；不能只拿四个 `.sh`，配套 `ropa/` 和 `configs/` 必须齐全。
进入后检查：

```bash
pwd
ls pyproject.toml configs/llama11b.json ropa/formal_train.py ropa/harness_experiments.py
ls scripts/experiments
```

### 2. 创建训练环境

```bash
conda create -n ropa-exp python=3.10 -y
conda activate ropa-exp
python -m pip install --upgrade pip
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt -r requirements-data.txt
python -m pip install -e .
python -m pip check
python -m ropa.experiment --help
```

已有正确配置的 `ropa-exp` 环境时，不要重复创建。这里使用 CUDA 12.4 wheel，驱动需兼容；
安装报错时先排查，不要通过随意升级 torch/transformers 绕过固定版本。

### 3. 设置本次实验的三个位置/资源变量

下面的 `/data/...` 是示例，请改成**自己有写权限、空间足够的真实路径**。
GPU 编号按 `nvidia-smi` 查询结果填写，不能误选 4090 或正在使用的卡。

```bash
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv
free -h
df -h

# 在项目根目录执行：
export EXPERIMENT_ROOT=/data/ropa-runs/llama11b-seed1234
export CONFIG="$PWD/configs/llama11b.json"
export GPUS=0,1,2,3

# 可选：将 HF 下载缓存也放到空间充足的盘。
export HF_HOME=/data/hf-cache-ropa-train

python -m ropa.experiment check \
  --root "$EXPERIMENT_ROOT" --config "$CONFIG" --gpus "$GPUS"
```

`check` 不训练。检查不通过时先处理资源问题。脚本不会停止其他人的进程。
请把这几个变量的真实取值记下来，后面的所有训练必须使用**同一个 EXPERIMENT_ROOT**。

## 四、准备真实训练数据（只做一次）

```bash
python -m ropa.experiment prepare \
  --root "$EXPERIMENT_ROOT" --config "$CONFIG"
```

准备约 **9.83 亿训练 tokens**，另加约 **52.4 万验证 tokens**。
数据来自真实英文 C4，token 文件约 3.66 GiB，但下载流量/缓存可能更大。
只下载所需数据流以及 TinyLlama 配置、tokenizer，**不下载预训练权重充当从头训练结果**。

等待出现 `Prepared ...`，并确认 `$EXPERIMENT_ROOT/data/manifest.json` 中 `status` 为 `complete`。
准备好以后四组复用这份数据，不需要下载四次。已有完整数据时重复执行会校验并复用。
下载中断当前不支持自动断点续下；不要拿 `.partial` 文件训练，也不要自行删除整个输出目录，
请先把错误日志交给负责人。

## 五、先用最大模型试运行 100 步

```bash
STOP_AFTER=100 bash scripts/experiments/04_target_scratch.sh
```

这是第四组的前 100 个优化器步，沿用完整 30K 学习率计划，**不是单独一组正式对比实验**。
结束会验证并保存完整恢复 checkpoint，文件较大，保存期间没有训练输出不一定是卡死。

成功后检查：

```bash
cat "$EXPERIMENT_ROOT/target/summary.json"
```

正常应显示 `status: paused`、`step: 100`。请先把这份摘要和该 attempt 的 `console.log` 发给负责人，
确认 loss、显存及速度后再启动长跑。没有实测步时前，不承诺整批实验的完成时长。

## 六、依次完成四组正式训练

以下假设已完成上一节的 target 100 步检查：

```bash
# 实验 1：源模型 1.1B 从头训练到 20K
bash scripts/experiments/01_source_scratch.sh
```

第一组正常完成后：

```bash
# 实验 2：自动 Zero-Padding 扩展，再继续训练 10K
ACKNOWLEDGE_PADDING=1 bash scripts/experiments/02_zero_padding_continue.sh
```

第二组正常完成后：

```bash
# 实验 3：自动 ROPA 扩展，再继续训练 10K
ACKNOWLEDGE_PADDING=1 bash scripts/experiments/03_ropa_continue.sh
```

第三组正常完成后：

```bash
# 实验 4：从前面的 100 步恢复，训练到总计 30K
RESUME=auto bash scripts/experiments/04_target_scratch.sh
```

每组结束后看对应 `<子目录>/summary.json`，必须是 `status: complete`，而不是 `paused`。
每个实验的最终权重入口是对应的 `final/`（软链接），不要移动/删除其指向的 checkpoint。

### 在 tmux 中挂后台

```bash
tmux new -s ropa-11b
```

在 tmux 内重新进入项目、`conda activate ropa-exp`，再设置第三节的变量并执行命令。
暂时离开：先按 `Ctrl-b`，松开，再按 `d`；不要用 Ctrl-c 退出训练。
之后用 `tmux attach -t ropa-11b` 回到会话。
新终端/tmux 会话都应确认环境、目录和变量，不能假设上个终端的变量还在。

## 七、中断恢复与常见错误

若已有完整 checkpoint，排查错误后，用**相同脚本加 `RESUME=auto`** 恢复。例如：

```bash
RESUME=auto bash scripts/experiments/01_source_scratch.sh
RESUME=auto ACKNOWLEDGE_PADDING=1 bash scripts/experiments/02_zero_padding_continue.sh
RESUME=auto ACKNOWLEDGE_PADDING=1 bash scripts/experiments/03_ropa_continue.sh
RESUME=auto bash scripts/experiments/04_target_scratch.sh
```

这里只运行需要恢复的那一条，不是四条一起跑。恢复使用最新完整 checkpoint，
上次尚未保存的步会重新计算；失败日志保留，不手动拼接 loss 文件。

| 情况 | 应如何处理 |
| --- | --- |
| `No module named ropa...` | 确认拿到完整更新、激活正确环境，在项目根目录重新 `python -m pip install -e .` |
| GPU busy / RAM、磁盘不足 | 释放或协调资源，不要强行绕过检查或杀别人的进程 |
| CUDA OOM / loss 非有限 | 保存日志并联系负责人，不擅自改变单组 batch、精度、长度或学习率 |
| 提示已经有运行目录 | 中断恢复用 `RESUME=auto`；已经完成的实验不要重跑 |
| 找不到恢复 checkpoint | 可能还没保存过；交日志给负责人，不手动伪造状态文件 |
| 代码/依赖/计划指纹不一致 | 不删除校验字段；确认是否中途更新了代码或环境 |

默认只保留最新恢复状态；较旧的非指定 checkpoint 会自动删除。
6K/10K 模型权重、target 的 26K 以及最终权重会保留用于评测。不要自行清理这些权重。

## 八、四组完成后运行 Harness

### 1. 单独建立评测环境，避免影响训练环境

```bash
conda create -n ropa-eval python=3.10 -y
conda activate ropa-eval
python -m pip install --upgrade pip
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements-eval.txt
python -m pip install -e .
python -m pip check

# 指向之前同一个输出目录，GPU 改为一张空闲 A100 的物理编号。
export EXPERIMENT_ROOT=/data/ropa-runs/llama11b-seed1234
export EVAL_GPU=0
export HF_HOME=/data/hf-cache-ropa-eval

python -m ropa.harness_experiments plan --root "$EXPERIMENT_ROOT"
```

默认七份权重应显示 `FOUND`：source 20K，Zero-Padding/ROPA 各 6K、10K，target 26K、30K。
target 的 26K/30K 用于和 source 20K + continuation 6K/10K 作**等总 token 预算**对比。
不要拿 target 6K/10K 替代缺失的 26K/30K。

### 2. 先检查少量样本，再跑完整十任务

下面 `ALLOW_DATASET_CODE=1` 表示允许执行这些公开 benchmark 的 HF 数据加载脚本，
**仅在确认信任来源后设置**；它不是允许执行模型远程代码。

```bash
# 每任务前两题，只检查流程，输出在 harness11b-smoke/，不能填论文。
ALLOW_DATASET_CODE=1 bash scripts/experiments/05_harness.sh \
  --jobs zero_padding_10000 --smoke-limit 2

# 上一步成功后，完整评测七份 checkpoint 的十个任务。
ALLOW_DATASET_CODE=1 bash scripts/experiments/05_harness.sh
```

评测需要另外下载任务数据，C4 下载不包含这些 benchmark。
不要加 `--smoke-limit` 跑正式结果，不要擅自改任务、metric、zero-shot 设置、seed 或最大长度。
这不是四卡训练命令，**不要用 torchrun/accelerate 包裹**。
中断后重新执行同一完整命令，已完成并校验通过的 checkpoint 会跳过，失败的会重跑。

详细任务与指标见 [Harness 专项说明](scripts/experiments/HARNESS.md)。

## 九、最后交回哪些文件

在项目根目录执行，`EXPERIMENT_ROOT` 仍指向同一实验：

```bash
# 训练日志、配置、计时、显存等，不打包模型权重。
python -m ropa.experiment collect --root "$EXPERIMENT_ROOT"

# Harness 原始汇总、逐题得分/指纹、CSV 和 LaTeX 草稿。
bash scripts/experiments/06_collect_harness.sh
```

请将下面两个包交给实验负责人：

1. `$EXPERIMENT_ROOT/results-for-review-*.tar.gz`
2. `$EXPERIMENT_ROOT/harness11b/harness-results-*.tar.gz`

同时说明是否发生过中断/重跑，以及实际服务器和 GPU 配置。
表格草稿在 `harness11b/tables/`；它不是自动认定论文结论正确，请交由负责人核对。
题目采样标准误不能当成多次训练 seed 的标准差。

**模型 checkpoint 先留在服务器，不要删除。** 后续可能还要复核/补测；
`final` 是软链接，迁移模型时必须复制其实际指向的文件夹，不能只复制软链接。

更详细的训练设计和计时口径见 [正式实验说明](scripts/experiments/README.md)。

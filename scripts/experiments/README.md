# TinyLlama-1.1B → 约 11B：四卡正式实验

这是独立于 `scripts/demo/` 的**有限预算研究实验**。四个入口均使用仓库里的代码；
不依赖作者的其他工作目录，不会下载预训练权重后冒充从头训练。

**验证范围**：完成了离线 CPU 小模型的训练、保存、恢复及数据配对测试。
尚未在 4×A100 40GB 上实际运行 11B；显存估算不等于实测通过。
请先执行资源检查和 100 步试运行，不要直接承诺完整实验的借卡时长。

## 1. 四组分别做什么

| 脚本 | 初始化 | 优化器步数 | 本阶段输入 token 数 | 峰值学习率 |
| --- | --- | ---: | ---: | ---: |
| `01_source_scratch.sh` | TinyLlama-1.1B 配置，随机权重 | 20,000 | 655,360,000 | 3e-4 |
| `02_zero_padding_continue.sh` | 第一组最终权重 → Zero-Padding | 10,000 | 327,680,000 | 2e-5 |
| `03_ropa_continue.sh` | 同一源权重 → ROPA 局部子集 DP | 10,000 | 327,680,000 | 2e-5 |
| `04_target_scratch.sh` | 同一目标架构，随机权重 | 30,000 | 983,040,000 | 1e-4 |

四组顺序运行，每组使用四张卡，不能同时各占四张卡。第二、三组必须等第一组完整结束；
第四组独立，可以先用它检查大模型的显存。

- 源模型：22 层，hidden size 2048，FFN intermediate size 5632，32 个 Q 头、4 个 KV 头。
- 目标模型：22 层，hidden size 6784，FFN intermediate size 18656，头数不变。
- Q/K 头维度 **64 → 212（3.3125 倍）**，参数 **1,100,048,384 → 11,065,714,816**。
  因而是**非整数头维度扩展**，选择 Zero-Padding，而不是把参数数量约十倍理解成整数头维度扩展。
- ROPA 使用 `L=8, alpha=0.001, r=2`；两种扩展方法的非 Q/K 构造均使用 padding。

**必须知晓的构造限制**：当前纯 padding 会让部分新增的全零 FFN 单元保持零梯度；
ROPA 的非 Q/K 部分同样受此限制。这里检验的是现有构造下 Q/K 初始化的区别，
不是证明全部新增 11B 容量都有效参与学习，也不是修改后的可训练增长算法。
理解后，两组扩展训练都需要显式设置 `ACKNOWLEDGE_PADDING=1`。脚本不会暗中更换构造。

这个数据预算用于比较初始化和有限预算训练，不足以宣称充分预训练了一个 11B 模型。
上述学习率是待验证的起点，并非经过搜索的最优值。默认一个训练 seed，不能据此估计跨 seed 方差。

## 2. 精度、显存和磁盘

训练沿用原实验的 **BF16 参数、梯度、AdamW 一阶/二阶状态**，无 FP32 主权重副本。
使用 FSDP `FULL_SHARD`、每卡 micro-batch 1、梯度累积 8、梯度检查点和 SDPA。
全局 batch 为 `4 × 1 × 8 = 32`，序列长度 1024。
每次 micro-batch 都同步/分片梯度，不使用会暂存完整梯度的 `no_sync()`。

这不是常见的“FP32 参数和优化器状态 + BF16 autocast”配置；低精度更新可能受舍入影响。
不能将其训练稳定性视为与 FP32 优化器状态相同。CPU 扩展权重构造仍使用 FP32，训练加载时转 BF16。

11.066B 参数、梯度和两个 BF16 动量合计约 88.5 GB，分到四卡约 **20.6 GiB/卡**。
这**不包含**激活、通信缓冲、临时全量层参数、CUDA 缓存等，必须用大模型试运行确认。
本方案没有 CPU optimizer offload，也不要求 DeepSpeed。

资源检查会拒绝：非 A100/不足 40GB 的卡、有超过 1 GiB 已占显存的卡、可用 CPU 内存不足、
可用磁盘不足。不会终止别人的进程。

- 目标阶段保守门槛：**可用 CPU 内存至少 112 GiB、剩余磁盘至少 180 GiB**。
- 源阶段门槛：可用 CPU 内存 24 GiB、磁盘 30 GiB。
- 以上是阶段启动门槛，不是整套实验的存储预算；**整个输出盘建议预留至少 600 GiB**，
  再为 Hugging Face 缓存留余量。CPU 机器建议至少 128–192 GiB RAM，并确认启动时实际可用量。
- 保存时需要新旧 checkpoint 同时存在。一个 11B BF16 模型导出约 22 GB，
  带两个动量的恢复 checkpoint 约 66 GB；两个 FP32 扩展初始化还各占约 44 GB。

脚本每阶段会再检查资源，但不能防止同机用户随后占用资源。先确认服务器资源独占和磁盘配额。
发现 OOM 时不要私自降低某一组的 batch/长度再混为同一实验；应统一修改计划并使用新输出目录。

## 3. 环境配置（只需一次）

先将本次更新的**整个代码包**合并进 GitHub 仓库，不能只上传四个 `.sh`：
它们还依赖 `ropa/experiment*.py`、`ropa/formal_train.py`、`ropa/pretrain_data.py` 和 `configs/`。
服务器上拉取更新后进入仓库根目录，即有 `pyproject.toml` 的目录。

如果已有跑通旧流程的 Python 3.10 环境，激活它并安装更新即可；若没有：

```bash
conda create -n ropa-exp python=3.10 -y
conda activate ropa-exp
python -m pip install --upgrade pip
# 这里采用 CUDA 12.4 wheel；服务器驱动必须兼容。
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt -r requirements-data.txt
python -m pip install -e .
python -m pip check
python -m ropa.experiment --help
```

已有环境不必重新创建，但仍需安装数据依赖和当前仓库。训练入口检查 Python 3.10、
torch 2.6.0、transformers 4.44.2、accelerate 1.2.1。
固定这些版本，不能在中途升级后继续原运行。

## 4. 指定输出盘、GPU，然后检查

下面路径 `/data/ropa-runs/...` 是示例，改为服务器上你有写权限、空间足够的目录。
`GPUS` 是 **nvidia-smi 显示的物理编号**；必须选四张空闲 A100，而不是 4090。
如果不是 0、1、2、3，请据实改。启动器会按 UUID 绑定这四张卡。

```bash
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv
free -h
df -h

export EXPERIMENT_ROOT=/data/ropa-runs/llama11b-seed1234
export CONFIG="$PWD/configs/llama11b.json"
export GPUS=0,1,2,3

python -m ropa.experiment check \
  --root "$EXPERIMENT_ROOT" --config "$CONFIG" --gpus "$GPUS"
```

`check` 不启动训练。资源不足则停止，先解决资源问题；不要绕过检查。
预算参数统一放在 `configs/llama11b.json`，首次准备后锁定到输出目录的 `experiment-plan.json`。
修改预算、seed、数据长度等必须使用新输出目录，避免不同实验混在一起。

## 5. 下载并准备真实 C4（只需一次，不占 GPU）

```bash
python -m ropa.experiment prepare \
  --root "$EXPERIMENT_ROOT" --config "$CONFIG"
```

这一步从 Hugging Face 下载 TinyLlama 的配置和 tokenizer，**不下载预训练模型权重**。
第一组从随机初始化训练，第二/三组从它的最终 checkpoint 扩展。
数据为真实的 `allenai/c4` 英语 `train`/`validation` 划分；需要联网并遵守其使用条款。

- 只流式读取本次预算所需的数据，不下载整个 C4。
- 训练流共 **983,040,000 tokens**；单独验证流 **524,288 tokens（512 条序列）**。
- 保存为 uint32 `train.bin` 和 `validation.bin`，合计约 **3.66 GiB**。
  网络流量和缓存可能更大，不能把 3.66 GiB 当成下载流量上限。
- 数据版本、tokenizer 版本和文件 SHA256 均记录；用 seed 2026、10,000 文档缓冲区打乱，
  **不是全量 C4 上的均匀随机抽样**。
- 文档换行合并，不额外添加 BOS，每篇末尾加 EOS，单篇最多 65,536 tokens，
  连续打包成 1024 长序列；最后一篇可能截断以达到精确预算。未加跨文档 attention mask。
- 每序列有 1023 个预测位置；日志分别记录输入 token 数和预测 token 数。
- source 用训练流前 20K 步，两个 continuation 都用相同的接续 10K 步；
  target-scratch 用整个 30K 步。没有人为循环复用数据，也没有对 C4 内容额外去重。

看到 `Prepared ...` 且 `data/manifest.json` 的 `status` 为 `complete` 后再训练。
重复执行已完成的准备会校验并复用文件，不会重复下载。
下载中断目前**不支持自动断点续下**；不完整目录会被拒绝。保留失败目录供排查，
改用新输出目录重新准备，或确认目标后手动清理；不要拿 `.partial` 数据训练。
可在准备前设置 `HF_HOME` 到空间充足的缓存目录，勿将缓存、token 或数据上传 GitHub。

## 6. 先试 100 步，再正式跑

先用最大随机目标模型验证显存和吞吐，不需要等 source 训练完：

```bash
STOP_AFTER=100 bash scripts/experiments/04_target_scratch.sh
```

`STOP_AFTER` 指绝对优化器步数。这个试运行仍使用原 30K 步学习率计划，
会做验证并保存完整恢复 checkpoint，**不是只跑 100 步却提前把学习率衰减到终点**。
100 步只验证可运行性/速度，不能证明收敛稳定。保存约 66 GB 的 checkpoint 也需要时间。
结束后检查 `target/summary.json`：状态应为 `paused`；查看 loss 是否有限、显存峰值和步时。

随后按下面顺序执行，各命令结束后再执行下一个：

```bash
# 1. 从头训练 source
bash scripts/experiments/01_source_scratch.sh

# 2. source → Zero-Padding → 继续训练
ACKNOWLEDGE_PADDING=1 bash scripts/experiments/02_zero_padding_continue.sh

# 3. 同一个 source → ROPA → 继续训练
ACKNOWLEDGE_PADDING=1 bash scripts/experiments/03_ropa_continue.sh

# 4. 接续前面 target 的 100 步试运行，直到 30K
RESUME=auto bash scripts/experiments/04_target_scratch.sh
```

如果没有做 target 试运行，第四个命令不要加 `RESUME=auto`。
第一组也可以先 `STOP_AFTER=100`，再用 `RESUME=auto` 接着完成。
每个扩展阶段会自动进行 CPU 权重构造并记录时间；生成的初始化通过校验后可以复用。
只有 source **完成全部 20K 步**后才允许扩展，不能误用 100 步 pilot。

建议在 tmux 中运行。新终端需要重新激活环境、进入仓库并设置上述三个环境变量：

```bash
tmux new -s ropa-11b
# 在 tmux 中：激活环境、进入项目、设置 EXPERIMENT_ROOT/CONFIG/GPUS，再执行训练命令。
# 暂时离开但不中断训练：先按 Ctrl-b，松开，再按 d。
# 回到会话：
tmux attach -t ropa-11b
```

## 7. 中断、恢复和 checkpoint 保留

异常退出不会自动重试。排查原因后恢复，例如：

```bash
RESUME=auto ACKNOWLEDGE_PADDING=1 bash scripts/experiments/03_ropa_continue.sh
```

恢复需要相同代码、计划、数据、软件版本、4-rank FSDP 分片设置和原目录位置。
只支持该运行的最新完整 checkpoint；未保存的步需要重新计算。
保存的 optimizer/RNG 文件使用 pickle，**只加载自己生成、可信的文件**。
CPU 测试已核对连续训练与恢复后参数一致；尚未验证 11B 四卡恢复，也不承诺不同 GPU 环境逐位一致。

- 每 2K 步及结束时保存，6K/10K 也导出，方便后续 harness。
- 默认仅保留最近一个带 optimizer 的恢复 checkpoint。
- target/两个 continuation 的 6K、10K 权重长期保留；这些较旧节点的 optimizer 状态会被移除。
- target 另外保留 26K 权重，最终保留 30K，用于与 source 20K + continuation 6K/10K 作等 token 预算比较。
- 其余较旧、由本脚本生成的完整 checkpoint 自动删除，**无法从结果包恢复**。
  改 `keep_resume_checkpoints` 可保留更多，但必须在创建本次计划之前确定，并预留更多磁盘。
- `stage/final` 是指向最终 checkpoint 的相对软链接，不重复保存几十 GB 权重。
  不要只复制软链接到别处；后续评测可以在本机直接使用它，迁移时须复制实际模型目录。

失败的 `.partial` checkpoint 不会作为恢复点，也不会被自动删掉，以便排查。
若连续失败，应检查磁盘，确认准确目录后再人工处理。

## 8. 要保留和发回哪些结果

所有输出都在 `EXPERIMENT_ROOT`，不会写入 GitHub 源代码目录以外的隐含研究路径：

```text
experiment-plan.json             固定预算/超参
download-versions.json            HF 模型配置、数据版本
data/manifest.json               token 数、SHA256、预处理记录
source-config/, target-config/   两种架构和 tokenizer
initializations/                 扩展权重、分组/系数、CPU 构造日志/耗时
source/, zero_padding/, ropa/, target/
  run.json, inputs.json          配置、精度、代码/数据指纹
  attempts/<时间戳>/
    train.jsonl                  每优化器步 loss/LR/梯度范数/吞吐/显存/计时
    validation.jsonl             step 0、每 500 步、结束时的固定验证 loss
    hardware.json, code.json     GPU/互联/CPU/软件版本/代码指纹
    gpu-telemetry.csv            每 10 秒 GPU 显存/利用率/功耗/温度
    console.log                  原始训练控制台输出
    command-timing.json          本次命令完整墙钟时间、分配 GPU-hours
    loaded.json, summary.json    加载时间、参数量、运行摘要
  checkpoints/                  模型/优化器/RNG/完整标记
  latest.json, summary.json     当前恢复点和状态
  final                         完成后指向最终模型
```

验证每次记录 512 个固定序列各自的 loss，便于后续配对分析。
这四个脚本**不自动运行 LM Evaluation Harness 或白盒 attention TV 评估**；
保留 6K/10K/最终权重，之后再用同一评测配置进行真实下游任务评估，不能从训练 loss 推断任务准确率。
训练结束后使用新增的 `05_harness.sh` 和 `06_collect_harness.sh`，
详见 [Harness 逐步操作说明](HARNESS.md)。两类评测独立启动，不影响训练入口。

训练结束（或先发 pilot 结果）执行：

```bash
python -m ropa.experiment collect --root "$EXPERIMENT_ROOT"
```

把生成的 `results-for-review-*.tar.gz` 发回即可。它包含日志与元数据，
**不包含模型、优化器状态、C4 token 文件或 HF 缓存**；模型留在服务器供后续评测。

## 9. 画图、训练成本和借卡时长的口径

这些记录可以画训练 loss 曲线、固定验证 loss 曲线，分析 time-to-loss 和显存/吞吐。
训练净时间、验证时间、保存时间、加载时间、CPU 扩展时间分别记录；每次启动完整墙钟时间另存。

建议主 time-to-loss 使用“对应 baseline 在 10K 的**固定验证集 loss**”作阈值，
按首次记录到低于该阈值的评测点计时。默认评测间隔 500 步，报告这一分辨率，
不能从波动的单 batch loss 中挑最好点冒充准确首次达标时间。
若论文要沿用 training-loss 阈值，应预先说明平滑方法并单独计算，不能混用两种 loss 定义。

扩展方法的总成本要加 source 预训练、扩展初始化及 continuation；
Target-Scratch 统计自己的整个训练。source 虽然实际只跑一次，
比较每个独立扩展方法时仍需各自计入这笔成本，除非明确声明摊销口径。
GPU-hours 是所分配四张卡的墙钟小时数之和，不等于 GPU 算力满载小时数。
CPU 扩展单独计时；若扩展期间仍独占借来的四卡，借卡费用也要计入这段空闲占用。

恢复后曲线需按有效 checkpoint 轨迹拼接；不要直接拼全部 attempt 日志，
否则可能重复包含失败后重跑的步。成本统计则要包含失败、重跑和重复加载的实际开销。

总训练步时可先用下面公式估计：

```text
训练净小时 ≈ (20,000 × source 秒/步 + 50,000 × target 秒/步) / 3600
```

target 秒/步应分别测两个 continuation 和 scratch，若不同就分项计算；
另加验证、checkpoint、加载、CPU 构造、准备数据及必要余量。
`summary.json` 的 ETA 只按本次去掉前十步后的中位步时估算训练净时间，不含其他开销。
数据准备最好在借卡前完成。拿到服务器 100 步日志后，才能给出有依据的借卡时长范围。

## 10. 离线开发测试

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m unittest discover -s tests -p test_experiments.py -v
```

测试使用临时小模型/小数据，不联网、不使用 GPU、不产生真实实验结论。

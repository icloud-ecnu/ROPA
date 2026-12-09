# 训练结束后的十任务 Harness 评测

本流程不修改训练权重，也不直接修改论文。先跑真实评测，再核对生成的 CSV/LaTeX。
这次开发只运行离线逻辑测试，没有下载 benchmark、占用 GPU 或产生真实准确率。

**请在开始正式训练前部署本次完整更新**：目标从头训练新增保留 26K checkpoint，
用于和 source 20K + continuation 6K 作等 token 预算比较。
如果已经开始正式训练，不要直接覆盖正在运行的代码，先确认如何迁移；
原训练入口会检测代码指纹变化并拒绝不一致的断点恢复。
如果 26K 已被旧保留规则删除，本脚本会报缺失，不能用 6K/10K scratch 冒充等预算结果。

## 1. 默认评测哪些模型

| Job ID | 模型 | 自身训练步数 | 包括源预训练的总步数 |
| --- | --- | ---: | ---: |
| `source_final` | Source 1.1B | 20K | 20K |
| `zero_padding_6000` | Zero-Padding 约 11B | 6K | 26K |
| `ropa_6000` | ROPA 约 11B | 6K | 26K |
| `target_26000` | Target-Scratch 约 11B | 26K | 26K |
| `zero_padding_10000` | Zero-Padding 约 11B | 10K | 30K |
| `ropa_10000` | ROPA 约 11B | 10K | 30K |
| `target_30000` | Target-Scratch 约 11B | 30K | 30K |

默认逐个评测，不同时加载七个模型，也不使用 FSDP 训练 checkpoint 中的优化器。
使用单张空闲 **A100 40GB 或更大 A100、BF16、batch size 1**；不加载优化器。
11B BF16 权重约 22 GB，但仍要留出激活/推理缓冲空间，所以建议先跑少量样本确认显存。
这里没有实测 11B 推理显存，若出现 OOM，保留日志，不要自动量化或更换精度再混入同一张表。
四张卡不是评测必需条件，其余卡可以释放。本脚本不支持用 torchrun/accelerate 再套一层启动。

## 2. 固定任务与指标

与原研究的十任务汇总保持同一指标选择，不在 `acc` 和 `acc_norm` 之间自动回退：

| 任务 | 汇总指标 |
| --- | --- |
| ARC-Easy、ARC-Challenge、HellaSwag | `acc_norm` |
| LAMBADA (`lambada_openai`) | `acc` |
| PIQA | `acc_norm` |
| WinoGrande | `acc` |
| SciQ、LogiQA、LogiQA2、OpenBookQA | `acc_norm` |

全部使用 zero-shot、不套聊天模板、同一 tokenizer 规则和评测 seed。
默认最大评测长度 2048，与该 TinyLlama 架构的上下文配置一致；训练长度是 1024，二者不要混淆。
最大长度可能使较长题目的上下文被截断，必须对所有方法一致。
宏平均是上述十个主指标的**等权算术平均**，不是将所有题目合并后算准确率。

Harness 固定到 `requirements-eval.txt` 中的提交
`f4d4b3de3ee6741a7151a9fe74945ee515262f4c`。
保存任务配置、版本、实际题目数和题目/提示词指纹，汇总前检查不同模型确实评测了同一批题目。
完整模式不设置 `limit`；每任务实际题数必须等于其完整评测划分题数。

参考：[该提交的官方评测接口说明](https://github.com/EleutherAI/lm-evaluation-harness/blob/f4d4b3de3ee6741a7151a9fe74945ee515262f4c/docs/interface.md)。

## 3. 单独创建评测环境

不要在仍要继续训练的环境中安装/升级评测依赖。在仓库根目录执行：

```bash
conda create -n ropa-eval python=3.10 -y
conda activate ropa-eval
python -m pip install --upgrade pip
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements-eval.txt
python -m pip install -e .
python -m pip check
python -m ropa.harness_experiments --help
```

如果已经有同名环境且装好了这些版本，直接激活、安装当前仓库即可。
这里按 CUDA 12.4 wheel 写，驱动需兼容。安装 Harness 需要 Git 和网络。

## 4. 检查 checkpoint

把路径改为你的实际训练输出目录：

```bash
export EXPERIMENT_ROOT=/data/ropa-runs/llama11b-seed1234
export EVAL_GPU=0
# 可选：使用独立的评测数据缓存，避免与其他 datasets 版本的旧缓存混用。
export HF_HOME=/data/hf-cache-ropa-eval

python -m ropa.harness_experiments plan --root "$EXPERIMENT_ROOT"
```

这条命令不联网、不加载模型、不使用 GPU，输出七个 checkpoint 的 `FOUND/MISSING`。
`FOUND` 是初步文件检查；正式运行还会核对训练标记、配置、权重完整性和文件哈希。
必须保留训练目录下的 `experiment-plan.json`、各组 `run.json` 和 checkpoint 的 `complete.json`。
不能只拷一个 `model.safetensors` 就运行本批量入口。

`EVAL_GPU` 使用 nvidia-smi 物理编号，选择**空闲 A100**。脚本以 UUID 绑定单卡，
显存已占超过 1 GiB 时拒绝启动，不会终止其他用户的进程。
评测锁与训练锁共用，防止评测期间 checkpoint 被训练保留策略删除。

## 5. 少量样本检查，然后完整评测

部分旧版任务可能使用 Hugging Face dataset Python loader。
如果信任这些公开任务的数据加载代码，可显式设置 `ALLOW_DATASET_CODE=1`；
这允许执行数据集加载脚本，不是模型远程代码。默认关闭，脚本不会偷偷打开。
若关闭时遇到需要授权的数据加载错误，请核对来源后再决定是否允许。

先在一份 11B checkpoint 上，每任务取前两题检查流程与显存：

```bash
ALLOW_DATASET_CODE=1 bash scripts/experiments/05_harness.sh \
  --jobs zero_padding_10000 --smoke-limit 2
```

这一步仍可能要下载任务数据，不代表只下载两道题。少量样本结果写到
`$EXPERIMENT_ROOT/harness11b-smoke/`，**不能用于论文**，汇总脚本会拒绝生成论文表格。

完整评测七份 checkpoint：

```bash
ALLOW_DATASET_CODE=1 bash scripts/experiments/05_harness.sh
```

默认输出到 `$EXPERIMENT_ROOT/harness11b/`。建议在 tmux 里执行，首次运行会下载各任务数据；
这些数据与训练用 C4 不同，C4 准备脚本不会下载它们。
评测 seed 固定为 Python/Numpy/Torch/fewshot = `0,1234,1234,1234`。
它们不是四个独立训练 seed，也不是四次训练重复实验。

也可以先运行部分 checkpoint，例如：

```bash
ALLOW_DATASET_CODE=1 bash scripts/experiments/05_harness.sh \
  --jobs zero_padding_10000,ropa_10000,target_30000
```

中断后重新执行相同命令：已完整完成并通过哈希校验的 checkpoint 会跳过，
失败的 checkpoint 会开一个新 attempt 重跑，不覆盖旧日志。
目前恢复粒度是 checkpoint，不是单个任务/题目。
所有设置保持一致；更改 batch、最大长度、依赖版本或 dataset-code 授权后，
应使用新的 `--output /path/to/new-evaluation`，不能混用不同协议结果。

## 6. 自动汇总与结果包

完整评测结束会自动汇总，也可以手动执行：

```bash
python -m ropa.harness_experiments summarize --root "$EXPERIMENT_ROOT"
bash scripts/experiments/06_collect_harness.sh
```

主要输出：

```text
harness11b/
  protocol.json                  指标/精度/seed/版本/环境
  evaluation-plan.json           七份 checkpoint 及训练预算
  <job>/complete.json            完成标记与结果哈希
  <job>/attempts/<时间戳>/
    request.json                 实际 checkpoint、权重哈希、硬件
    results.json                 Harness 原始汇总结果（不提前取整）
    samples/*.jsonl.gz           完整逐题输入/响应/得分，仅本地保留
    paired-samples.json.gz       不含题干的题目指纹及逐题得分
    worker-summary.json          逐任务分数、标准误、显存
    console.log                  原始控制台日志
    command-timing.json          评测耗时，与训练成本分开记录
  tables/
    status.json                  是否完整、还缺哪些 checkpoint
    task_scores.csv              十任务分数、指标名、题数、标准误
    macro_scores.csv             十任务宏平均
    comparisons.csv              等预算下 ROPA/基线/Scratch 与差值
    paper_main.tex               简明汇总表草稿
    paper_appendix.tex           所有模型的十任务明细表草稿
  harness-results-*.tar.gz        发回核对的结果包
```

缺 checkpoint 时只输出已有分数 CSV 和缺失清单，不生成完整论文表格。
题目数/任务/指标不一致时直接报错，不使用占位数字或估计值。
LaTeX 草稿依赖 `booktabs` 和 `graphicx`，收到真实结果后再根据论文版式微调。
差值在未取整分数上计算，单位为百分点；十任务平均不混入 perplexity。

把 `harness-results-*.tar.gz` 和训练的 `results-for-review-*.tar.gz` 两个包发回。
评测包不包含模型权重、C4 tokens，也不打包 `samples/` 中的完整逐题原文与响应，
体积远小于 checkpoint；完整逐题日志仍留在服务器，以便必要时复核。
包内仍有任务模板和控制台日志，公开发布前请检查内容。

## 7. 这些结果能说明什么

逐任务标准误描述测试题目上的采样不确定性，**不是多次训练的标准差**。
这里没有将差异小于 0.5 个百分点自动判为噪声，也没有自动得出统计等价结论。
保留的逐题得分可以进一步做配对分析；同时应查看各任务是否存在方向一致的变化，
不能只用宏平均抵消任务级别的退化。
生成表格是整理真实测量，不会自动改写论文的“更好”或“可比”等结论。

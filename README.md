# mopd

基于 [Open-MOPD](https://github.com/BytedTsinghua-SIA/Open-MOPD/tree/4809a96cf85a869106ff0ff3f37d0a51e12010ae) 的多教师在线策略蒸馏实验。一个学生模型生成回答，每条回答按题目所属领域交给数学、代码或指令遵循（IF）教师打分，再用这些分数更新学生。本仓库主要研究同一批回答能复用多少次，以及复用对训练成本和各领域能力的影响。

- **SmolLM3** 用 3B MixSFT 学生和三个 3B 教师，可运行默认 Top-16 蒸馏，也可按实际采样的 token 做等更新次数对照。
- **Qwen3** 用 1.7B 学生和三个 4B 教师，支持重算优势、三域等额采样、屏蔽截断回答及状态相似度分析。

仓库只提供代码和配置。模型权重、数据集、缓存、训练日志及 checkpoint 需要在本地下载或生成。首次使用建议先完成下方的 **命令预览**，这一步无需 GPU 或权重。

## 1. 克隆并预览训练命令

以下命令在 Linux Bash 中执行。教师目录必须依次对应 `math,code,if`，并与学生使用兼容的 tokenizer。

```bash
git clone https://github.com/gxingyu/mopd.git
cd mopd

model="$PWD/models/Open-MOPD-SmolLM3-3B"
data="$PWD/datasets/Open-MOPD-Data"
args=(
  --model "$model-MixSFT"
  --teacher "$model-RL-Math"
  --teacher "$model-RL-Code"
  --teacher "$model-RL-IF"
  --domains math,code,if
  --train "$data/rl_prompt_mix/train.parquet"
  --val "$data/eval/if/ifeval_aligned.parquet"
  --gpus 4 --output "$PWD/runs/smollm3-demo"
)
bash scripts/local/mt_opd.sh "${args[@]}" --dry-run
```

`--dry-run` 只打印命令。后文复用当前 Bash 会话中的 `args`、`model` 和 `data` 变量。更换终端后请在仓库根目录重新定义它们。

## 2. 安装环境

本项目使用 Linux x86_64、Python 3.11、CUDA 12.8、PyTorch 2.8 和 vLLM 0.11。以下 FlashAttention wheel 对应 CPython 3.11、CUDA 12、Torch 2.8 和 CXX11 ABI。其他环境需选择匹配的构建。

```bash
python3.11 -m venv .venv
source scripts/local/env.sh
python -m pip install uv==0.13.14
uv pip install --python .venv/bin/python -r scripts/local/requirements-cu128.txt
wheel=flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp311-cp311-linux_x86_64.whl
sha=3d41b2fc55753faa7f45d6568ea73a96b96afb48b82994ab9b49bcbcb6c87588
python -m pip install --no-deps "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/${wheel}#sha256=${sha}"
python -m nltk.downloader -d "$NLTK_DATA" punkt punkt_tab
python -m pip check
```

每次打开新终端，在仓库根目录执行 `source scripts/local/env.sh`。它会激活项目的 `.venv` 并将 Hugging Face 和 NLTK 缓存放在 `.cache/`。依赖清单会以可编辑方式安装仓库内的 verl 和 verifiable-instructions。

## 3. 下载模型和数据

[下载脚本](scripts/local/download_mopd.py) 固定了 [Open-MOPD 发布版本](https://huggingface.co/collections/BytedTsinghua-SIA/open-mopd-multi-teacher-on-policy-distillation) 的提交号。四个训练模型和数据约 **26.43 GiB**，加入可选的 Final 对照模型后约 **32.67 GiB**。请为环境、缓存和训练输出另外预留空间。

```bash
python scripts/local/download_mopd.py             # 联网查询文件清单和容量
python scripts/local/download_mopd.py --download  # 下载并校验
python scripts/local/download_mopd.py --check     # 根据远端元数据复核
```

需要 Final 时加 `--with-final`。模型保存到 `models/`，数据下载到 `datasets/Open-MOPD-Data/`，其中包括混合训练提示和六套评测集。SFT 数据需要另行准备。

## 4. 检查配置并训练

先用 CPU 解析 Hydra 配置。这条命令会校验本地路径，末尾的 `--cfg job --resolve` 让程序打印配置后退出。

```bash
CUDA_VISIBLE_DEVICES="" bash scripts/local/mt_opd.sh "${args[@]}" --run -- --cfg job --resolve
```

正式运行前用 `nvidia-smi` 确认显存和卡的占用情况。示例假定 0–3 号卡可用，换卡时同步调整 `CUDA_VISIBLE_DEVICES` 和 `--gpus`。下面的命令执行一轮采样训练，限制回复长度以便检查流程。

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 MAX_RESPONSE_LENGTH=128 \
  bash scripts/local/mt_opd.sh "${args[@]}" --run -- trainer.total_training_steps=1
```

默认配置使用学生的 Top-16 候选和教师稠密分数。分域训练指标写到输出目录的 `metrics.jsonl`。默认关闭规则判分，日志中的 `true_reward_score` 不能作为答题正确率。

### 等更新次数实验

SmolLM3 的 U256 实验固定 **256 次优化器更新**。每批 16 条提示，一次遍历整批做一次更新。R1 采样 256 批，R4 采样 64 批并将每批复用 4 次。比较成本时请分别记录新采样批数、优化器更新数和 GPU 小时。

```bash
# 首次生成固定题序，已有文件时跳过
test -f .cache/u256/natural.parquet || python scripts/local/prepare_ablation.py --u256
bash scripts/local/ablation.sh u256r4 0,1,2,3 --dry-run
```

核对后把 `--dry-run` 改为 `--run`。结果写入 `logs/u256/u256r4/`。重复运行请使用新名称，如 `u256r4_repeat`。专用实验脚本按四卡环境编写，运行前检查其中的 `NCCL_SOCKET_IFNAME`、`GLOO_SOCKET_IFNAME` 和 CUDA 路径是否适合本机。

### Qwen3 跨规模实验

本路线复用第 3 步的 Open-MOPD 数据。[模型清单](scripts/local/qwen3/models.json) 固定了四个 Qwen3 模型的版本和文件校验值，另需约 28.48 GiB。以下命令在新目录中执行一次。清洗脚本保留原始数据，在副本中去掉已知的 SmolLM3 系统提示，并核对用户题目。

```bash
q=scripts/local/qwen3
python "$q/download.py" --dry-run
python "$q/download.py" --download
python "$q/prepare.py" clean
python "$q/prepare.py" audit
python "$q/stage2_data.py"
mkdir -p logs/qwen3/stage2
sha256sum .cache/qwen3/stage2/{train.parquet,manifest.json} > logs/qwen3/stage2/data.sha256
bash "$q/train.sh" r4 0,1,2,3 --dry-run
```

`r4_refresh` 会在复用时重算优势。`r1_b48` 和 `r2_b48` 使用独立的 48 题批次、160 次更新和截断屏蔽，需要另外准备 [B48 数据](scripts/local/qwen3/b48_data.py)。

## 5. 评测与测试

```bash
bash scripts/local/eval.sh --model "$model-MixSFT" \
  --input "$data/eval/if/ifeval_aligned.parquet" \
  --output "$PWD/runs/ifeval-demo" --gpus 1 --dry-run

CUDA_VISIBLE_DEVICES="" python -m pytest -q experiments/tests/test_mt_opd_config.py training/verl/tests/test_mt_opd*.py
```

`eval.sh` 用 vLLM 生成答卷。判分代码位于 [evals/verifier](evals/verifier)，跨模型按题配对和分域汇总见 [paired_eval](scripts/local/paired_eval) 与 [qwen3](scripts/local/qwen3)。评测要保留原始用户提示，并注明采样次数和长度预算。

- IFBench 需要先运行 `bash scripts/local/paired_eval/prepare_ifbench.sh`，再设置 `OPENOPD_IFBENCH_REPO="$MOPD_ROOT/.cache/p2/IFBench-36e538d6c7fd293a810c662db36f2e359f87855d"` 并导出该变量。
- LiveCodeBench 判分会执行模型生成的代码。仅在隔离的评测环境中运行，先检查 [判分环境构建脚本](scripts/local/paired_eval/build_jail.sh) 对 Python 路径和第三方仓库版本的要求。
- 其他入口包括 [SFT、RL、单教师 OPD 和多教师 OPD](scripts/local/README.md)。训练实现位于 [training/verl/verl](training/verl/verl)，更多测试见 [experiments/tests](experiments/tests)。

## 上游项目与引用

本仓库保留 [BytedTsinghua-SIA/Open-MOPD](https://github.com/BytedTsinghua-SIA/Open-MOPD) 的提交历史。原始方法、作者和论文结果请参阅 [项目主页](https://bytedtsinghua-sia.github.io/Open-MOPD/) 和 [论文](https://arxiv.org/abs/2608.19098)。使用相关模型和数据时请遵循各发布方的许可条款。

```bibtex
@article{gao2026openmopd,
  title  = {Open-MOPD: Diagnosing and Fixing Capability Imbalance in Multi-Teacher On-Policy Distillation},
  author = {Gao, Huan-ang and Chi, Haohan and Yan, Yong and Feng, Shiyuan and Wu, Hanlin and Jiang, Zheng and He, Bingxiang and Ma, Wei-Ying and Zhang, Ya-Qin and Zhou, Hao},
  journal = {arXiv preprint arXiv:2608.19098},
  year   = {2026}
}
```

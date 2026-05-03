# TAPS-VLM 项目配置指南

## 项目概述

**项目名称**: TAPS-VLM (Task-Aware Prune-Merge Synergy for Efficient Large Vision-Language Models)

**目标会议**: AAAI 2026

**核心文档**: `TAPS_VLM_Research_Proposal_Final.md` (1075行)

---

## 一、研究方案结构

### 1.1 文档内容概览

| 章节 | 内容 |
|------|------|
| 第一部分 | 研究背景与动机 - 问题定义、现有方法局限性 |
| 第二部分 | 三大创新点（均有文献支撑） |
| 第三部分 | 整体框架 - 框架图、协同机制、算法伪代码 |
| 第四部分 | 实验设计 - 主实验、消融、跨数据集、效率分析 |
| 第五部分 | 与SOTA的系统对比 |
| 第六部分 | 参考文献 |
| 第七部分 | 项目规划（15周） |

### 1.2 三大创新点

| 创新点 | 名称 | 文献支撑 |
|--------|------|---------|
| 创新点1 | 任务复杂度感知的自适应剪枝 (TCP) | ATP-LLaVA [CVPR 2025] Fig.2 |
| 创新点2 | 深层语义引导的轻量早期剪枝 | TwigVLM [ICCV 2025] Section 2.2 |
| 创新点3 | 渐进式剪枝-合并协同框架 (PMS) | ToMe [ICLR 2023] + IB理论 |

### 1.3 实验设计包含

- 创新点验证体系（三层验证结构）
- 主实验设计（不同压缩率、多模型泛化、视频理解）
- 消融实验设计（5个消融实验）
- 跨数据集泛化实验
- 效率分析、可视化分析

---

## 二、硬件配置需求

### 2.1 GPU配置方案

| 配置等级 | GPU | 显存 | 适用场景 |
|---------|-----|------|---------|
| **最低配置** | 1× RTX 4090 | 24GB | 7B模型推理、小批量训练 |
| **推荐配置** | 2× A100 | 40GB×2 | 7B模型完整训练 |
| **理想配置** | 4-8× A100 | 80GB×4-8 | 13B模型、多实验并行 |

### 2.2 其他硬件需求

| 资源 | 最低需求 | 推荐配置 |
|------|---------|---------|
| CPU | 8核 | 32核+ |
| 内存 | 32GB | 128GB+ |
| 存储 | 300GB SSD | 1TB NVMe SSD |
| 网络 | 稳定连接 | 高速下载(模型/数据集) |

---

## 三、模型下载

### 3.1 必需模型

| 模型 | 大小 | 下载源 | 说明 |
|------|------|--------|------|
| **LLaVA-1.5-7B** | ~14GB | HuggingFace: `liuhaotian/llava-v1.5-7b` | 主要基座模型 |
| CLIP-ViT-L-336 | ~1.7GB | 随LLaVA一起下载 | 视觉编码器 |
| Vicuna-7B | ~13GB | 已包含在LLaVA中 | LLM骨干网络 |

### 3.2 可选模型（扩展实验）

| 模型 | 大小 | 下载源 | 用途 |
|------|------|--------|------|
| LLaVA-1.5-13B | ~26GB | `liuhaotian/llava-v1.5-13b` | 规模扩展实验 |
| LLaVA-NeXT-7B | ~14GB | `liuhaotian/llava-v1.6-vicuna-7b` | 高分辨率实验 |
| Qwen-VL-Chat | ~15GB | `Qwen/Qwen-VL-Chat` | 跨模型泛化验证 |
| Video-LLaVA-7B | ~14GB | `LanguageBind/Video-LLaVA-7B` | 视频理解实验 |

### 3.3 模型下载命令

```bash
# 安装依赖
pip install transformers huggingface_hub

# 下载 LLaVA-1.5-7B (必需)
python -c "
from huggingface_hub import snapshot_download
snapshot_download(repo_id='liuhaotian/llava-v1.5-7b', local_dir='./models/llava-v1.5-7b')
"

# 或使用 git lfs
git lfs install
git clone https://huggingface.co/liuhaotian/llava-v1.5-7b ./models/llava-v1.5-7b
```

---

## 四、数据集下载

### 4.1 训练数据

| 数据集 | 大小 | 下载源 | 用途 |
|--------|------|--------|------|
| **LLaVA-Instruct-665K** | ~50GB | [GitHub LLaVA](https://github.com/haotian-liu/LLaVA) | TCP模块训练 |

### 4.2 评估数据（必需）

| 数据集 | 大小 | 下载方式 | 任务类型 |
|--------|------|---------|---------|
| **GQA** | ~20GB | https://cs.stanford.edu/people/dorarad/gqa/download.html | 组合推理 |
| **VQAv2** | ~25GB | https://visualqa.org/download.html | 通用问答 |
| **TextVQA** | ~8GB | https://textvqa.org/dataset/ | 文字识别 |
| **POPE** | ~1GB | https://github.com/RUCAIBox/POPE | 幻觉检测 |
| **MMBench** | ~2GB | https://github.com/open-compass/MMBench | 多维能力 |
| **MME** | ~3GB | https://github.com/BradyFU/Awesome-Multimodal-Large-Language-Models | 感知+认知 |
| **SEED-Image** | ~15GB | HuggingFace: `AILab-CVC/SEED-Bench` | 多维理解 |

### 4.3 数据集下载脚本

```bash
# 创建数据目录
mkdir -p ./data/{gqa,vqav2,textvqa,pope,mmbench,mme,seed}

# GQA
cd ./data/gqa
wget https://downloads.cs.stanford.edu/nlp/data/gqa/images.zip
wget https://downloads.cs.stanford.edu/nlp/data/gqa/questions1.2.zip
unzip images.zip && unzip questions1.2.zip

# POPE
cd ../pope
git clone https://github.com/RUCAIBox/POPE.git

# MMBench
cd ../mmbench
# 从 OpenCompass 下载: https://opencompass.org.cn/dataset
```

---

## 五、存储需求汇总

### 5.1 分项存储

| 类别 | 最小配置 | 完整配置 |
|------|---------|---------|
| 必需模型 | ~14GB | ~14GB |
| 可选模型 | 0 | ~70GB |
| 训练数据 | 0 | ~50GB |
| 评估数据（核心） | ~30GB | ~75GB |
| 代码和缓存 | ~10GB | ~20GB |
| **总计** | **~55GB** | **~230GB** |

### 5.2 推荐目录结构

```
TAPS-VLM/
├── models/                     # 模型存放
│   ├── llava-v1.5-7b/         # 必需
│   ├── llava-v1.5-13b/        # 可选
│   └── qwen-vl-chat/          # 可选
├── data/                       # 数据集
│   ├── llava-instruct-665k/   # 训练数据
│   ├── gqa/                   # 评估数据
│   ├── vqav2/
│   ├── textvqa/
│   ├── pope/
│   ├── mmbench/
│   ├── mme/
│   └── seed/
├── src/                        # 源代码
│   ├── models/                # 模型定义
│   ├── modules/               # TCP, PMS等模块
│   ├── data/                  # 数据加载
│   ├── train/                 # 训练脚本
│   └── eval/                  # 评估脚本
├── configs/                    # 配置文件
├── experiments/                # 实验结果
├── scripts/                    # 运行脚本
└── docs/                       # 文档
    ├── TAPS_VLM_Research_Proposal_Final.md
    └── TAPS_VLM_Project_Setup_Guide.md
```

---

## 六、分阶段实施建议

### Phase 1：最小可行验证（1-2周）

**目标**: 验证核心思路可行性

| 资源 | 配置 |
|------|------|
| 模型 | LLaVA-1.5-7B (14GB) |
| 数据 | GQA + POPE + MMBench (~25GB) |
| 硬件 | 1× 24GB GPU |
| 存储 | ~50GB |

**任务清单**:
- [ ] 下载并运行 LLaVA-1.5-7B 基线
- [ ] 实现 TCP 模块原型
- [ ] 在 GQA 子集上快速验证

### Phase 2：完整实验（3-4周）

**目标**: 完成主要实验结果

| 资源 | 配置 |
|------|------|
| 模型 | LLaVA-1.5-7B |
| 数据 | 全部7个评估集 + 训练数据 (~125GB) |
| 硬件 | 2× 40GB+ GPU |
| 存储 | ~150GB |

**任务清单**:
- [ ] 实现全部三个创新点
- [ ] 完成主实验对比
- [ ] 完成消融实验

### Phase 3：论文完整（2-3周）

**目标**: 补充实验，准备投稿

| 资源 | 配置 |
|------|------|
| 模型 | 增加 LLaVA-13B, Qwen-VL |
| 数据 | 增加 SEED-Image, 视频数据集 |
| 硬件 | 4× 80GB GPU |
| 存储 | ~250GB |

**任务清单**:
- [ ] 跨模型泛化实验
- [ ] 视频理解实验（可选）
- [ ] 可视化和图表制作
- [ ] 论文撰写

---

## 七、环境配置

### 7.1 Python环境

```bash
# 创建conda环境
conda create -n taps-vlm python=3.10
conda activate taps-vlm

# 安装PyTorch (CUDA 11.8)
pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu118

# 安装核心依赖
pip install transformers==4.36.0
pip install accelerate==0.25.0
pip install bitsandbytes==0.41.0
pip install peft==0.7.0
pip install datasets==2.15.0
pip install einops
pip install timm
pip install sentencepiece
pip install protobuf

# 安装评估依赖
pip install lmms-eval  # 用于VLM评估
```

### 7.2 验证安装

```python
import torch
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"GPU count: {torch.cuda.device_count()}")
if torch.cuda.is_available():
    print(f"GPU name: {torch.cuda.get_device_name(0)}")
    print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
```

---

## 八、参考链接

### 官方资源
- LLaVA: https://github.com/haotian-liu/LLaVA
- ATP-LLaVA: https://github.com/YE-Jian-Jun/ATP-LLaVA
- TwigVLM: 参考论文附录

### 评估工具
- lmms-eval: https://github.com/EvolvingLMMs-Lab/lmms-eval
- VLMEvalKit: https://github.com/open-compass/VLMEvalKit

### 数据集
- GQA: https://cs.stanford.edu/people/dorarad/gqa/
- VQAv2: https://visualqa.org/
- TextVQA: https://textvqa.org/

---

**文档版本**: v1.0
**创建日期**: 2025年2月
**关联文档**: TAPS_VLM_Research_Proposal_Final.md

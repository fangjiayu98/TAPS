# TAPS-VLM: Task-Aware Prune-Merge Synergy for Efficient Large Vision-Language Models

## 任务感知的剪枝-合并协同策略用于高效大型视觉语言模型

**目标会议**: AAAI 2026

---

# 第一部分：研究背景与动机

## 1.1 问题背景

大型视觉语言模型（LVLMs）如 LLaVA、Qwen-VL、InternVL 在多模态理解任务中取得显著成功，但面临严重的计算效率问题：

- **视觉 Token 数量庞大**：LLaVA-1.5 产生 576 个视觉 token，LLaVA-NeXT 高达 2880 个
- **计算复杂度**：Transformer 自注意力复杂度为 O(L²)，视觉 token 占据主要计算开销
- **部署困难**：在资源受限设备上难以实现实时推理

## 1.2 现有方法及其局限

| 方法 | 核心思想 | 关键局限 |
|------|---------|---------|
| **FastV** [ECCV 2024] | 第2层固定比例剪枝 | 无自适应能力，性能损失大 |
| **ATP-LLaVA** [CVPR 2025] | 可学习阈值自适应剪枝 | 任务无关，直接丢弃token |
| **TwigVLM** [ICCV 2025] | 深层twig引导剪枝 | 需训练额外模块(~400M参数) |
| **LLaVA-PruMerge** [2024] | 固定比例token合并 | 非自适应，缺乏任务感知 |
| **VisionZip** [2024] | 视觉编码器端压缩 | 无法利用文本信息指导压缩 |

---

# 第二部分：核心创新点（含文献支撑）

## 🔥 创新点 1：任务复杂度感知的自适应剪枝预算分配

### 2.1.1 研究动机与文献支撑

#### 直接证据来源：ATP-LLaVA [CVPR 2025]

**原文引用 (Section 1, Page 2)**:
> "Fine-grained tasks, such as instance counting and spatial relation, demand detailed visual information, necessitating the retention of more tokens at each layer to prevent performance degradation. In contrast, coarse-grained tasks like scene understanding do not exhibit significant performance loss even at high pruning ratios."

**ATP-LLaVA Fig.2 的关键发现**:

| 任务类型 | 描述 | 对剪枝的敏感度 |
|---------|------|---------------|
| Fine-grained | 物体计数、空间关系、OCR | 高敏感，需保留更多token |
| Coarse-grained | 场景理解、情感识别 | 低敏感，可激进剪枝 |

#### 直接证据来源：TwigVLM [ICCV 2025]

**TwigVLM Fig.5 的关键发现**:
> 同一图像在不同 prompt 下的注意力分布完全不同
> - "What number is on the player?" → 注意力集中在球衣号码区域
> - "Is the man to the right or left of the kid?" → 注意力集中在空间位置

#### 现有方法的 Gap

**ATP-LLaVA 的原文承认 (Section 1)**:
> "These observations indicate that the optimal pruning ratio... varies for each instance and each layer."

**但 ATP-LLaVA 未解决的问题**：
- 实现了 instance-wise 和 layer-wise 的自适应
- **但仍是 task-agnostic（任务无关）的**
- 对计数任务和场景理解任务使用相同的剪枝策略

### 2.1.2 我们的方法

**任务复杂度预测器 (Task Complexity Predictor, TCP)**

```
输入: Text Prompt Embedding X_q ∈ R^{N×d}
输出: 任务复杂度分数 c ∈ [0, 1]

网络结构:
c = σ(W₂ · ReLU(W₁ · AvgPool(X_q) + b₁) + b₂)

其中:
- c → 1: 高复杂度任务（细粒度，需要更多视觉细节）
- c → 0: 低复杂度任务（粗粒度，可激进剪枝）
- 参数量: ~1M（当 d=4096 时）
```

**复杂度引导的预算分配**

```
R_target = R_min + c × (R_max - R_min)

其中:
- R_min: 最小保留token数（激进剪枝）
- R_max: 最大保留token数（保守剪枝）
- c: 预测的任务复杂度

示例 (R_min=64, R_max=192, M=576):
┌─────────────────────────────────────────────────────────┐
│ Prompt: "What is the overall mood of this image?"       │
│ 预测复杂度: c = 0.2 (低复杂度)                           │
│ 目标token数: R = 64 + 0.2 × 128 = 90                    │
│ 剪枝率: 84.4%                                           │
├─────────────────────────────────────────────────────────┤
│ Prompt: "How many red apples are on the table?"         │
│ 预测复杂度: c = 0.8 (高复杂度)                           │
│ 目标token数: R = 64 + 0.8 × 128 = 166                   │
│ 剪枝率: 71.2%                                           │
└─────────────────────────────────────────────────────────┘
```

### 2.1.3 与现有方法的本质区别

| 方法 | 自适应维度 | 任务感知 |
|------|-----------|---------|
| FastV | 无 | ✗ |
| SparseVLM | Layer-wise | ✗ |
| ATP-LLaVA | Layer + Instance | ✗ |
| TwigVLM | Layer | ✗ |
| **TAPS-VLM (Ours)** | **Layer + Instance + Task** | **✓** |

### 2.1.4 理论支撑

**信息论视角**:
> 不同任务对视觉信息的条件互信息 I(V; Y|Q) 不同，复杂任务需要保留更多视觉 token 以最大化该互信息

**认知科学支撑** [Borji et al., TPAMI 2013]:
> "Task-driven Visual Saliency" - 人类视觉注意力是任务驱动的，不同任务导致不同的注视点分布

---

## 🔥 创新点 2：深层语义引导的轻量早期剪枝

### 2.2.1 研究动机与文献支撑

#### 直接证据来源：TwigVLM [ICCV 2025]

**原文引用 (Section 2.2, Page 3)**:
> "The accuracy grows as the attention depth D increases, showing that the attention maps from later layers provide more precise signals for visual token pruning than those from early layers."

**TwigVLM Fig.2 的关键实验数据**:

| 注意力层深度 D | RelAcc (相对准确率) |
|--------------|-------------------|
| D = 2 (早期层) | ~93% |
| D = 6 | ~95% |
| D = 10 | ~97% |
| D = 14 | ~98% |
| D = 18 (深层) | ~99% |

**TwigVLM 的解释 (Section 2.2)**:
> "We hypothesize that later layers are closer to the prediction head (i.e., the loss function), thus their attention maps understand the relation between multimodal tokens more accurately."

#### TwigVLM 的局限性

**TwigVLM 的方法**:
- 在早期层(K层)后附加一个 twig block
- twig block 包含 T 个 transformer 层 + 预测头
- 需要训练这个额外的 twig block

**TwigVLM 的代价**:
| 指标 | 数值 |
|------|------|
| 额外参数量 | ~400M (T=3 时) |
| 训练时间 | ~4 小时 (8×A100) |
| 训练数据 | LLaVA-665K |

### 2.2.2 我们的方法

**方案 A：无训练的深层注意力缓存 (Training-Free)**

```
核心思想: 利用首个样本的完整前向传播获取深层注意力，缓存后用于后续剪枝

算法流程:
1. 对首个输入执行完整前向传播 (所有 L 层)
2. 缓存深层 (如第 D 层) 的视觉-文本注意力图 A_D
3. 使用 A_D 指导第 K 层 (K << D) 的 token 剪枝
4. 后续推理使用剪枝后的序列

优势:
- 无需训练
- 无额外参数
- 首个 token 延迟略增，但后续所有 token 加速
```

**方案 B：轻量注意力蒸馏模块 (Lightweight)**

```
核心思想: 训练轻量级模块将深层注意力模式蒸馏到早期层

网络结构:
A_pred = MLP(A_K)  # 从 K 层注意力预测 D 层注意力模式

训练目标:
L_distill = MSE(A_pred, A_D)

参数量: ~10M (远小于 TwigVLM 的 ~400M)
训练时间: ~1 小时
```

### 2.2.3 与 TwigVLM 的对比

| 指标 | TwigVLM | Ours-A (无训练) | Ours-B (轻量) |
|------|---------|----------------|---------------|
| 额外参数 | ~400M | 0 | ~10M |
| 训练成本 | ~4h | 0 | ~1h |
| 深层信号质量 | 高 | 中 | 中-高 |
| 部署复杂度 | 中 | 低 | 低 |

### 2.2.4 理论支撑

**TwigVLM 的理论分析 (Section 2.2)**:
> "The selected tokens by early-layer attention (D=2) are insensitive to different prompts, while the selected tokens by late-layer attention (D=18) are more related to the prompt."

**我们的延伸**:
- TwigVLM 证明了深层注意力更准确
- 我们提供更高效的方式获取/近似深层信号

---

## 🔥 创新点 3：渐进式剪枝-合并协同框架

### 2.3.1 研究动机与文献支撑

#### 支撑文献 1：Token Merging (ToMe) [Bolya et al., ICLR 2023]

**ToMe 的核心发现**:
> 在 Vision Transformer 中，通过合并相似 token 可以在保持性能的同时显著加速推理

**ToMe 的方法**:
- 计算 token 间的相似度
- 合并最相似的 token 对
- 减少 token 数量但保留信息

**ToMe 的局限**:
- 针对纯视觉 ViT，非多模态场景
- 使用固定的合并比例
- 未考虑任务相关性

#### 支撑文献 2：LLaVA-PruMerge [Shang et al., 2024]

**LLaVA-PruMerge 的方法**:
> 在 VLM 中结合 pruning 和 merging，通过聚类将相似视觉 token 合并

**LLaVA-PruMerge 的局限**:
- 使用**固定比例**的剪枝和合并
- 缺乏自适应机制
- 未考虑任务复杂度

#### 现有方法的 Gap

| 方法 | 自适应剪枝 | Token Merge | 自适应合并 | 渐进式 |
|------|-----------|-------------|-----------|--------|
| FastV | ✗ | ✗ | - | ✗ |
| ATP-LLaVA | ✓ | ✗ | - | 部分 |
| ToMe | - | ✓ | ✗ (固定) | ✗ |
| LLaVA-PruMerge | ✗ | ✓ | ✗ (固定) | ✗ |
| SparseVLM | ✗ | ✗ | - | ✓ |
| **Ours** | **✓** | **✓** | **✓** | **✓** |

### 2.3.2 我们的方法

**双阈值三分类决策机制**

```
传统方法 (二分类):
  Score > θ  → Keep (保留)
  Score ≤ θ  → Prune (丢弃) ← 信息完全丢失！

我们的方法 (三分类):
  Score > θ_keep            → Keep (保留)
  θ_prune < Score ≤ θ_keep  → Merge (合并) ← 信息部分保留！
  Score ≤ θ_prune           → Prune (丢弃)
```

**重要性分数计算** (沿用 ATP-LLaVA 的设计):

```
自模态重要性 (视觉token间的相互关注):
S_n^self = (1/M) × Σ_{m=1}^{M} A_logits(v_n, v_m)

跨模态重要性 (文本token对视觉token的关注):
S_n^cross = (1/N) × Σ_{m=1}^{N} A(v_n, q_m)

综合重要性:
S_n = α × S_n^self + (1-α) × S_n^cross
```

**自适应阈值预测**:

```
输入: 重要性分数分布 + 任务复杂度 c
输出: 双阈值 [θ_prune, θ_keep]

[θ_prune, θ_keep] = MLP([S^self, S^cross, c])

约束: θ_prune < θ_keep
```

**语义感知的 Token 合并**:

```python
def semantic_merge(V_merge, V_keep, S):
    """
    V_merge: 被判定为 Merge 的 token 集合
    V_keep: 被判定为 Keep 的 token 集合
    S: 重要性分数
    """
    for v_m in V_merge:
        # 1. 找到最相似的 Keep token
        similarities = cosine_similarity(v_m, V_keep)
        v_k = V_keep[argmax(similarities)]

        # 2. 加权合并 (按重要性分数加权)
        v_k_new = (S[v_k] * v_k + S[v_m] * v_m) / (S[v_k] + S[v_m])

        # 3. 更新 Keep token
        V_keep[v_k] = v_k_new

    return V_keep
```

### 2.3.3 与现有方法的对比

**vs ATP-LLaVA**:
- ATP-LLaVA: Keep 或 Prune（二分类）
- Ours: Keep、Merge 或 Prune（三分类，减少信息损失）

**vs LLaVA-PruMerge**:
- LLaVA-PruMerge: 固定比例合并
- Ours: 自适应合并（根据重要性分数和任务复杂度）

**vs ToMe**:
- ToMe: 纯视觉场景，固定合并
- Ours: 多模态场景，利用跨模态信息，自适应合并

### 2.3.4 理论支撑

**信息瓶颈理论 (Information Bottleneck)** [Tishby et al., 2000]:

```
目标: 找到压缩表示 Z，使得:
- I(X; Z) 最小化 (压缩)
- I(Z; Y) 最大化 (保留任务相关信息)

我们的方法符合 IB 原则:
- Prune 低重要性 token → 减少 I(X; Z)
- Merge 中等重要性 token → 减少 token 数的同时保留更多 I(Z; Y)
- Keep 高重要性 token → 保持 I(Z; Y)
```

**合并 vs 剪枝的信息保留分析**:

```
假设有 token v₁ (高重要性) 和 v₂ (中等重要性)

剪枝策略:
- 保留 v₁，丢弃 v₂
- 信息保留: I(v₁)
- token 数: 1

合并策略:
- 合并 v₁ 和 v₂ 为 v_merged
- 信息保留: I(v₁) + partial(I(v₂))
- token 数: 1

结论: 相同 token 数下，合并保留更多信息
```

---

# 第三部分：整体框架

## 3.1 框架图

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                            TAPS-VLM Framework                                │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  输入层                                                                       │
│  ┌──────────┐         ┌──────────┐                                          │
│  │  Image   │         │  Prompt  │                                          │
│  └────┬─────┘         └────┬─────┘                                          │
│       │                    │                                                 │
│       ▼                    ▼                                                 │
│  ┌──────────────┐    ┌──────────────────────────────┐                       │
│  │Vision Encoder│    │  Task Complexity Predictor   │  ◄── 创新点 1         │
│  │  (CLIP-ViT)  │    │         (TCP)                │                       │
│  └──────┬───────┘    │  输入: Prompt Embedding      │                       │
│         │            │  输出: 复杂度 c ∈ [0,1]       │                       │
│         │            └─────────────┬────────────────┘                       │
│         │                          │                                         │
│         ▼                          │                                         │
│  ┌─────────────────┐               │                                         │
│  │ Visual Tokens   │               │                                         │
│  │ X_v ∈ R^{M×d}   │               │                                         │
│  └────────┬────────┘               │                                         │
│           │                        │                                         │
│           ▼                        ▼                                         │
│  ┌────────────────────────────────────────────────────────────────┐         │
│  │              LLM Backbone (Layer 1 ~ K)                        │         │
│  │                     早期层处理                                   │         │
│  └────────────────────────────────┬───────────────────────────────┘         │
│                                   │                                          │
│                                   ▼                                          │
│  ┌────────────────────────────────────────────────────────────────┐         │
│  │           Deep Semantic-Guided Module (创新点 2)                │         │
│  │  ┌─────────────────────────────────────────────────────────┐   │         │
│  │  │  方案A: 缓存深层注意力 A_D 指导剪枝                        │   │         │
│  │  │  方案B: 轻量蒸馏模块预测深层注意力模式                     │   │         │
│  │  └─────────────────────────────────────────────────────────┘   │         │
│  └────────────────────────────────┬───────────────────────────────┘         │
│                                   │                                          │
│                                   ▼                                          │
│  ┌────────────────────────────────────────────────────────────────┐         │
│  │         Prune-Merge Synergy Module (创新点 3)                   │         │
│  │  ┌─────────────────────────────────────────────────────────┐   │         │
│  │  │  1. 计算重要性分数 S = α·S^self + (1-α)·S^cross          │   │         │
│  │  │  2. 预测双阈值 [θ_prune, θ_keep] = MLP([S, c])           │   │         │
│  │  │  3. 三分类决策:                                           │   │         │
│  │  │     ┌─────────┬─────────────┬──────────────┐             │   │         │
│  │  │     │  Keep   │    Merge    │    Prune     │             │   │         │
│  │  │     │ S>θ_keep│ θ_p<S≤θ_k  │   S≤θ_prune  │             │   │         │
│  │  │     │ (保留)  │ (合并)      │   (丢弃)     │             │   │         │
│  │  │     └────┬────┴──────┬──────┴───────┬──────┘             │   │         │
│  │  │          │           │              │                     │   │         │
│  │  │          ▼           ▼              ▼                     │   │         │
│  │  │     [保留原值]  [加权合并到Keep]  [移除]                   │   │         │
│  │  └─────────────────────────────────────────────────────────┘   │         │
│  └────────────────────────────────┬───────────────────────────────┘         │
│                                   │                                          │
│                                   ▼                                          │
│  ┌────────────────────────────────────────────────────────────────┐         │
│  │              LLM Backbone (Layer K+1 ~ L)                      │         │
│  │                  剩余层处理 (压缩后的序列)                        │         │
│  └────────────────────────────────┬───────────────────────────────┘         │
│                                   │                                          │
│                                   ▼                                          │
│                          ┌──────────────┐                                    │
│                          │   Response   │                                    │
│                          └──────────────┘                                    │
└─────────────────────────────────────────────────────────────────────────────┘
```

## 3.2 三大创新点的协同关系

```
┌─────────────────────────────────────────────────────────────────┐
│                      创新点协同机制                              │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│    ┌─────────────────────┐                                      │
│    │   创新点 1: TCP     │                                      │
│    │   任务复杂度预测    │                                      │
│    │                     │                                      │
│    │ "这个任务需要多少   │                                      │
│    │  视觉信息？"        │                                      │
│    └──────────┬──────────┘                                      │
│               │                                                  │
│               │ 复杂度 c                                         │
│               │                                                  │
│               ▼                                                  │
│    ┌─────────────────────┐      ┌─────────────────────┐         │
│    │   创新点 2: 深层    │      │   创新点 3: PMS     │         │
│    │   语义引导          │─────▶│   剪枝-合并协同     │         │
│    │                     │      │                     │         │
│    │ "哪些token真正     │ 注意力 │ "每个token如何     │         │
│    │  重要？"           │  信号  │  处理？"           │         │
│    └─────────────────────┘      └──────────┬──────────┘         │
│                                            │                     │
│                                            ▼                     │
│                                 ┌──────────────────────┐        │
│                                 │ Keep / Merge / Prune │        │
│                                 └──────────────────────┘        │
│                                                                  │
│  协同效果:                                                       │
│  • TCP 提供任务级预算约束 → 影响 θ_keep 和 θ_prune              │
│  • 深层信号提供准确的重要性评估 → 提高分类准确性                  │
│  • PMS 执行最终的压缩决策 → 最大化信息保留                       │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

## 3.3 算法伪代码

```python
class TAPS_VLM:
    def __init__(self, base_vlm, config):
        self.base_vlm = base_vlm
        self.tcp = TaskComplexityPredictor(config.hidden_dim)
        self.pms = PruneMergeSynergyModule(config)
        self.K = config.prune_layer  # 剪枝位置

    def forward(self, image, prompt):
        # Step 1: 编码
        visual_tokens = self.base_vlm.vision_encoder(image)  # [M, d]
        text_tokens = self.base_vlm.text_encoder(prompt)     # [N, d]

        # Step 2: 任务复杂度预测 (创新点 1)
        complexity = self.tcp(text_tokens)  # scalar in [0, 1]

        # Step 3: 早期层处理
        hidden = concat(visual_tokens, text_tokens)
        for layer in self.base_vlm.layers[:self.K]:
            hidden, attention = layer(hidden, return_attention=True)

        # Step 4: 获取深层语义信号 (创新点 2)
        if self.training:
            deep_attention = self.get_deep_attention(hidden)
        else:
            deep_attention = self.predict_deep_attention(attention)

        # Step 5: 剪枝-合并协同 (创新点 3)
        visual_hidden = hidden[:, :M, :]
        importance_scores = self.compute_importance(attention, deep_attention)

        compressed_visual = self.pms(
            visual_hidden,
            importance_scores,
            complexity
        )

        # Step 6: 剩余层处理
        hidden = concat(compressed_visual, hidden[:, M:, :])
        for layer in self.base_vlm.layers[self.K:]:
            hidden = layer(hidden)

        # Step 7: 生成输出
        output = self.base_vlm.lm_head(hidden)
        return output


class PruneMergeSynergyModule:
    def __init__(self, config):
        self.threshold_predictor = MLP(config.score_dim + 1, 2)  # +1 for complexity
        self.min_similarity = config.min_similarity

    def forward(self, visual_tokens, scores, complexity):
        # 预测双阈值
        threshold_input = concat(scores.statistics(), complexity)
        theta_prune, theta_keep = self.threshold_predictor(threshold_input)

        # 三分类决策
        keep_mask = scores > theta_keep
        merge_mask = (scores > theta_prune) & (scores <= theta_keep)
        prune_mask = scores <= theta_prune

        # 执行合并
        keep_tokens = visual_tokens[keep_mask]
        merge_tokens = visual_tokens[merge_mask]

        if merge_tokens.size(0) > 0:
            keep_tokens = self.semantic_merge(
                merge_tokens, keep_tokens,
                scores[merge_mask], scores[keep_mask]
            )

        return keep_tokens

    def semantic_merge(self, merge_tokens, keep_tokens, merge_scores, keep_scores):
        for i, v_m in enumerate(merge_tokens):
            # 找最相似的 keep token
            similarities = F.cosine_similarity(v_m.unsqueeze(0), keep_tokens)

            if similarities.max() > self.min_similarity:
                j = similarities.argmax()
                # 加权合并
                w_k, w_m = keep_scores[j], merge_scores[i]
                keep_tokens[j] = (w_k * keep_tokens[j] + w_m * v_m) / (w_k + w_m)

        return keep_tokens
```

---

# 第四部分：实验设计

## 4.1 实验设置

### 4.1.1 基座模型

| 模型 | 视觉编码器 | LLM | 原始视觉Token数 |
|------|-----------|-----|----------------|
| LLaVA-1.5-7B | CLIP-ViT-L-336 | Vicuna-7B | 576 |
| LLaVA-1.5-13B | CLIP-ViT-L-336 | Vicuna-13B | 576 |
| LLaVA-NeXT-7B | CLIP-ViT-L-336 | Vicuna-7B | 2880 |
| Qwen-VL-Chat | ViT-bigG | Qwen-7B | 256 |
| Video-LLaVA-7B | LanguageBind | Vicuna-7B | 2048 |

### 4.1.2 评估基准

**视觉问答基准**:
| 基准 | 任务类型 | 评估指标 | 特点 |
|------|---------|---------|------|
| GQA | 组合推理 | Accuracy | 需要细粒度理解 |
| VQAv2 | 通用问答 | Accuracy | 多样化问题 |
| TextVQA | 文字识别 | Accuracy | OCR能力 |
| POPE | 幻觉检测 | F1 Score | 鲁棒性测试 |

**综合评估基准**:
| 基准 | 任务类型 | 评估指标 | 特点 |
|------|---------|---------|------|
| MMBench | 多维能力 | Accuracy | 20+子能力 |
| MME | 感知+认知 | Score | 细粒度评估 |
| SEED-Image | 多维理解 | Accuracy | 9个子任务 |

### 4.1.3 对比方法

| 方法 | 来源 | 类型 |
|------|------|------|
| FastV | ECCV 2024 | 固定比例剪枝 |
| SparseVLM | arXiv 2024 | 渐进式剪枝 |
| ATP-LLaVA | CVPR 2025 | 自适应剪枝 |
| TwigVLM | ICCV 2025 | 深层引导+投机解码 |
| VisionZip | arXiv 2024 | 编码器端压缩 |
| LLaVA-PruMerge | arXiv 2024 | 固定比例剪枝+合并 |

### 4.1.4 评估指标

```
1. 相对准确率 (RelAcc):
   RelAcc = Acc_compressed / Acc_original × 100%

2. 平均保留Token数 (R̄):
   R̄ = [M × K + R × (L - K)] / L

3. 计算量减少 (FLOPs↓):
   FLOPs_reduction = (FLOPs_original - FLOPs_compressed) / FLOPs_original

4. 推理加速比 (Speedup):
   Speedup = Time_original / Time_compressed
```

---

## 4.2 创新点验证体系

### 4.2.1 验证框架总览

```
┌─────────────────────────────────────────────────────────────────┐
│                    创新点验证的三层结构                          │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  Layer 1: 与 Baseline 对比                                       │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │  LLaVA-1.5 (原始)  vs  LLaVA-1.5 + TAPS-VLM             │    │
│  │  → 证明整体方法有效                                      │    │
│  └─────────────────────────────────────────────────────────┘    │
│                                                                  │
│  Layer 2: 与 SOTA 方法对比                                       │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │  vs FastV, ATP-LLaVA, TwigVLM, VisionZip 等             │    │
│  │  → 证明方法优于现有工作                                  │    │
│  └─────────────────────────────────────────────────────────┘    │
│                                                                  │
│  Layer 3: 消融实验                                               │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │  移除创新点1 / 移除创新点2 / 移除创新点3                 │    │
│  │  → 证明每个创新点的独立贡献                              │    │
│  └─────────────────────────────────────────────────────────┘    │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

### 4.2.2 创新点 1 验证：任务复杂度感知

**验证方法：在不同任务类型上分别测试**

| 任务类型 | 子任务 | ATP-LLaVA | TAPS-VLM | 预期提升 |
|---------|--------|-----------|----------|---------|
| **细粒度** | 物体计数 (GQA子集) | - | - | 显著↑ |
| **细粒度** | 空间关系 (GQA子集) | - | - | 显著↑ |
| **细粒度** | OCR (TextVQA) | - | - | 显著↑ |
| **粗粒度** | 场景理解 (SEED子集) | - | - | ≈ |
| **粗粒度** | 情感识别 | - | - | ≈ |

**预期结果解读**：
- 细粒度任务提升大 → TCP 正确识别高复杂度任务并保留更多token
- 粗粒度任务保持稳定 → TCP 正确识别低复杂度任务并节省计算

**消融验证**：

| 配置 | 细粒度任务 | 粗粒度任务 | 说明 |
|------|-----------|-----------|------|
| 固定预算 (无TCP) | baseline | baseline | 任务无关 |
| **动态预算 (有TCP)** | ↑ | ≈ | 任务感知生效 |

**可视化验证**：展示 TCP 对不同 prompt 的复杂度预测分布
```
复杂度预测值 c
     │
 1.0 ├── "How many apples are there?" (计数)
 0.8 ├── "What text is shown?" (OCR)
 0.5 ├── "What is happening in the image?" (描述)
 0.2 ├── "What is the overall mood?" (场景)
 0.0 └──────────────────────────────────────
```

### 4.2.3 创新点 2 验证：深层语义引导

**验证方法：对比不同注意力层深度**

| 注意力来源 | 层深度 | 参数量 | RelAcc | 说明 |
|-----------|--------|--------|--------|------|
| FastV | D=2 | 0 | - | 早期层，不准确 |
| 中间层 | D=10 | 0 | - | 中等 |
| TwigVLM | D=K+T | ~400M | - | 深层，需训练 |
| **Ours** | D≈18 | ~10M | - | 深层，轻量 |

**预期结果解读**：
- 深层 > 浅层 → 验证 TwigVLM 的发现
- Ours ≈ TwigVLM，但参数量少40x → 我们的方法更高效

**可视化验证**：同一图像+问题，不同方法选择的 token 对比

```
问题: "What number is on the jersey?"

FastV (D=2):              Ours (深层引导):
┌─────────────────┐      ┌─────────────────┐
│ ■ ■ ■ ■ ■ ■ ■ ■ │      │ □ □ □ □ □ □ □ □ │
│ ■ ■ ■ ■ ■ ■ ■ ■ │      │ □ □ ■ ■ ■ □ □ □ │
│ ■ ■ ■ ■ ■ ■ ■ ■ │  vs  │ □ □ ■ ■ ■ □ □ □ │ ← 集中在号码
│ ■ ■ ■ ■ ■ ■ ■ ■ │      │ □ □ □ □ □ □ □ □ │
└─────────────────┘      └─────────────────┘
    均匀，效率低              精准，效率高
```

### 4.2.4 创新点 3 验证：剪枝-合并协同

**验证方法：对比不同压缩策略**

| 策略 | Token数 | 信息保留 | RelAcc | 说明 |
|------|---------|---------|--------|------|
| 纯剪枝 (Keep/Prune) | 128 | 低 | - | 信息丢失 |
| 纯合并 (ToMe风格) | 128 | 中 | - | 无自适应 |
| **剪枝+合并 (Ours)** | 128 | 高 | - | 信息保留最多 |

**预期结果解读**：相同 token 数下，剪枝+合并 > 纯剪枝 → 合并机制有效

**Merge 比例消融**：

| Keep% | Merge% | Prune% | RelAcc | 说明 |
|-------|--------|--------|--------|------|
| 20% | 0% | 80% | - | 无合并 |
| 20% | 10% | 70% | - | 少量合并 |
| 20% | 20% | 60% | - | **最优** |
| 20% | 30% | 50% | - | 过多合并 |

**预期结果解读**：
- Merge=0% 性能最低 → 纯剪枝损失信息
- Merge=20% 性能最高 → 最优比例存在
- Merge>30% 性能下降 → 过多合并引入噪声

---

## 4.3 主实验设计

### 实验 1：不同压缩率下的性能对比

**目的**: 验证 TAPS-VLM 在不同压缩率下的性能保持能力

**设置**:
- 基座模型: LLaVA-1.5-7B (576 tokens)
- 压缩率: 66.7%, 77.8%, 88.9%
- 对比方法: FastV, SparseVLM, ATP-LLaVA, TwigVLM, VisionZip

**评估**: 7个基准的 RelAcc

**预期观察**:
- 在高压缩率(88.9%)下，TAPS-VLM 优势更明显
- 任务感知机制在细粒度任务(GQA, TextVQA)上提升显著

### 实验 2：多模型泛化验证

**目的**: 验证方法的通用性

**设置**:
- 模型: LLaVA-1.5-7B, LLaVA-1.5-13B, LLaVA-NeXT-7B, Qwen-VL-Chat

**预期观察**:
- 在不同架构和规模的模型上均有效

### 实验 3：视频理解任务

**目的**: 验证在视频场景的有效性

**设置**:
- 模型: Video-LLaVA-7B
- 基准: TGIF, MSVD, MSRVTT, ActivityNet

---

## 4.3 消融实验设计

### 消融 1：各模块贡献分析

**目的**: 验证三个创新点的独立贡献和协同效果

**配置**:
```
A: Baseline (ATP-LLaVA 复现)
B: Baseline + TCP (创新点1)
C: Baseline + Deep-Guide (创新点2)
D: Baseline + PMS (创新点3)
E: Baseline + TCP + Deep-Guide
F: Baseline + TCP + PMS
G: Baseline + Deep-Guide + PMS
H: Full Model (所有创新点)
```

**预期观察**:
- 每个模块独立贡献正向提升
- 三模块协同效果 > 简单相加

### 消融 2：TCP 设计选择

**目的**: 验证任务复杂度预测器的设计

**对比变体**:
| 变体 | 描述 |
|------|------|
| No-TCP | 固定预算，无任务感知 |
| Rule-based | 基于关键词的规则匹配 |
| MLP-1 | 单层 MLP |
| MLP-2 | 双层 MLP (我们的选择) |
| Transformer | 2层 Transformer Encoder |

### 消融 3：剪枝-合并比例

**目的**: 确定最优的 Keep/Merge/Prune 比例

**设置**:
- 固定总压缩率 (如 77.8%)
- 变化 Merge 比例: 0%, 10%, 20%, 30%, 40%

**预期观察**:
- Merge 比例 ~20% 时达到最佳
- 过多 Merge 可能引入噪声

### 消融 4：深层引导策略

**目的**: 对比不同的深层信号获取方式

**对比变体**:
| 变体 | 描述 | 参数量 | 训练成本 |
|------|------|--------|---------|
| Early-Attn | 使用早期层注意力 (FastV) | 0 | 0 |
| TwigVLM | 训练 twig block | ~400M | ~4h |
| Cache (Ours-A) | 缓存深层注意力 | 0 | 0 |
| Distill (Ours-B) | 轻量蒸馏模块 | ~10M | ~1h |

### 消融 5：合并策略

**目的**: 验证语义合并的有效性

**对比变体**:
| 变体 | 描述 |
|------|------|
| No-Merge | 直接剪枝，无合并 |
| Random-Merge | 随机选择合并目标 |
| Mean-Merge | 合并到最近邻均值 |
| Weighted-Merge (Ours) | 按重要性加权合并 |
| Attention-Merge | 按注意力相似度合并 |

---

## 4.4 跨数据集泛化实验

### 实验 1：零样本迁移

**目的**: 验证在未见数据集上的泛化能力

**设置**:
- 训练: LLaVA-665K
- 测试: VizWiz, OK-VQA, A-OKVQA, ScienceQA (训练时未见)

**预期观察**:
- 任务感知机制提升跨领域适应能力

### 实验 2：跨任务类型分析

**目的**: 验证在不同任务类型上的表现

**设置**:
- 在 SEED-Image 的子任务上分别评估
- 子任务: 场景理解、实例计数、空间关系、文字理解等

**预期观察**:
- 在细粒度任务(计数、空间关系)上提升最显著
- TCP 有效识别并保护高需求任务

### 实验 3：跨模型迁移

**目的**: 验证模块的迁移性

**设置**:
- 源模型训练: LLaVA-1.5-7B
- 迁移目标: LLaVA-1.5-13B, Qwen-VL-Chat
- 测试: 直接迁移 vs 少量微调

---

## 4.5 效率分析

### 分析 1：计算效率

**指标**:
- FLOPs 减少比例
- Prefilling 延迟
- Decoding 延迟 (每token)
- 总推理加速比

### 分析 2：内存效率

**指标**:
- KV-Cache 内存减少
- GPU 峰值内存减少

### 分析 3：训练效率

**指标**:
- 额外参数量
- 训练时间
- 训练数据量

---

## 4.6 可视化分析

### 可视化 1：Token 保留模式对比

展示不同方法在相同图像上的 token 保留分布:
- FastV: 均匀分布
- ATP-LLaVA: 注意力引导但任务无关
- TAPS-VLM: 任务感知 + 内容自适应

### 可视化 2：任务复杂度预测分布

展示 TCP 对不同任务类型的复杂度预测:
- 高复杂度: 计数、OCR、空间关系
- 低复杂度: 场景分类、情感识别

### 可视化 3：剪枝-合并决策分布

展示三分类决策在不同图像上的分布:
- Keep/Merge/Prune 比例
- Merge 操作的效果

---

# 第五部分：与 SOTA 的系统对比

## 5.1 方法特性对比

| 特性 | FastV | SparseVLM | ATP-LLaVA | TwigVLM | VisionZip | PruMerge | **Ours** |
|------|-------|-----------|-----------|---------|-----------|----------|----------|
| 自适应剪枝 | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | ✓ |
| Instance-wise | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | ✓ |
| Layer-wise | ✗ | ✓ | ✓ | ✓ | ✗ | ✗ | ✓ |
| **Task-aware** | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | **✓** |
| 深层信号 | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ | **✓** |
| Token Merge | ✗ | ✗ | ✗ | ✗ | ✗ | ✓(固定) | **✓(自适应)** |
| Training-free | ✓ | ✓ | ✗ | ✗ | ✓ | ✗ | 可选 |

## 5.2 技术路线对比

```
┌─────────────────────────────────────────────────────────────────────┐
│                        技术路线演进                                  │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  FastV (2024)                                                        │
│  └─ 固定比例、早期层剪枝                                              │
│      │                                                               │
│      ▼                                                               │
│  ATP-LLaVA (2025)                                                    │
│  └─ 自适应比例、可学习阈值                                            │
│      │                                                               │
│      ├────────────────────┐                                          │
│      ▼                    ▼                                          │
│  TwigVLM (2025)       LLaVA-PruMerge (2024)                         │
│  └─ 深层引导           └─ Token合并                                   │
│      │                    │                                          │
│      └────────┬───────────┘                                          │
│               ▼                                                      │
│         TAPS-VLM (Ours)                                              │
│         └─ 任务感知 + 深层引导 + 自适应剪枝-合并                       │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

---

# 第六部分：参考文献

## 核心参考论文

### 直接支撑本文创新点的论文

[1] **ATP-LLaVA** - Ye et al., "ATP-LLaVA: Adaptive Token Pruning for Large Vision Language Models", CVPR 2025.
- 支撑创新点1: Fig.2 展示任务类型影响剪枝敏感度
- 提供 baseline 的重要性评分计算方法

[2] **TwigVLM** - Shao et al., "Growing a Twig to Accelerate Large Vision-Language Models", ICCV 2025.
- 支撑创新点2: Section 2.2 证明深层注意力更准确
- 提供深层引导思想的理论基础

[3] **ToMe** - Bolya et al., "Token Merging: Your ViT but Faster", ICLR 2023.
- 支撑创新点3: 证明 token 合并在 ViT 中的有效性

### 对比方法论文

[4] **FastV** - Chen et al., "An Image is Worth 1/2 Tokens After Layer 2: Plug-and-Play Inference Acceleration for Large Vision-Language Models", ECCV 2024.

[5] **SparseVLM** - Zhang et al., "SparseVLM: Visual Token Sparsification for Efficient Vision-Language Model Inference", arXiv 2024.

[6] **VisionZip** - Yang et al., "VisionZip: Longer is Better but Not Necessary in Vision Language Models", arXiv 2024.

[7] **LLaVA-PruMerge** - Shang et al., "LLaVA-PruMerge: Adaptive Token Reduction for Efficient Large Multimodal Models", arXiv 2024.

### 理论支撑论文

[8] **Information Bottleneck** - Tishby et al., "The Information Bottleneck Method", 2000.
- 支撑剪枝-合并策略的理论基础

[9] **Task-driven Visual Saliency** - Borji et al., "State-of-the-art in Visual Attention Modeling", TPAMI 2013.
- 支撑任务感知的认知科学基础

### 基座模型论文

[10] **LLaVA** - Liu et al., "Visual Instruction Tuning", NeurIPS 2023.

[11] **LLaVA-1.5** - Liu et al., "Improved Baselines with Visual Instruction Tuning", CVPR 2024.

[12] **Qwen-VL** - Bai et al., "Qwen-VL: A Versatile Vision-Language Model", arXiv 2023.

---

# 第七部分：项目规划

## 7.1 时间规划

| 阶段 | 内容 | 时间 |
|------|------|------|
| Phase 1 | 代码框架搭建 + Baseline复现 (ATP-LLaVA) | 2周 |
| Phase 2 | 创新点1 (TCP) 实现与初步验证 | 2周 |
| Phase 3 | 创新点2 (深层引导) 实现与验证 | 2周 |
| Phase 4 | 创新点3 (PMS) 实现与验证 | 2周 |
| Phase 5 | 完整系统集成 + 主实验 | 2周 |
| Phase 6 | 消融实验 + 跨数据集实验 | 2周 |
| Phase 7 | 论文撰写 + 可视化 | 3周 |
| **总计** | | **15周** |

## 7.2 资源需求

| 资源 | 需求 |
|------|------|
| GPU | 8× A100 (80GB) 或等效 |
| 训练时间 | ~20 小时 (全部模块) |
| 存储 | ~500GB (模型+数据) |

## 7.3 风险与应对

| 风险 | 应对策略 |
|------|---------|
| TCP 预测不准 | 使用多种监督信号 + 对比学习 |
| Merge 引入噪声 | 设置相似度阈值 + 消融验证 |
| 训练不稳定 | 渐进式训练 + 学习率调度 |
| 计算资源不足 | 先在 7B 验证，再扩展 |

---

**文档版本**: Final v1.0
**创建日期**: 2025年2月
**目标会议**: AAAI 2026

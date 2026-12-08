# M5 优化研究报告

- 姓名/学号：马立博 / 525033910041
- 代码基线：`35003b7`（M4）；M5 不改模型和训练代码，只使用现成配置与实验产物
- 数据：`var/course_data`（非官方替代包，见 M4 报告）；`data_identity` = `e03d7c3162f3847b9c0fd1c041e8a3d2577b82304f329f53cd75bc4edb86b0e0`
- tokenizer SHA-256：`94108e40c485ba5e3729dd7d4944231f8b0d6bf1bdfdc3438a5463ef0f95afdb`

## 实现与版本

M5 选用 **RoPE / NoPE** 方向。模型代码已经提供 `use_rope` 开关：基线使用 RoPE，候选只把 `use_rope` 设为 `false`，其余模型结构和训练超参数逐项相同。M5 没有修改 `transformer_lab_code/` 或 `training_lab_code/`。

- 基线配置：`configs/m5_baseline.json`，`use_rope=true`
- 候选配置：`configs/m5_no_rope.json`，`use_rope=false`
- 配置差异核对：两份配置除 `description` 和 `model.use_rope` 外没有其他差异（`diff -u` 只显示这两处）。
- M5 专项测试：`pytest milestone_tests/test_m5.py`，5 passed（4 个开关组合的梯度检查：NoPE、无归一化、SiLU、权重共享；另 1 个 incomplete run 拒绝测试）。
- 最终验收：`python -m lab_tools.check m5 --submission var/m5_submission/submission.json`，结果见本文末尾。

## 假设与计划

**研究问题。** 在相同的小模型、数据和训练预算下，显式旋转位置编码（RoPE）是否比完全不使用位置编码（NoPE）得到更低的验证损失？

**动机。** NoPE 的注意力只有内容打分和因果 mask；因果 mask 让第 t 个 token 只能看前缀，但注意力本身对位置顺序没有显式表示。RoPE 把相对位移写进 Q/K 的内积，预期能帮助模型区分相邻 token 和较远 token，尤其是在需要局部语序的子词级语言建模中。反过来说，256 的上下文很短、训练 token 只有 40.96M，模型也可能仅靠内容与因果结构学到足够好的语言模型，因此 NoPE 不一定显著更差。

**预期。** 如果 RoPE 有效，baseline 的最终验证 loss 应低于 candidate；差距不需要很大，但应在同数据、同种子、同 token 预算下可复现。若两者接近或 NoPE 更好，应如实报告，不把一次短训练包装成确定结论。

**只改变什么。** 只改变 `model.use_rope`：true → false。RoPE 不引入可学习参数，因此两组的参数量应相同；NoPE 只是跳过 Q/K 旋转。

**固定条件。**
- 数据：同一份 `var/course_data`，同一 tokenizer，`data_identity` 相同。
- 模型：`V=10000, C=256, D=256, L=4, H=8, F=704`，SwiGLU，pre-norm，不共享 embedding。
- 训练：batch 8，梯度累积 4，context 256，每步 8,192 token；5000 步，共 40,960,000 token；max_lr 1e-3，min_lr 1e-4，warmup 100，cosine 5000 步；weight decay 0.01，grad clip 1.0，fp32，seed 42。
- 验证：每 100 步一次，`eval_batches=64`、`eval_batch_size=8`、`eval_context_length=256`，即每点 131,072 个验证 token；固定验证集前部窗口。
- 比较方式：**相同训练 token 数**。两组都完整跑满 5000 步，不按不同训练时长比较。

**主指标。** 最终验证 loss（以及 perplexity）。**次要指标。** 训练 loss、wall time、token/s、峰值 CUDA allocated memory、生成文本质量。

**停止条件。** 计划跑满 5000 步；若出现非有限 loss，训练入口会写入 `failure.json` 并停止，报告保留失败记录并解释原因。两组都正常跑完，没有提前停止，也没有 `failure.json`。

## 配置与结果

两组配置除 `use_rope` 和 `description` 外逐项相同。表中的时间是 `summary.json` 的 `wall_seconds`（从启动到结束，含训练、验证和保存）；吞吐是 `summary.json` 的 `tokens_per_second`；峰值显存是训练进程记录的 CUDA allocated 峰值（`peak_cuda_bytes`），不是 `nvidia-smi` 的整卡占用。

| 运行 | 改动 | 参数量 | 训练 tokens | 时间 | 验证 loss | 吞吐 | 峰值显存 |
|---|---|---:|---:|---:|---:|---:|---:|
| baseline | RoPE | 8,333,568 | 40,960,000 | 1701.02 s | 1.8528 | 24,079.6 token/s | 933,232,128 B (890.0 MiB) |
| candidate | NoPE | 8,333,568 | 40,960,000 | 1292.70 s | 1.9924 | 31,685.7 token/s | 932,838,912 B (889.6 MiB) |

baseline 的 1701.02 s 约为 28 分 21 秒，candidate 的 1292.70 s 约为 21 分 33 秒。最终验证 loss 的绝对差为 `1.9924 - 1.8528 = 0.1395`；以 NoPE 为分母，RoPE 低约 7.0%。perplexity 分别为 6.3779 和 7.3330，RoPE 低约 13.0%。两组参数量完全相同（8,333,568），峰值显存只差 393,216 B（约 0.04%），可以认为没有实际差异。

数据与验证条件：`data_identity` = `e03d7c3162f3847b9c0fd1c041e8a3d2577b82304f329f53cd75bc4edb86b0e0`；tokenizer SHA-256 = `94108e40c485ba5e3729dd7d4944231f8b0d6bf1bdfdc3438a5463ef0f95afdb`；每 100 步验证一次，每次 131,072 个验证 token，seed 42。两组都没有失败或提前停止。

学习过程（验证 loss）：

| 训练步 | baseline RoPE | candidate NoPE | NoPE − RoPE |
|---:|---:|---:|---:|
| 0 | 9.2300 | 9.2295 | -0.0005 |
| 500 | 2.6277 | 2.9953 | +0.3676 |
| 1000 | 2.3372 | 2.5687 | +0.2315 |
| 2500 | 2.0041 | 2.1710 | +0.1669 |
| 5000 | 1.8528 | 1.9924 | +0.1395 |

起点几乎相同，说明初始化与数据顺序一致；从 500 步开始 NoPE 一直更高，之后差距缓慢缩小但没有交叉。这个“差距缩小”很重要：它说明 40.96M token 的预算下不能断言 NoPE 永远差，只能说明在这个预算内 RoPE 收敛得更好。

曲线文件：`curve.svg`（横轴训练 token）与 `time_curve.svg`（横轴 wall time），都由 `python -m lab_tools.plot` 从两组的 `metrics.jsonl` 生成，包含两条验证曲线。

复现命令（在仓库根目录）：

```bash
.venv/bin/python -m lab_tools.train --config configs/m5_baseline.json --out var/m5_baseline
.venv/bin/python -m lab_tools.train --config configs/m5_no_rope.json --out var/m5_candidate
.venv/bin/python -m lab_tools.plot var/m5_baseline var/m5_candidate --out var/m5_submission/curve.svg --x tokens
.venv/bin/python -m lab_tools.plot var/m5_baseline var/m5_candidate --out var/m5_submission/time_curve.svg --x wall_seconds
```

## 生成比较

两组都用各自的最终 checkpoint（第 5000 步）生成，命令为 `python -m lab_tools.generate --checkpoint <run>/last.pt --data var/course_data --prompt "Once upon a time" --out <sample>.json --device cpu --max-new-tokens 128`；temperature=1.0、top_p=0.9、seed=42，完全相同的 prompt 和采样参数。两段文本都是 128 个新 token 被截断，不是遇到 EOS，因此末尾都不完整；这里原样列出，不挑选样本。

**baseline（RoPE）**

```text
Once upon a time, there was a little girl named Lily. She loved to help her mom cook. One day, she wanted to use a big bowl to mix the milk into something very important.
While she was building, something unexpected happened. The milk made her happy. She thought this was a good idea. She wanted to make a big bowl of milk. She had a lot of fun making the milk, even when it was hot outside.
But then, something unexpected happened. A little dog came running to see her. The dog saw the milk and thought it was a big bowl. The dog ate the milk and put it in its mouth
```

**candidate（NoPE）**

```text
Once upon a time, there was a little girl named Lily. She loved to help her mom cook. One day, her mom gave her a big, yummy food. Lily loved to play with her toys in her room. She took her toys and show to her mom.
At the house, Lily saw a picture of a dog. The dog looked sad. Lily wanted to help the dog, so she asked her mom, "Can I help you improve my dog?" Her mom said, "Yes, I can help you, but I am happy. I don't want to be your friend."
Lily went to her mom and said, "I
```

baseline 的文本基本围绕“Lily 帮妈妈做饭、狗喝牛奶”的 TinyStories 常见情节展开，局部有“building”这种与 cooking 不完全一致的词，但整体指代和因果链连贯。candidate 也保持了“Lily / 妈妈 / 狗”的人物和句式，但出现更明显的局部与全局错误：`a big, yummy food` 的量词/名词搭配不自然，`show to her mom` 缺少时态，`Can I help you improve my dog?` 的语义指向不清楚，妈妈回答“I am happy. I don't want to be your friend.”与前面的请求不衔接。两段都受 128 token 限制，不能把末尾截断当作模型失败；这里的比较只是单 prompt 下的定性观察。

## 解释与局限

**证据是否支持假设。** 在这个固定数据、模型、种子和 40,960,000 token 预算的实验中，证据支持“RoPE 比 NoPE 获得更低验证 loss”的假设：baseline 的 1.8528 低于 candidate 的 1.9924，绝对差 0.1395（约 7.0%），perplexity 从 7.3330 降到 6.3779（约 13.0%）。两组起点几乎相同，NoPE 从 500 步起持续更高，说明差距不是某一个验证点的偶然波动。

**可能的机制。** RoPE 在 Q/K 内积中显式编码相对位移，使注意力分数同时依赖“内容匹配”和“相对距离”；NoPE 只能靠内容匹配和因果 mask 间接推断顺序。对于子词级语言模型，局部语序（功能词、词尾、搭配）很重要，因此显式相对位置在短上下文内也可能带来收益。这个解释与“RoPE 在 500 步后就领先”一致，但本实验没有做注意力图或位置探针，不能把机制完全归因于某一层或某个头。

**为什么差距在缩小。** NoPE − RoPE 从 500 步的 0.3676 降到 5000 步的 0.1395；NoPE 仍在学习，若训练更久可能继续缩小。因此本实验能说明“在这个预算内 RoPE 更好”，不能说明“NoPE 在同等规模下永远更差”，也不能外推到更大模型或更长上下文。

**吞吐和显存。** candidate 的 wall time 比 baseline 少约 24.0%，tokens/s 高约 31.6%；但两组是先后运行，GPU 同时被桌面/其他进程共享，系统负载并不完全相同，因此这个差异不能全部归因于 RoPE。NoPE 确实少做了 Q/K 旋转，方向上是更省计算，但具体比例需要交替运行或隔离 GPU 的微基准才能确认。峰值显存几乎相同（约 890 MiB），说明 RoPE 的临时张量不是这个模型的主要显存开销；两组参数和激活结构相同，显存收益可忽略。

**局限。**
- 只有 1 个种子、每组 1 次运行，没有误差棒；不能估计种子间方差。
- 只训练 40,960,000 token（5000 步），模型 8.33M 参数，属于短预算小模型；结论不能直接外推到课程外的规模。
- 只用一个数据集和一个固定验证窗口；数据是非官方替代包（M4 报告已披露），可能与平台原包分布略有差异。
- 只用一个 prompt 和一组采样参数做生成比较；生成是随机过程，单条样本只能作为定性证据，不能替代验证 loss。
- 没有为 NoPE 单独调学习率、warmup 或 weight decay；如果 NoPE 的最优超参数不同，当前比较可能低估它。
- 没有做长度外推、注意力可视化或位置探针；“RoPE 的显式相对位置是收益来源”仍是机制假设，不是本实验直接证明的因果链。

**下一步最有价值的实验。** 先用 3 个以上种子重复当前两组并报告均值/方差；再把训练延长到 200M–500M token，观察差距是否继续缩小；同时做相同 wall-clock 预算的对照，并把 RoPE 的注意力计算单独微基准化，区分“表示更好”和“计算更贵/更省”的影响。若继续做位置编码方向，可以加入 ALiBi 或相对位置 bias 作为第三个对照，并在更长上下文上比较外推能力。

## 最终验收

已运行 `python -m lab_tools.check m5 --submission var/m5_submission/submission.json`：`91 passed in 47.78s`，最后输出“代码测试与实验产物检查均通过；结论质量由报告及演示验收。”

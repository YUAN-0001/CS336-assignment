# M4 实验报告

## 实现与版本

基线为 commit `2ababc2`（M3 报告）。M4 的修改位于工作区，尚未提交（按用户要求不执行 git commit / push）：

- `training_lab_code/data.py`：实现 S1 的 `get_batch`；
- `training_lab_code/student.py`：实现 S2 的 `train_step` 与 S3 的 `weighted_validation_loss`；
- `generation_lab_code/sampling.py`：实现 G1 `last_logits`、G2 温度概率、G3 nucleus 截断。

正确性验收命令：`python -m lab_tools.check m4`，结果 **86 passed**（含 M1–M3 回归与 M4 里程碑；无 skip、无 xfail）。实际训练使用 GPU（RTX 5060 Laptop，8 GB），PyTorch 2.11.0+cu130。

## 正确性

**输入/目标错一位。** `get_batch` 对每个起点 `s` 取 `x = data[s:s+T]`、`y = data[s+1:s+T+1]`。以课程 valid 数组开头为例：

- `x[0:5] = [117, 863, 492, 499, 266]`
- `y[0:5] = [863, 492, 499, 266, 322]`

`y` 正好是 `x` 左移一位，最后一个位置的目标是下一个 token；`x` 的第 `i` 个位置只能看到 `0..i`，不会看到 `y` 的第 `i` 个位置。

**固定 batch 过拟合。** 使用 demo 数据（词表 288，独立于正式课程数据），100 步把初始 loss `5.938405990600586` 降到 `0.0005151927471160889`（约 0.0087%），说明前向、交叉熵、反传和优化器更新能记住固定 batch。

**连续训练与恢复训练。** `var/m4_checks/verification.json` 记录连续与恢复两组 loss 均为 `5.789581298828125 / 5.653217792510986 / 5.585587978363037`，最大绝对差 **0.0**。恢复时从 checkpoint 读回模型参数、AdamW 的 `m`/`v`/步数、RNG 状态和已完成的 step/history，因此后续 batch 顺序与学习率日程都能接上。

**梯度累积与一次大 batch 对照。** 将 4 个 microbatch 的 loss 各除以 4 后反传，再统一裁剪、更新一次；与把 4 个 batch 拼成一个大 batch 相比，两组 loss 为 `2.694031` / `2.675585`，参数最大差 `5.96e-08`（float32 舍入量级），说明累积实现正确。

**实际排查的问题。** 最初 S2 写成 `clip_gradients(model, max_norm)`，而 `training_lab_code/optimizer.py:88` 的 `clip_gradients(parameters, ...)` 需要可迭代的参数集合，运行 `milestone_tests/test_m4.py::test_gradient_accumulation_matches_full_batch` 直接报 `TypeError: 'TransformerLM' object is not iterable`。修复为 `clip_gradients(model.parameters(), max_norm)`，并删掉 `student.py` 里重复的一次 `optimizer.zero_grad()`。证据是完整 traceback 指向 `optimizer.py:88`，修复后该用例通过。

## 短训练

**数据说明（重要）。** 平台原包 `var/course_data` 未发放，本机和公开网络都没有官方包。本次使用公开的 CS336 派生 TinyStories 10k 数据 `victorhu493/cs336-basics-collection`（README 明确 not official）：训练数组 541,540,844 个 uint16 token，valid 5,469,001 个 token；把其 Latin-1 `vocab.json` / `merges.json` 转成 `cs336-bpe-model-v1` 后，valid 前 243,506 个 token 与原始文本逐 token 对齐（只有 1 MB 截断处最后一个不完整 token 不同）。因此 `data_identity=e03d7c31...`，与官方包不同，不能冒充官方数据；如果之后拿到官方包，换 `--data` 路径重跑即可。

**配置与结果。** 模型为 `V=10000, C=256, D=256, L=4, H=8, F=704`，8,333,568 个参数；batch 8、梯度累积 4、context 256，共 500 步 = 500 × 8 × 4 × 256 = **4,096,000 token**；fp32，seed 42。验证每 100 步一次，每次 64 个 batch × 8 × 256 = 131,072 token。

- 初始验证 loss：`9.229994654655457`
- 最终验证 loss：`2.7982804998755455`
- perplexity：`16.4164`
- 墙钟：`105.18 s`（38,942 token/s）。首次 pilot 在 300 步被工具超时中断后续跑，端到端墙钟为 `159.95 s`；为公平比较，扩展实验重新完整跑了同一配置 500 步，最终验证 loss 与曲线完全一致。
- 峰值 CUDA 显存：`933,232,128 B`（约 890 MiB）
- 曲线：`curve.svg`，横轴为 token 数，点为 step 0/100/200/300/400/500 的验证 loss。

## 生成

固定 prompt 为 `Once upon a time`，tokenizer 编码为 `[430, 439, 259, 398]`；`temperature=1.0`、`top_p=0.9`、`seed=42`、`max_new_tokens=128`。实际生成 116 个 continuation token，在 EOS（id 256）处停止。生成文本开头为：

> Once upon a time, there was a big cloth that he loved to bake. The old shirt were very lonely and it had been well. ...

500 步、4.1M token 的模型只能学到局部搭配，文本不流畅是预期结果；M4 不要求生成流畅故事。采样时每轮只取最后一个位置的 logits（`logits[:, -1, :]`），除以温度后做 softmax，再按概率降序累计到 `top_p` 的最短前缀内重新归一化并 multinomial 采样；遇到 EOS 立即停止。生成长度超过 `context_length=256` 时，`generate` 使用滑动窗口，每轮只把最后 256 个 token 送入模型，位置从窗口起点重新编号，因此不是无限上下文，也没有 KV cache。

## 扩展：BF16 与梯度累积

M4 文档把 BF16 和不同梯度累积次数列为扩展。本节做这两项；KV cache、多样本并行生成、torch.compile 和大模型训练没有做。配置、日志和检查脚本都在 `var/m4_ext/`（被 `.gitignore` 忽略），没有改仓库代码。

### 梯度累积的正确性

在同一个随机种子下，用 1 层、16 维的小模型对同一个 batch 连做 3 步，比较“一次大 batch”和“k 个等大 microbatch”两条路径。两条路径都调用同一个 `train_step`，所以差异只来自累积顺序和浮点加法：

| 累积次数 k | 一次大 batch | loss 最大差 | 参数最大差 | 全部有限 |
|---:|---:|---:|---:|---|
| 1 | 4 | 0.0 | 0.0 | 是 |
| 2 | 8 | 4.77e-07 | 1.53e-07 | 是 |
| 4 | 16 | 1.19e-07 | 5.96e-08 | 是 |
| 8 | 32 | 2.98e-07 | 1.19e-07 | 是 |

最大差都在 float32 舍入量级，说明“每个 microbatch 的 loss 除以 k 再反传，最后统一裁剪和更新”与一次大 batch 在数学上等价。原始 JSON 在 `var/m4_ext/correctness.json`。

### 固定 token 预算的吞吐

为了只比较吞吐，不让 token 数成为变量，四组配置都训练 **4,096,000 token**：batch 8、context 256，更新步数分别为 2000/1000/500/250，对应累积次数 1/2/4/8。每组都在相同的 5 个验证点评估，因此墙钟包含验证和保存开销。

| 配置 | 更新步数 | 有效 batch | 墙钟 | token/s | 峰值显存 | 最终 val loss |
|---|---:|---:|---:|---:|---:|---:|
| fp32, accum 1 | 2000 | 8 | 130.55 s | 31,374.6 | 856.5 MiB | 2.532516 |
| fp32, accum 2 | 1000 | 16 | 115.26 s | 35,537.6 | 889.9 MiB | 2.609810 |
| fp32, accum 4 | 500 | 32 | 105.18 s | 38,942.2 | 890.0 MiB | 2.798280 |
| fp32, accum 8 | 250 | 64 | 103.41 s | 39,608.7 | 890.1 MiB | 3.102216 |

吞吐随累积次数增加而上升：accum 1 比 accum 4 慢 **19.4%**，因为优化器 step 和 Python 循环多 4 倍；accum 8 只比 accum 4 快 **1.7%**，说明到这个规模，减少更新次数的收益已经很小。accum 4 是吞吐和更新频率的折中点。

最终 val loss 不能直接用来排名这四个配置：它们虽然看过的 token 数相同，但优化器更新次数分别是 2000/1000/500/250，学习率日程长度也不同。accum 1 的 val 更低，主要是更新次数更多、有效 batch 更小、梯度噪声更大；accum 8 在 250 次更新内明显欠拟合。这个表只回答“同样 4.1M token 要跑多久”，不回答“哪种累积质量最好”；质量对照应固定更新步数或固定有效 batch 后另行比较。

### BF16

同一配置（500 步、accum 4、4.096M token）只把 `precision` 从 `fp32` 改成 `bf16`。前向使用 CUDA autocast，参数和 AdamW 状态仍是 FP32，梯度裁剪也在 FP32 下做。

- 单步前向对照：FP32 loss `3.8162205`，BF16 loss `3.8167546`，绝对差 `5.34e-04`，相对差 `1.40e-04`，两者都有限。
- 500 步完整训练：最终 val loss `2.798633`，FP32 为 `2.798280`，差 `0.000353`（约 `0.013%`）；最后一步 train loss 差 `0.000241`。
- 墙钟 `103.57 s` 对 `105.18 s`，吞吐 `39,548.4` 对 `38,942.2` token/s，只快 **1.56%**。
- 峰值显存 `857,923,072 B`（818.2 MiB）对 `933,232,128 B`（890.0 MiB），少 **8.07%**。

BF16 的速度提升很小，原因不是实现错误，而是这个模型太小（8.33M 参数）、序列只有 256，端到端时间还被验证、保存和数据搬运占掉一部分；BF16 主要降低了矩阵乘的显存和带宽，参数、优化器状态和大部分逐元素操作仍是 FP32。它的价值更多在显存：同样 batch 下峰值少约 72 MiB，给更大 batch 或更长上下文留了空间。所有 500 步都正常完成，没有 NaN/Inf。

### 扩展结论

- 梯度累积 1/2/4/8 与一次大 batch 的数值差都在 `3e-07` 以内，正确性没有问题。
- 固定 4.096M token 时，accum 1→4 的吞吐提升明显（约 24%），accum 4→8 只有 1.7%；本机继续增大累积次数收益有限。
- BF16 在这个小模型上只快 1.56%，但省 8.07% 峰值显存；如果目标是吞吐，应优先用更大的 batch/模型压满 GPU，而不是只切 BF16。

## 流程理解

`train_step` 的顺序是：先 `optimizer.zero_grad()`；对每个 microbatch 计算 `loss`，检查有限后执行 `(loss / n).backward()`；所有 microbatch 结束后只调用一次 `clip_gradients(model.parameters(), max_norm)` 和一次 `optimizer.step()`。关键不变量是：**梯度累积期间绝不清零、绝不更新参数，最终梯度等于各 microbatch 平均 loss 的梯度**。固定 batch 对照中参数最大差 `5.96e-08`，正是这个不变量的证据；若在 microbatch 之间清零或 step，等效 batch 大小和学习率都会改变。

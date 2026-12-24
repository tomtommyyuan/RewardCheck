# RewardCheck 中文快速开始

[English](../README.md) · [按训练框架查用法](frameworks.md) · [30 秒终端录屏](demo.cast) · [精确安装与测试](../CONTRIBUTING.md)

**在第一次参数更新前，用你自己的小批次检查训练信号。** 环境交互任务用数值关系出题。文本任务用你给出的回答和打分函数出题。其它训练框架可以直接交出训练循环里已有的数组。三条路径都能在 CPU 上离线执行，无需调用大模型。

## 跑一个真实示例

在仓库根目录选一条路径。安装依赖时需要联网。示例用 pytest 断言故障应当出现，接着修复并换批复跑。终端出现预期的 FAIL 后，整条测试应该通过。

### PPO 的奖励晚了一步

```bash
uv venv --python 3.11 .venv-sb3
uv pip install --python .venv-sb3/bin/python --torch-backend cpu '.[sb3]' pytest
.venv-sb3/bin/python -m pytest -q -s examples/test_pendulum.py
```

[完整代码](../examples/test_pendulum.py) 每次新建 Pendulum 环境，按工厂配置采集 8 步。在第一个 rollout 结束后，回调给下标 6 的奖励加了 1。此时 GAE 已经算完。报告指出 `env=0 t=6` 的实际优势比局部等式预期低 1。把修改移到 `_on_step` 后，两个种子都通过。

换成自己的工厂和回调时，每次都提供新对象。工具会关闭环境，提前退出可能跳过训练结束回调。训练过或从磁盘加载的模型也可以检查。

```python
from rewardcheck.sb3 import check_gae


def test_my_rollout():
    report = check_gae(make_model, callbacks=[make_callback()])
    assert report.ok, report
```

已在 SB3 2.0.0 到 2.9.2 上验证。支持使用标准 RolloutBuffer 的 on-policy 算法，包括 PPO、A2C、RecurrentPPO、TRPO 和 MaskablePPO，不限策略网络、向量环境和 wrapper。观测止于一份完整 rollout 的最后一个回调，核对未标准化的优势。奖励已经包含适用的超时补偿。位置指出局部等式矛盾，仍需排查奖励修改时机和回合边界。自定义 buffer 和 off-policy 算法会得到 UNKNOWN。

### 权重为零的指标也可能改变训练信号

```bash
uv venv --python 3.11 .venv-trl
uv pip install --python .venv-trl/bin/python --torch-backend cpu '.[trl]' pytest
.venv-trl/bin/python -m pytest -q -s examples/test_grpo.py
```

[完整代码](../examples/test_grpo.py) 中，主分是 `[1, 1, 0, None]`。格式指标给最后一项打了零分。TRL 1.6.0 及之后的版本会将这项纳入分组统计，四个优势一起改变。如果指标只做记录，可以让它在主分缺失时也返回 `None`。示例会验证这个修复。

```python
from rewardcheck.trl import check_grpo


def test_my_metric():
    report = check_grpo(
        examples, reward=reward, scale_rewards="group", monitor_only=format_metric
    )
    assert report.ok, report
```

- `examples` 是非空提示字符串到回答列表的字典。提示是对话消息列表时，改传 `(prompt, answers)` 二元组的列表。各组等长，每组至少两个不同回答，组内不能重复。每段文本最多 8,192 个 UTF-8 字节，保留 `<pad>` 与 `<eos>`。
- 打分函数接收 `prompts`、`completions` 和额外关键字，按顺序返回有限数值或 `None`。需要 `await` 时用 `async def` 声明。多个打分函数以列表传入，并用 `reward_weights` 给出权重。打分函数要读数据集的其它列时，传 `columns={"answer": [...]}`。传入监控项时会跑两次，主分漂移时无法归因。
- `scale_rewards` 显式选 `"none"`、`"group"` 或 `"batch"`。可加 `prefer=(prompt, 0, 2)` 声明第 0 条主分应严格高于第 2 条。未声明时，数学自洽的反向打分也可能通过。
- 已在 TRL 1.6.0 到 1.20.0、transformers 4.56.2 到 5.27.1 的 17 组版本组合上验证，限 GRPO、sum_then_normalize、beta 为零。使用固定回答、本地分词器和微型模型，核对实际到达 `compute_loss` 入口的数据。
- TRL 1.5.1 及更早的版本把没有任何分数的行按 0 分计入分组统计。打分函数返回 `None` 时，检查会在这些版本上 FAIL，报告的 note 会指出这个原因。

### 其它训练框架直接交数组

```python
from rewardcheck.gae import check_arrays


def test_my_own_loop():
    report = check_arrays(
        rewards=rewards, values=values, advantages=advantages,
        dones=dones, last_values=last_values, gamma=0.99, gae_lambda=0.95,
    )
    assert report.ok, report
```

在训练循环算完优势的位置把数组复制出来，列表、NumPy、JAX 数组和 Torch 张量都能直接传入。请在优势或回报转成 float16 或 bfloat16 前复制。把半精度张量拆成标量列表仍会得到 UNKNOWN。

[按训练框架查用法](frameworks.md) 列出了每种训练器的参数和对应的上游测试。接入时尤其要留意三个区别。

- PureJaxRL 的普通 PPO 用 `dones`，循环 PPO 用 `episode_starts` 和 `last_dones`。
- MAPPO 将并行环境和智能体展平成列。个体死亡后，队伍奖励仍可能传入该智能体的回报，不能直接拿损失函数的 `active_masks` 当作 GAE 的有效步掩码。
- NVIDIA NeMo RL 如果在计算均值和标准差时都排除当前回答，用 `rewardcheck.grpo.check_arrays`，设置 `baseline="leave_one_out", scale="leave_one_out", eps=1e-6`。若标准差使用整个组，改成 `scale="group"`。

GRPO 的 `mask` 只能包含布尔值或精确的 0 和 1。已打分的样本即使没有可见 token，仍会参与基线计算。至少有一组可见样本的预期优势能在数值容差外区分开，才可能得到 PASS。全被遮住时返回 UNKNOWN。

## 看懂报告

`report.ok` 只有在至少一项必测且全部通过时为真。坐标从零开始。查看 `report.findings` 可分别读取各项证据。

| 状态 | 下一步 |
|---|---|
| PASS | 在另一批样本上复跑，确认结论适用范围 |
| FAIL | 按坐标查期望值、实测值和差值，修复后保留回归用例 |
| UNKNOWN | 补足身份、数值分辨率、版本或配对证据 |
| ERROR | 检查参数、回调、采集和停止保护。设 `REWARDCHECK_DEBUG=1` 可以看到原始异常 |

已验证的平台包括 macOS arm64、Linux arm64 和 Linux x86-64。SB3 另在 MPS 和 [CUDA](../tests/compat/test_cuda.py) 上跑过 rollout。数组检查器能接收 CUDA 张量，数值比较在主机上执行。TRL 探针使用 CPU。

包本身和 SB3 路径覆盖 Python 3.10 到 3.14，TRL 路径覆盖 3.10、3.11 和 3.13。不在已验证范围内的版本仍会运行，报告会标注 `release outside the tested set`。请在独立测试进程使用可信的本地代码。回调和打分函数仍可能联网、写日志或改变外部状态。避免并发调用、长期运行的训练实例、共享环境和真实设备。通过只覆盖所选批次和观察点，无法据此判断梯度、训练收敛或模型质量。

[内部盲测](validation/README.md) · [计时原始值](benchmarks/README.md) · [检查原理](how-it-works.md) · [验证结果](validation/expansion.json)

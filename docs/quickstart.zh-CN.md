# RewardCheck 中文快速开始

[English](../README.md) · [30 秒终端录屏](demo.cast) · [精确安装与测试](../CONTRIBUTING.md)

**在第一次参数更新前，用你自己的小批次检查训练信号。** 环境交互任务用数值关系出题。文本任务用你给出的回答和打分函数出题。两条路径都能在 CPU 上离线执行，无需调用大模型。

## 跑一个真实示例

在仓库根目录选一条路径。安装依赖时需要联网。示例用 pytest 断言故障应当出现，接着修复并换批复跑。终端出现预期的 FAIL 后，整条测试应该通过。

### PPO 的奖励晚了一步

```bash
uv venv --python 3.11 .venv-sb3
uv pip install --python .venv-sb3/bin/python --torch-backend cpu '.[sb3]' pytest
.venv-sb3/bin/python -m pytest -q -s examples/test_pendulum.py
```

[完整代码](../examples/test_pendulum.py) 每次新建 Pendulum 环境，按工厂配置采集 8 步。在第一个 rollout 结束后，回调给下标 6 的奖励加了 1。此时 GAE 已经算完。报告指出 `env=0 t=6` 的实际优势比局部等式预期低 1。把修改移到 `_on_step` 后，两个种子都通过。

换成自己的工厂和回调时，每次都提供新对象。工具会关闭环境，提前退出可能跳过训练结束回调。

```python
from rewardcheck.sb3 import check_gae


def test_my_rollout():
    report = check_gae(make_model, callbacks=[make_callback()])
    assert report.ok, report
```

支持 SB3 2.7.0 的标准 PPO 和 A2C，限 MlpPolicy、DummyVecEnv、普通 RolloutBuffer。可有多个环境。观测止于首份完整 rollout 的最后一个回调，核对未标准化的优势。奖励已经包含适用的超时补偿。位置指出局部等式矛盾，仍需排查奖励修改时机和回合边界。

### 权重为零的指标也可能改变训练信号

```bash
uv venv --python 3.11 .venv-trl
uv pip install --python .venv-trl/bin/python --torch-backend cpu '.[trl]' pytest
.venv-trl/bin/python -m pytest -q -s examples/test_grpo.py
```

[完整代码](../examples/test_grpo.py) 中，主分是 `[1, 1, 0, None]`。格式指标给最后一项打了零分。固定版本的 TRL 会将这项纳入分组统计，四个优势一起改变。如果指标只做记录，可以让它在主分缺失时也返回 `None`。示例会验证这个修复。

```python
from rewardcheck.trl import check_grpo


def test_my_metric():
    report = check_grpo(
        examples, reward=reward, scale_rewards="group", monitor_only=format_metric
    )
    assert report.ok, report
```

- `examples` 是非空提示字符串到回答列表的字典。各组等长，每组至少两个不同回答，组内不能重复。每段文本最多 512 个 UTF-8 字节，保留 `<pad>` 与 `<eos>`。
- 同步打分函数接收 `prompts`、`completions` 和额外关键字，按顺序返回有限数值或 `None`。传入监控项时会跑两次，主分漂移时无法归因。
- `scale_rewards` 显式选 `"none"` 或 `"group"`。可加 `prefer=(prompt, 0, 2)` 声明第 0 条主分应严格高于第 2 条。未声明时，数学自洽的反向打分也可能通过。
- 限 TRL 1.20.0、Transformers 5.27.1、GRPO、sum_then_normalize、beta 为零、主分权重 1、监控权重 0。使用固定回答、本地分词器和微型模型，核对实际到达 `compute_loss` 入口的数据。

## 看懂报告

`report.ok` 只有在至少一项必测且全部通过时为真。坐标从零开始。查看 `report.findings` 可分别读取各项证据。

| 状态 | 下一步 |
|---|---|
| PASS | 在另一批样本上复跑，确认结论适用范围 |
| FAIL | 按坐标查期望值、实测值和差值，修复后保留回归用例 |
| UNKNOWN | 补足身份、数值分辨率、版本或配对证据 |
| ERROR | 检查参数、回调、采集和停止保护 |

已验证的平台为 macOS arm64 和 Linux arm64，Python 3.11，单进程 CPU。请在独立测试进程使用可信的本地代码。回调和打分函数仍可能联网、写日志或改变外部状态。避免并发调用、长期运行的训练实例、共享环境和真实设备。通过只覆盖所选批次和观察点，无法据此判断梯度、训练收敛或模型质量。

[内部盲测](validation/README.md) · [计时原始值](benchmarks/README.md) · [检查原理](how-it-works.md)

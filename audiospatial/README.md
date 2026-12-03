# audiospatial

## 题面（可直接粘贴）

空间化（HRTF 简化 + 距离衰减 + 多声源混音）。约束：必须按方位角插值左右耳延迟与增益，耳间时间差与解析式 ≤1 采样、耳间电平差 ≤0.1 dB（可测）；距离衰减与 1/d 成比例（≤1e-9）；多声源混音必须按能量相加且不削波（可测）；声源在正前方时左右耳必须等幅（≤1e-9）；100 万样本不超过 800 ms；非法方位角与非法距离可区分报错。 工作目录为仓库内的 audiospatial/。 验收：cd audiospatial && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd audiospatial && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：音视频处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖

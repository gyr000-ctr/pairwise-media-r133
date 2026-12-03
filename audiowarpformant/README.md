# audiowarpformant

## 题面（可直接粘贴）

共振峰弯曲（谱包络分离 + 弯曲映射 + 重建）。约束：必须用倒谱平滑分离包络与激励并按弯曲函数重映射包络，重建后包络与目标包络差 ≤1e-6；弯曲因子为 1 时恒等（≤1e-9）；弯曲必须单调且保持包络峰值顺序（可测）；重建后激励不变（相关 ≥0.99，可测）；100 万样本不超过 900 ms；非法弯曲因子与非法平滑阶数可区分报错。 工作目录为仓库内的 audiowarpformant/。 验收：cd audiowarpformant && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd audiowarpformant && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：音视频处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖

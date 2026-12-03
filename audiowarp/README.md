# audiowarp

## 题面（可直接粘贴）

变调（相位声码器 + 音高标记 + 重采样）。约束：必须用音高标记做相位锁定后再按比例重采样，变调后基频与目标比误差 ≤0.5%（可测）；变调比为 1 时逐样本一致（≤1e-6）；音高标记必须单调递增（逐对可测）；重采样必须用三次插值且与解析式 ≤1e-6；100 万样本不超过 900 ms；非法变调比与非法帧长可区分报错。 工作目录为仓库内的 audiowarp/。 验收：cd audiowarp && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd audiowarp && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：音视频处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖

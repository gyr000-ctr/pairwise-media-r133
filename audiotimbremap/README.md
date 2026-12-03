# audiotimbremap

## 题面（可直接粘贴）

音色映射（谱包络重采样 + 亮度补偿 + 能量归一）。约束：必须把源包络按目标包络的频带重采样并做亮度补偿，映射后包络与目标累计差 ≤1e-6；映射必须保持单调且端点对齐（≤1e-9）；能量归一后总能量与输入差 ≤1%（可测）；恒等映射必须逐样本一致（≤1e-9）；100 万样本不超过 800 ms；非法频带数与非法映射表可区分报错。 工作目录为仓库内的 audiotimbremap/。 验收：cd audiotimbremap && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd audiotimbremap && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：音视频处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖

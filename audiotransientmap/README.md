# audiotransientmap

## 题面（可直接粘贴）

瞬态映射（瞬态检测 + 时间扭曲 + 能量守恒）。约束：必须检测源瞬态并按目标瞬态位置做分段线性时间扭曲，扭曲后瞬态位置与目标差 ≤1 采样（可测）；非瞬态段必须按比例伸缩且总长与解析式 ≤1e-12；扭曲必须单调（不得折叠，可测）；总能量与输入差 ≤1%（可测）；100 万样本不超过 900 ms；非法瞬态表与非法目标长度可区分报错。 工作目录为仓库内的 audiotransientmap/。 验收：cd audiotransientmap && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd audiotransientmap && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：音视频处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖

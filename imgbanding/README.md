# imgbanding

## 题面（可直接粘贴）

色带消除（抖动 + 误差扩散）。约束：抖动噪声幅度与位深匹配且均值为 0（≤1e-9）；误差扩散后局部均值与原图差 ≤1/255；伪轮廓度量（相邻梯度跳变数）下降 ≥50%；强度 0 时恒等（≤1e-12）；100 万像素不超过 700 ms；非法位深可区分报错。 工作目录为仓库内的 imgbanding/。 验收：cd imgbanding && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgbanding && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖

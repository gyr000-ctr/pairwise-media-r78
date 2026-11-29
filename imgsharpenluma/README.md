# imgsharpenluma

## 题面（可直接粘贴）

亮度域锐化（保色相）。约束：只在亮度通道锐化，chroma 严格不变（≤1e-12）；锐化后亮度过冲不超过上限（可测）；强度 0 恒等；输出钳制后色相偏移 ≤0.5 度；100 万像素不超过 600 ms；非法强度可区分报错。 工作目录为仓库内的 imgsharpenluma/。 验收：cd imgsharpenluma && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgsharpenluma && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖

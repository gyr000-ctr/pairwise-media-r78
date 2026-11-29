# imgpalette

## 题面（可直接粘贴）

调色板量化（中位切分 + 抖动）。约束：中位切分结果与暴力 k-means 的 SSE 差 ≤10%；调色板大小可配且色调数 ≤ 请求值；量化误差随调色板增大单调下降；抖动后平均色偏 ≤1/255；100 万像素不超过 900 ms；非法调色板大小可区分报错。 工作目录为仓库内的 imgpalette/。 验收：cd imgpalette && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgpalette && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖

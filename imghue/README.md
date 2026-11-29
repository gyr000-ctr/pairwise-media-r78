# imghue

## 题面（可直接粘贴）

色相旋转（色相环 + 色域回压）。约束：旋转角与 HSV 色相环一致（≤1e-9）；旋转 360 度往返恒等（≤1e-9）；超色域时按比例回压且保持明度与饱和度排序（可测）；旋转不改明度（≤1e-6）；100 万像素不超过 600 ms；非法角度可区分报错。 工作目录为仓库内的 imghue/。 验收：cd imghue && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imghue && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖

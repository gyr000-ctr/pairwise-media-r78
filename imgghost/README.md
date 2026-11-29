# imgghost

## 题面（可直接粘贴）

压缩伪影抑制（去块 + 去振铃）。约束：只在块边界与强边缘邻域处理（掩码可测且面积占比 ≤30%）；块内平坦区逐像素不变（≤1e-12）；振铃抑制后过冲降低 ≥40% 而边缘位置不移动（≤0.5 像素）；100 万像素不超过 800 ms；非法强度可区分报错。 工作目录为仓库内的 imgghost/。 验收：cd imgghost && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgghost && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖

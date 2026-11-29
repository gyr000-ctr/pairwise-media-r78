"""imgghost 核心 API：压缩伪影抑制（去块 + 去振铃），仅使用 Python 标准库。

处理策略：
1. 掩码（mask）只覆盖 block x block 块边界上存在梯度的像素，
   以及强边缘的 1 像素邻域；掩码面积通过梯度直方图 O(n) 裁剪保证 <= 30%。
2. 掩码内像素使用对称 3x3 高斯加权（和为 16）做边缘保持平滑，
   对称核不会移动边缘位置，strength 控制混合比例。
3. 掩码外像素逐像素原样返回（平坦块内严格不变）。
"""

import math

# 掩码面积硬上限（题面要求 <= 30%）
_MAX_COVERAGE = 0.3
# 强边缘判定的最小梯度（输入域约定为 [0, 1]）
_EDGE_FLOOR = 0.05
# 强边缘梯度相对全图最大梯度的比例
_EDGE_RATIO = 0.1
# 梯度直方图桶数
_BUCKETS = 1024
# 3x3 高斯权重（行优先），总和 16
_GW = (1.0, 2.0, 1.0, 2.0, 4.0, 2.0, 1.0, 2.0, 1.0)
_INV16 = 0.0625

_abs = abs
_isinstance = isinstance
_isfinite = math.isfinite


class Ghost:
    """压缩伪影抑制器。

    Parameters
    ----------
    strength: float
        抑制强度，必须为有限非负实数；0 表示不处理。
    block: int
        压缩块边长（像素），必须为正整数。
    """

    def __init__(self, strength, block):
        if _isinstance(strength, bool) or not _isinstance(strength, (int, float)):
            raise ValueError("strength 必须为数值类型")
        if not _isfinite(strength) or strength < 0.0:
            raise ValueError("strength 必须为有限非负实数")
        if _isinstance(block, bool) or not _isinstance(block, int) or block <= 0:
            raise ValueError("block 必须为正整数")
        self.strength = float(strength)
        self.block = block
        # 混合比例限制在 [0, 1]，避免外推破坏取值范围
        self._blend = self.strength if self.strength < 1.0 else 1.0

    # ------------------------------------------------------------------
    # 输入校验与展平
    # ------------------------------------------------------------------
    def _flatten(self, image):
        """校验二维图像并返回 (flat_padded, w, h)。

        校验与填充合并为单遍；边缘复制 1 像素边距，邻域访问免边界判断。
        """
        if not _isinstance(image, list) or len(image) == 0:
            raise ValueError("image 必须为非空二维列表")
        w = None
        for row in image:
            if not _isinstance(row, list) or len(row) == 0:
                raise ValueError("image 的每一行必须为非空列表")
            if w is None:
                w = len(row)
            elif len(row) != w:
                raise ValueError("image 必须为矩形（各行长度一致）")

        h = len(image)
        pw = w + 2
        flat = [0.0] * ((h + 2) * pw)
        for y in range(h):
            src = image[y]
            base = (y + 1) * pw + 1
            for x in range(w):
                v = src[x]
                if _isinstance(v, bool) or not _isinstance(v, (int, float)):
                    raise ValueError("图像像素必须为数值")
                if not _isfinite(v):
                    raise ValueError("图像像素不能为 NaN 或无穷大")
                flat[base + x] = float(v)
        # 上下边（边缘复制）
        for x in range(w):
            flat[x + 1] = flat[pw + x + 1]
            flat[(h + 1) * pw + x + 1] = flat[h * pw + x + 1]
        # 左右边及四角
        for y in range(h + 2):
            base = y * pw
            flat[base] = flat[base + 1]
            flat[base + pw - 1] = flat[base + pw - 2]
        return flat, w, h

    # ------------------------------------------------------------------
    # 掩码
    # ------------------------------------------------------------------
    def _compute_mask(self, flat, w, h):
        """返回一维 bytearray（内部像素行优先，1 表示需要处理）。"""
        b = self.block
        pw = w + 2
        n = w * h
        abs_ = _abs

        # 块边界列/行标记（模运算只做 w+h 次）
        col_bound = bytearray(w)
        for x in range(b - 1, w, b):
            col_bound[x] = 1
        row_bound = bytearray(h)
        for y in range(b - 1, h, b):
            row_bound[y] = 1

        # 梯度幅度（四邻域最大绝对差），同时记录最大梯度
        grad = [0.0] * n
        max_g = 0.0
        idx = 0
        p = pw + 1
        for y in range(h):
            q = p
            for x in range(w):
                v = flat[q]
                d = abs_(v - flat[q - 1])
                d2 = abs_(v - flat[q + 1])
                if d2 > d:
                    d = d2
                d2 = abs_(v - flat[q - pw])
                if d2 > d:
                    d = d2
                d2 = abs_(v - flat[q + pw])
                if d2 > d:
                    d = d2
                grad[idx] = d
                if d > max_g:
                    max_g = d
                q += 1
                idx += 1
            p += pw

        # 强边缘阈值（自适应，带地板值）
        thr = _EDGE_FLOOR
        adaptive = _EDGE_RATIO * max_g
        if adaptive > thr:
            thr = adaptive

        # 强边缘标记（带填充坐标，供膨胀查询）
        edge_pad = bytearray(len(flat))
        idx = 0
        p = pw + 1
        for y in range(h):
            q = p
            for x in range(w):
                if grad[idx] >= thr:
                    edge_pad[q] = 1
                q += 1
                idx += 1
            p += pw

        # 候选像素：强边缘 1 像素邻域，或块边界上有梯度的像素。
        # 同时记录梯度直方图桶（用于 O(n) 面积裁剪）。
        mask = bytearray(n)
        bucket = [0] * n
        hist = [0] * _BUCKETS
        cand = []
        scale = (_BUCKETS - 1) / max_g if max_g > 0.0 else 0.0
        idx = 0
        p = pw + 1
        for y in range(h):
            rb = row_bound[y]
            q = p
            for x in range(w):
                g = grad[idx]
                near_edge = (
                    edge_pad[q - pw - 1] or edge_pad[q - pw] or edge_pad[q - pw + 1]
                    or edge_pad[q - 1] or edge_pad[q] or edge_pad[q + 1]
                    or edge_pad[q + pw - 1] or edge_pad[q + pw] or edge_pad[q + pw + 1]
                )
                if near_edge or ((rb or col_bound[x]) and g > 0.0):
                    mask[idx] = 1
                    bk = int(g * scale)
                    if bk >= _BUCKETS:
                        bk = _BUCKETS - 1
                    bucket[idx] = bk
                    hist[bk] += 1
                    cand.append(idx)
                q += 1
                idx += 1
            p += pw

        # 面积裁剪：超过 30% 时按梯度桶保留最大的 cap 个（同桶按光栅序）
        cap = int(_MAX_COVERAGE * n)
        n_cand = len(cand)
        if n_cand > cap:
            acc = 0
            cut = 0
            for bk in range(_BUCKETS - 1, -1, -1):
                c = hist[bk]
                if acc + c >= cap:
                    cut = bk
                    break
                acc += c
            new_mask = bytearray(n)
            kept = 0
            for i in cand:
                if bucket[i] > cut:
                    new_mask[i] = 1
                    kept += 1
            remaining = cap - kept
            if remaining > 0:
                for i in cand:
                    if bucket[i] == cut:
                        new_mask[i] = 1
                        remaining -= 1
                        if remaining == 0:
                            break
            mask = new_mask
        return mask

    def mask(self, image):
        """返回与图像同尺寸的二维掩码（0/1 整数列表）。"""
        flat, w, h = self._flatten(image)
        m = self._compute_mask(flat, w, h)
        return [[int(m[y * w + x]) for x in range(w)] for y in range(h)]

    def mask_coverage(self, image):
        """掩码面积占比（float, [0, 1]）。"""
        flat, w, h = self._flatten(image)
        m = self._compute_mask(flat, w, h)
        return float(sum(m)) / float(w * h)

    # ------------------------------------------------------------------
    # 抑制
    # ------------------------------------------------------------------
    def apply(self, image):
        """对图像执行去块/去振铃，返回新的二维列表，不修改输入。"""
        flat, w, h = self._flatten(image)
        mask = self._compute_mask(flat, w, h)
        blend = self._blend
        pw = w + 2
        gw = _GW

        out = [0.0] * (w * h)
        idx = 0
        p = pw + 1
        for y in range(h):
            q = p
            for x in range(w):
                v = flat[q]
                if mask[idx] and blend > 0.0:
                    # 对称 3x3 高斯，展开以减少循环开销
                    f = (
                        flat[q - pw - 1] * gw[0]
                        + flat[q - pw] * gw[1]
                        + flat[q - pw + 1] * gw[2]
                        + flat[q - 1] * gw[3]
                        + v * gw[4]
                        + flat[q + 1] * gw[5]
                        + flat[q + pw - 1] * gw[6]
                        + flat[q + pw] * gw[7]
                        + flat[q + pw + 1] * gw[8]
                    ) * _INV16
                    r = v + blend * (f - v)
                    # 仅对处理过的像素钳制到 [0, 1]
                    if r < 0.0:
                        r = 0.0
                    elif r > 1.0:
                        r = 1.0
                    out[idx] = r
                else:
                    # 掩码外逐像素原样
                    out[idx] = v
                q += 1
                idx += 1
            p += pw

        return [out[y * w:(y + 1) * w] for y in range(h)]

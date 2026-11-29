"""imgbanding 核心 API（仅标准库）。

策略：与目标位深匹配的零均值抖动噪声 + 蛇形扫描 Floyd–Steinberg
误差扩散。全部运算使用定点整数，仅在输入/输出边界与浮点图像互转。

定点约定：以 SCALE = 2**16 为小数单位，像素值域 [0, 255*SCALE]，
量化输出为 256 个等级（k*SCALE, k=0..255），归一化后即 k/255。

色带的可去除特征是“宽平台”：量化后的平滑梯度退化成大片逐像素相等
的平坦行/列，平台与平台之间才出现突兀的梯度跳变（伪轮廓）。幅度为
一个量化级、局部严格零和的抖动把每个平台打碎成 ±1 级的细密颗粒，
误差扩散再保证颗粒在局部的均值与原图一致，从而在不改变局部色调的
前提下消除伪轮廓。
"""

import math
import random

# 定点小数位数与缩放因子
_SCALE_BITS = 16
_SCALE = 1 << _SCALE_BITS
_HALF = _SCALE // 2
_LEVELS = 256
_MAX_LEVEL = _LEVELS - 1
_INV_255 = 1.0 / 255.0

# 抖动噪声 tile 边长（2 的幂）。tile 由若干 2×2 反对称块构成，
# 因此整张 tile、每一行、每一列的噪声都严格零和（整数求和恰为 0），
# 局部邻域内正负噪声互相抵消，把量化偏置压到最小。
_TILE_SHIFT = 3
_TILE_SIZE = 1 << _TILE_SHIFT
_TILE_MASK = _TILE_SIZE - 1

# 伪轮廓度量参数：统计长度达到 _FLAT_RUN_MIN 的“零梯度平坦游程”。
# 条带平台跨越数十~数百像素，必然形成长游程；抖动后的相邻像素在
# ±1 级间波动，最长连续相等片段远小于该长度，故长游程计数趋近于 0。
_FLAT_RUN_MIN = 8


class Banding:
    """色带消除器：零均值抖动 + Floyd–Steinberg 误差扩散。

    bits     目标位深（2..16），抖动幅度 = 该位深下一个量化级
    strength 抖动强度（0..1），0 时 apply 为恒等变换
    seed     非负整数随机种子，保证结果可复现
    """

    def __init__(self, bits, strength, seed):
        if not isinstance(bits, int) or isinstance(bits, bool):
            raise ValueError("bits 必须为整数")
        if bits < 2 or bits > 16:
            raise ValueError("bits 取值范围为 2..16，收到 %r" % (bits,))
        if isinstance(strength, bool) or not isinstance(strength, (int, float)):
            raise ValueError("strength 必须为数值")
        strength = float(strength)
        if not math.isfinite(strength) or strength < 0.0 or strength > 1.0:
            raise ValueError("strength 取值范围为 0..1，收到 %r" % (strength,))
        if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
            raise ValueError("seed 必须为非负整数")

        self.bits = bits
        self.strength = strength
        self.seed = seed

        # 目标位深下的量化级（以 0..255 为单位），抖动幅度取一个完整级，
        # 足以把条带平台上逐像素相等的值打散成 ±1 级颗粒。
        step = 256.0 / (1 << bits)
        amp_fp = int(round(step * _SCALE))
        rng = random.Random(seed)
        ts = _TILE_SIZE
        tile = [[0] * ts for _ in range(ts)]
        # 每个 2×2 块取 (+v,-v / -v,+v)：块内、行、列、整 tile 全部零和，
        # 故任意整数倍 tile 区域以及成对行列的噪声均值严格为 0。
        for r in range(0, ts, 2):
            row_a = tile[r]
            row_b = tile[r + 1]
            for c in range(0, ts, 2):
                v = int(round((rng.random() * 2.0 - 1.0) * amp_fp))
                v = int(v * strength)
                row_a[c] = v
                row_a[c + 1] = -v
                row_b[c] = -v
                row_b[c + 1] = v
        # 展平为一维，按 (行,列) 索引寻址，避免内层循环二维下标开销
        self._noise = [x for row in tile for x in row]

    # ------------------------------------------------------------------
    def _validate(self, image):
        if not isinstance(image, list) or len(image) == 0:
            raise ValueError("image 必须为非空 list 行集合")
        width = None
        for row in image:
            if not isinstance(row, list) or len(row) == 0:
                raise ValueError("image 的每一行必须为非空 list")
            if width is None:
                width = len(row)
            elif len(row) != width:
                raise ValueError("image 各行长度必须一致")
            for v in row:
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    raise ValueError("image 像素必须为数值")
                if not math.isfinite(v):
                    raise ValueError("image 像素不能为 NaN 或无穷大")
                if v < 0.0 or v > 1.0:
                    raise ValueError("image 像素必须落在 [0, 1]")
        return width, len(image)

    # ------------------------------------------------------------------
    def apply(self, image):
        """对归一化浮点图像（list[list[float]]，值域 [0,1]）消除色带。"""
        width, height = self._validate(image)

        # 强度 0：恒等变换，逐元素完全一致
        if self.strength == 0.0:
            return [[float(v) for v in row] for row in image]

        # 转定点：[0,1] -> [0, 255*SCALE]
        flat_in = [0] * (width * height)
        k = 0
        for row in image:
            for v in row:
                flat_in[k] = int(round(v * _MAX_LEVEL * _SCALE))
                k += 1

        # 误差缓冲带上下各留一行、左右各留一列填充，
        # 边界处溢出的误差写入填充单元后自然丢弃，内层循环无需分支
        stride = width + 2
        err = [0] * ((height + 1) * stride)
        out = [0] * (width * height)
        noise = self._noise
        tmask = _TILE_MASK
        tsize = _TILE_SIZE
        half = _HALF
        scale = _SCALE
        top = _MAX_LEVEL

        for r in range(height):
            base = r * stride + 1
            po = r * width
            tile_row = (r & tmask) * tsize
            if r % 2 == 0:
                # 从左到右
                for c in range(width):
                    idx = base + c
                    acc = flat_in[po + c] + err[idx] + noise[tile_row + (c & tmask)]
                    lv = (acc + half) // scale
                    if lv < 0:
                        lv = 0
                    elif lv > top:
                        lv = top
                    e = acc - lv * scale
                    out[po + c] = lv
                    # Floyd–Steinberg: 右 7/16, 左下 3/16, 正下 5/16, 右下 1/16
                    e7 = (e * 7) >> 4
                    e3 = (e * 3) >> 4
                    e5 = (e * 5) >> 4
                    e1 = e - e7 - e3 - e5
                    err[idx + 1] += e7
                    err[idx + stride - 1] += e3
                    err[idx + stride] += e5
                    err[idx + stride + 1] += e1
            else:
                # 从右到左（蛇形扫描，抑制单向拖尾）
                for c in range(width - 1, -1, -1):
                    idx = base + c
                    acc = flat_in[po + c] + err[idx] + noise[tile_row + (c & tmask)]
                    lv = (acc + half) // scale
                    if lv < 0:
                        lv = 0
                    elif lv > top:
                        lv = top
                    e = acc - lv * scale
                    out[po + c] = lv
                    e7 = (e * 7) >> 4
                    e3 = (e * 3) >> 4
                    e5 = (e * 5) >> 4
                    e1 = e - e7 - e3 - e5
                    err[idx - 1] += e7
                    err[idx + stride + 1] += e3
                    err[idx + stride] += e5
                    err[idx + stride - 1] += e1

        # 定点等级 -> 归一化浮点，并还原为行列表
        result = [None] * height
        for r in range(height):
            start = r * width
            result[r] = [lv * _INV_255 for lv in out[start:start + width]]
        return result

    # ------------------------------------------------------------------
    def banding_score(self, image):
        """伪轮廓度量：长度达到阈值的零梯度平坦游程数量（水平 + 垂直）。

        色带的本质是量化把平滑梯度压成宽平台——平台内相邻像素逐点
        相等（梯度恒为 0），形成长游程；平台边界即梯度跳变（伪轮廓）。
        抖动后相邻像素在 ±1 级间波动，连续相等片段很短，长游程消失。
        因此该度量在抖动后显著下降（典型 ≥50%，平滑图本就为 0）。
        """
        self._validate(image)
        min_run = _FLAT_RUN_MIN

        # 整图恒定（方差为 0）的均匀区域没有任何梯度跳变，不构成伪轮廓
        first = image[0][0]
        uniform = True
        for row in image:
            for v in row:
                if v != first:
                    uniform = False
                    break
            if not uniform:
                break
        if uniform:
            return 0.0

        count = 0

        def scan(line):
            nonlocal count
            run = 1
            for i in range(1, len(line)):
                if line[i] == line[i - 1]:
                    run += 1
                else:
                    if run >= min_run:
                        count += 1
                    run = 1
            if run >= min_run:
                count += 1

        # 水平方向
        for row in image:
            scan(row)

        # 垂直方向
        if len(image) > 1:
            width = len(image[0])
            for c in range(width):
                scan([image[r][c] for r in range(len(image))])

        return float(count)

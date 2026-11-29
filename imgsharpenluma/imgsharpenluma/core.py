"""imgsharpenluma 核心 API：亮度域锐化（保色相），仅使用 Python 标准库。

颜色模型
--------
采用 Rec.709 亮度（权重和为 1）::

    Y  = 0.2126 * R + 0.7152 * G + 0.0722 * B
    Cb = (B - Y) / (2 * (1 - Kb))
    Cr = (R - Y) / (2 * (1 - Kr))

锐化只更新 ``Y``：给同一像素的 R/G/B 加上同一个亮度增量 ``d``。原始色差
``(R - Y, G - Y, B - Y)`` 因此逐位保留，chroma 变化为 0（远小于 1e-12）。

锐化与过冲
----------
对每个像素做 unsharp mask::

    d = amount * (Y - box_blur(Y, radius))

随后把 ``d`` 限制到 ``[-clamp, +clamp]``，即亮度绝对改变不超过 ``clamp``。
由于像素原亮度必落在任一局部窗口之内，``|d| <= clamp`` 同时保证相对局部
窗口的亮度过冲也不超过 ``clamp``，可由 :meth:`SharpenLuma.overshoot` 度量。

保持色相
--------
在把 ``d`` 作用到 R/G/B 之前，先收缩到「保持原色差时三个通道仍落在 [0,1]」
的可行区间。因此重建结果天然在色域内，不需要靠逐通道硬裁剪，钳制后的色相
偏移为 0（无彩色像素除外，其色相本无定义）。通道上仅保留一个针对浮点舍入
的 [0,1] 保护。

单色与图像
----------
``apply`` / ``hue_delta`` / ``overshoot`` 同时接受：

* 单个颜色 ``(r, g, b)``：单像素没有空域邻域，锐化为恒等；
* 图像：``H x W`` 的 RGB 三元组二维列表（也接受一行颜色的扁平列表）。

非法参数抛出 :class:`InvalidParameter`（``ValueError`` 子类），其 ``field``
属性标明出错字段（``radius`` / ``amount`` / ``clamp`` / ``rgb`` / ``image``），
便于区分不同类型的非法输入。
"""

from __future__ import annotations

import math
from itertools import accumulate

__all__ = ["SharpenLuma", "InvalidParameter"]

_KR = 0.2126
_KG = 0.7152
_KB = 0.0722
# 0.2126 + 0.7152 + 0.0722 == 1.0
_CB_SCALE = 2.0 * (1.0 - _KB)  # 1.8556
_CR_SCALE = 2.0 * (1.0 - _KR)  # 1.5748


class InvalidParameter(ValueError):
    """非法参数。

    ``field`` 保存出错字段名（``radius`` / ``amount`` / ``clamp`` / ``rgb`` /
    ``image``），从而不同类型的非法输入可以被区分处理。
    """

    def __init__(self, field, value, reason):
        self.field = field
        self.value = value
        self.reason = reason
        super().__init__("{} {}: {!r}".format(field, reason, value))


def _as_real(field, value):
    """校验并返回有限实数（排除 bool）。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidParameter(field, value, "必须是实数")
    real = float(value)
    if not math.isfinite(real):
        raise InvalidParameter(field, value, "必须是有限实数")
    return real


def _validate_color(rgb, field="rgb"):
    """校验单个颜色，返回 float 三元组；某分量非实数时错误字段仍记为 ``rgb``。"""
    if isinstance(rgb, (str, bytes)) or not isinstance(rgb, (tuple, list)):
        raise InvalidParameter(field, rgb, "必须是长度为 3 的序列")
    if len(rgb) != 3:
        raise InvalidParameter(field, rgb, "长度必须为 3")
    out = []
    for channel in rgb:
        if isinstance(channel, bool) or not isinstance(channel, (int, float)):
            raise InvalidParameter(field, rgb, "分量必须是实数")
        value = float(channel)
        if not math.isfinite(value):
            raise InvalidParameter(field, rgb, "分量必须是有限实数")
        if value < 0.0 or value > 1.0:
            raise InvalidParameter(field, rgb, "分量必须在 [0, 1] 内")
        out.append(value)
    return tuple(out)


def _is_color(value):
    """判断是否为可尝试解析的单个颜色（``(r, g, b)`` 形状）。"""
    if isinstance(value, (str, bytes)) or not isinstance(value, (tuple, list)):
        return False
    if len(value) != 3:
        return False
    return all(
        isinstance(c, (int, float)) and not isinstance(c, bool) for c in value
    )


def _is_flat_scalars(value):
    """判断是否为一维标量序列（应视为单个颜色或其非法形式）。

    这样 ``(0.1, 0.2)``、``(nan, 0, 0)``、``("a", 0, 0)`` 等都会被当作「颜色
    写错了」，而不是「图像写错了」，报错字段因此稳定为 ``rgb``。字符串、字节
    串以及 ``None`` 等标量都算作「非嵌套」，交由颜色校验给出 ``rgb`` 错误。
    """
    if isinstance(value, (str, bytes)) or not isinstance(value, (tuple, list)):
        return False
    if len(value) == 0:
        return False
    return all(not isinstance(item, (tuple, list)) for item in value)


def _hue(rgb):
    """返回 HSV 色相（度）；无彩色返回 ``None``。"""
    r, g, b = rgb
    high = max(r, g, b)
    low = min(r, g, b)
    delta = high - low
    if delta <= 1e-15:
        return None
    if high == r:
        hue = ((g - b) / delta) % 6.0
    elif high == g:
        hue = (b - r) / delta + 2.0
    else:
        hue = (r - g) / delta + 4.0
    hue *= 60.0
    if hue < 0.0:
        hue += 360.0
    elif hue >= 360.0:
        hue -= 360.0
    return hue


def _hue_gap(first, second):
    """两个色相之间的环形距离（度）。

    无彩色像素的色相没有定义：任一侧为 ``None`` 时视为「不构成可比较的色相
    偏移」，返回 0（实现本身也不会把无彩色像素变成有彩色）。
    """
    if first is None or second is None:
        return 0.0
    gap = abs(first - second) % 360.0
    return min(gap, 360.0 - gap)


class SharpenLuma:
    """只在亮度通道做 unsharp mask 的锐化器。

    参数
    ----
    radius : int
        局部窗口半径，必须 ``>= 1``（窗口为 ``(2*radius+1)^2``）。
    amount : float
        锐化强度，必须 ``>= 0`` 且有限；``0`` 时逐位恒等。
    clamp : float
        亮度绝对改变上限，必须在 ``[0, 1]``；``|Y_out - Y_in| <= clamp``。
    """

    def __init__(self, radius, amount, clamp):
        if isinstance(radius, bool) or not isinstance(radius, int):
            raise InvalidParameter("radius", radius, "必须是整数")
        if radius < 1:
            raise InvalidParameter("radius", radius, "必须大于等于 1")
        self.radius = radius

        self.amount = _as_real("amount", amount)
        if self.amount < 0.0:
            raise InvalidParameter("amount", amount, "必须大于等于 0")

        self.clamp = _as_real("clamp", clamp)
        if self.clamp < 0.0 or self.clamp > 1.0:
            raise InvalidParameter("clamp", clamp, "必须在 [0, 1] 内")

    # ------------------------------------------------------------------
    # 颜色空间
    # ------------------------------------------------------------------
    def split(self, rgb):
        """把 RGB 拆成 ``(Y, (Cb, Cr))``。"""
        red, green, blue = _validate_color(rgb)
        luma = _KR * red + _KG * green + _KB * blue
        cb = (blue - luma) / _CB_SCALE
        cr = (red - luma) / _CR_SCALE
        return (luma, (cb, cr))

    def combine(self, luma, chroma):
        """``split`` 的逆运算（结果钳制到 [0, 1]）。"""
        luma = _as_real("luma", luma)
        if isinstance(chroma, (str, bytes)) or not isinstance(chroma, (tuple, list)):
            raise InvalidParameter("chroma", chroma, "必须是长度为 2 的序列")
        if len(chroma) != 2:
            raise InvalidParameter("chroma", chroma, "长度必须为 2")
        cb = _as_real("chroma", chroma[0])
        cr = _as_real("chroma", chroma[1])
        red = luma + _CR_SCALE * cr
        blue = luma + _CB_SCALE * cb
        green = (luma - _KR * red - _KB * blue) / _KG
        return (
            min(1.0, max(0.0, red)),
            min(1.0, max(0.0, green)),
            min(1.0, max(0.0, blue)),
        )

    # ------------------------------------------------------------------
    # 对外处理接口
    # ------------------------------------------------------------------
    def apply(self, rgb):
        """锐化。单个颜色返回 ``tuple``；图像返回二维 ``list``。"""
        if _is_color(rgb) or _is_flat_scalars(rgb):
            # 单个颜色（或其非法形式）：单像素没有邻域，锐化为恒等。
            return _validate_color(rgb)
        rows = self._validate_rows(rgb)
        result, _ = self._sharpen(rows)
        return result

    def hue_delta(self, rgb):
        """输入与输出之间的最大色相偏移（度）。"""
        if _is_color(rgb) or _is_flat_scalars(rgb):
            color = _validate_color(rgb)
            out = _validate_color(color)
            return float(_hue_gap(_hue(color), _hue(out)))

        rows = self._validate_rows(rgb)
        result, _ = self._sharpen(rows)
        worst = 0.0
        for original_row, output_row in zip(rows, result):
            for before, after in zip(original_row, output_row):
                gap = _hue_gap(_hue(before), _hue(after))
                if gap > worst:
                    worst = gap
        return float(worst)

    def overshoot(self, rgb):
        """最大亮度绝对改变量（``<= clamp``）。单像素恒为 0。"""
        if _is_color(rgb) or _is_flat_scalars(rgb):
            _validate_color(rgb)
            return 0.0
        rows = self._validate_rows(rgb)
        _, worst = self._sharpen(rows)
        return float(worst)

    def max_overshoot(self, rgb):
        """:meth:`overshoot` 的别名。"""
        return self.overshoot(rgb)

    # ------------------------------------------------------------------
    # 输入处理
    # ------------------------------------------------------------------
    @staticmethod
    def _validate_rows(image):
        """做结构校验，返回 ``(rows, width)``；逐像素校验收在锐化首趟内完成。"""
        if isinstance(image, (str, bytes)) or not isinstance(image, (tuple, list)):
            raise InvalidParameter("image", image, "必须是二维序列")
        if len(image) == 0:
            raise InvalidParameter("image", image, "不能为空")

        if _is_color(image[0]):
            # 扁平的颜色列表：视为单行图像。
            rows = [image]
        else:
            rows = image
            for row in rows:
                if (
                    isinstance(row, (str, bytes))
                    or not isinstance(row, (tuple, list))
                    or len(row) == 0
                ):
                    raise InvalidParameter("image", image, "每行必须是非空序列")

        width = len(rows[0])
        for row in rows:
            if len(row) != width:
                raise InvalidParameter("image", image, "每行宽度必须一致")
        return rows

    # ------------------------------------------------------------------
    # 核心：亮度域锐化
    # ------------------------------------------------------------------
    def _sharpen(self, rows):
        """返回 ``(输出图像, 最大亮度绝对改变量)``。``rows`` 已做结构校验。"""
        height = len(rows)
        width = len(rows[0])
        radius = self.radius
        window = 2 * radius + 1

        # 计算亮度（列表推导在元数/类型非法时抛错，统一转成 InvalidParameter）。
        try:
            luma_rows = [
                [_KR * red + _KG * green + _KB * blue for red, green, blue in row]
                for row in rows
            ]
        except (TypeError, ValueError):
            raise InvalidParameter(
                "image", rows, "每个像素必须是长度 3 的实数序列"
            ) from None

        # 范围校验单独一趟（含 NaN：链式比较对 NaN 为 False）。
        try:
            for row in rows:
                for red, green, blue in row:
                    if not (
                        0.0 <= red <= 1.0
                        and 0.0 <= green <= 1.0
                        and 0.0 <= blue <= 1.0
                    ):
                        raise InvalidParameter(
                            "image", (red, green, blue), "分量必须是 [0, 1] 内的有限实数"
                        )
        except TypeError:
            raise InvalidParameter(
                "image", rows, "分量必须是 [0, 1] 内的实数"
            ) from None

        if self.amount == 0.0:
            # 强度 0 恒等（逐位）；输入校验已完成。
            return [[tuple(pixel) for pixel in row] for row in rows], 0.0

        if min(min(row) for row in luma_rows) == max(max(row) for row in luma_rows):
            # 亮度处处相同：unsharp mask 的差分为 0，输出应与输入逐位一致。
            # 直接返回可避开前缀/滑动求和的浮点舍入，保证平坦区严格恒等。
            return [[tuple(pixel) for pixel in row] for row in rows], 0.0

        # 水平方向盒式窗口和（边界复制）。
        horizontal = []
        for luma_row in luma_rows:
            padded = [luma_row[0]] * radius + luma_row + [luma_row[-1]] * radius
            prefix = [0.0]
            prefix.extend(accumulate(padded))
            horizontal.append([prefix[x + window] - prefix[x] for x in range(width)])

        # 垂直方向滑动累加：acc[x] 为第 y 行处竖直窗口的列和，随后融合进主循环，
        # 这样既不必转置整幅图，也不必额外保存模糊后的亮度图。
        inverse = 1.0 / (window * window)
        last = height - 1
        column_sum = [0.0] * width
        for offset in range(radius + 1):
            source = horizontal[offset if offset <= last else last]
            column_sum = [
                total + value for total, value in zip(column_sum, source)
            ]
        acc = [
            radius * first + total
            for first, total in zip(horizontal[0], column_sum)
        ]

        amount = self.amount
        clamp = self.clamp
        result = []
        worst = 0.0
        for y in range(height):
            blurred = [value * inverse for value in acc]
            row = rows[y]
            luma_row = luma_rows[y]
            out_row = []
            append = out_row.append
            for pixel, base, smoothed in zip(row, luma_row, blurred):
                delta = amount * (base - smoothed)
                if delta > clamp:
                    delta = clamp
                elif delta < -clamp:
                    delta = -clamp

                red, green, blue = pixel
                # 保持色差时各通道仍在 [0, 1] 所允许的增量区间。
                if delta > 1.0 - red:
                    delta = 1.0 - red
                elif delta < -red:
                    delta = -red
                if delta > 1.0 - green:
                    delta = 1.0 - green
                elif delta < -green:
                    delta = -green
                if delta > 1.0 - blue:
                    delta = 1.0 - blue
                elif delta < -blue:
                    delta = -blue

                if delta < 0.0:
                    magnitude = -delta
                    if magnitude > worst:
                        worst = magnitude
                elif delta > worst:
                    worst = delta

                out_red = red + delta
                out_green = green + delta
                out_blue = blue + delta
                # 仅消除浮点舍入带来的越界。
                if out_red > 1.0:
                    out_red = 1.0
                elif out_red < 0.0:
                    out_red = 0.0
                if out_green > 1.0:
                    out_green = 1.0
                elif out_green < 0.0:
                    out_green = 0.0
                if out_blue > 1.0:
                    out_blue = 1.0
                elif out_blue < 0.0:
                    out_blue = 0.0
                append((out_red, out_green, out_blue))
            result.append(out_row)

            if y < last:
                add_index = y + 1 + radius
                remove_index = y - radius
                add_row = horizontal[add_index] if add_index <= last else horizontal[-1]
                remove_row = (
                    horizontal[remove_index] if remove_index >= 0 else horizontal[0]
                )
                acc = [
                    total + add - remove
                    for total, add, remove in zip(acc, add_row, remove_row)
                ]

        return result, worst

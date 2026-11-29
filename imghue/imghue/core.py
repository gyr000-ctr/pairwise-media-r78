"""imghue 核心 API：HSV 色相环旋转 + 色域回压（仅使用 Python 标准库）。

设计要点
--------
- 色相旋转完全在 HSV 圆柱坐标系内解析完成（RGB→HSV→换 H→HSV→RGB），
  不经过任何三角函数，因此旋转角与 HSV 色相环定义逐位一致，
  且 HSV 的 V（= max(R,G,B)）与 S（= (V-min)/V）被精确保留。
- HSV→RGB 直接以 ``base = min``（即 V(1-S)）与 ``V·S·f(h)`` 构造，
  无需二次 min/max；合法输入的解析结果在浮点精度内恒在 [0, 1]。
- :func:`_press_gamut` 提供独立的按比例色域回压，供浮点越界防御
  与超色域颜色复用；其契约（明度不动、次序保持、比例可测）有测试覆盖。
- 支持三种输入形态：单个像素 ``(r, g, b)``、像素序列（图像）、
  长度为 3N 的扁平数值缓冲，以满足百万像素级的吞吐要求。
"""

import math

__all__ = ["Hue"]

# 回压时相对色域边界留出的 ulp 余量，吸收浮点求和的舍入误差。
_GAMUT_EPS = 1e-13


def _press_gamut(r, g, b):
    """超色域颜色的按比例回压。

    以平均明度 L = (r+g+b)/3 为不动点，对三个通道相对 L 的偏移
    统一乘以同一比例 s ∈ (0, 1]：``out = L + s·(ch - L)``。

    可测性质（L 严格位于 (0, 1) 时）：
    - 回压后所有通道严格落在 [0, 1]；
    - 平均明度 L 完全不变（不动点）；
    - 三个偏移同比例缩放，通道大小次序（即色相）不变；
    - 饱和度只减不增，且同一颜色内部的饱和次序保持；
    - 已在色域内时严格恒等（s = 1，原样返回）。
    """
    light = (r + g + b) / 3.0
    if light <= 0.0:
        return 0.0, 0.0, 0.0
    if light >= 1.0:
        return 1.0, 1.0, 1.0
    scale = 1.0
    for ch in (r, g, b):
        off = ch - light
        if off > 0.0:
            bound = (1.0 - light) / off
        elif off < 0.0:
            bound = light / -off
        else:
            continue
        if bound < scale:
            scale = bound
    if scale >= 1.0:
        # 已在色域内：严格恒等，不引入任何舍入。
        return r, g, b
    # 收缩一个相对余量，保证 light + scale·off 的求和结果不越过边界。
    scale *= 1.0 - _GAMUT_EPS
    return (
        light + scale * (r - light),
        light + scale * (g - light),
        light + scale * (b - light),
    )


def _check_channels(r, g, b):
    """校验三个通道。

    bool/非数值 → :class:`TypeError`；越界、Inf 或 NaN → :class:`ValueError`。
    利用数值比较本身完成类型检查：字符串等非数值参与比较会抛
    :class:`TypeError`，NaN 的所有比较均为 False，避免逐元素 isinstance。
    """
    # bool 是 int 的子类但语义上不是颜色通道，按身份显式拒绝。
    if (
        r is True or r is False
        or g is True or g is False
        or b is True or b is False
    ):
        raise TypeError("rgb 通道必须为 int/float，不能是 bool")
    try:
        in_range = (
            0.0 <= r <= 1.0
            and 0.0 <= g <= 1.0
            and 0.0 <= b <= 1.0
        )
    except TypeError:
        raise TypeError("rgb 通道必须为数值类型")
    if not in_range:
        raise ValueError("rgb 通道必须落在 [0, 1]")


def _rotate_pixel(r, g, b, deg):
    """对单个 RGB 像素做 HSV 色相旋转（deg 已校验为有限实数）。

    输入通道假定已通过 :func:`_check_channels` 校验。
    """
    value = max(r, g, b)
    base = min(r, g, b)  # = V·(1-S) = m
    delta = value - base  # = V·S = chroma
    # 灰轴：饱和度为 0，色相无定义，旋转后保持不变（V 亦不变）。
    if delta == 0.0:
        return r, g, b
    if value == r:
        hue = 60.0 * (((g - b) / delta) % 6.0)
    elif value == g:
        hue = 60.0 * ((b - r) / delta + 2.0)
    else:
        hue = 60.0 * ((r - g) / delta + 4.0)
    hue = (hue + deg) % 360.0
    # V·S·f(h)：色相扇区内的中间分量。
    mid = delta * (1.0 - abs((hue / 60.0) % 2.0 - 1.0))
    sector = int(hue // 60.0)
    if sector >= 6:  # 理论不可达，防御浮点边界
        sector = 5
    if sector == 0:
        nr, ng, nb = value, base + mid, base
    elif sector == 1:
        nr, ng, nb = base + mid, value, base
    elif sector == 2:
        nr, ng, nb = base, value, base + mid
    elif sector == 3:
        nr, ng, nb = base, base + mid, value
    elif sector == 4:
        nr, ng, nb = base + mid, base, value
    else:
        nr, ng, nb = value, base, base + mid
    # 合法输入下解析结果恒在 [0,1]；仅在浮点越界的防御场景下回压。
    if nr > 1.0 or ng > 1.0 or nb > 1.0 or nr < 0.0 or ng < 0.0 or nb < 0.0:
        return _press_gamut(nr, ng, nb)
    return nr, ng, nb


class Hue:
    """色相旋转器。

    Parameters
    ----------
    degrees:
        旋转角（度），任意有限实数均可（支持负角与超过 360° 的角度，
        内部按 HSV 色相环取模）。类型非法抛出 :class:`TypeError`，
        NaN/Inf 抛出 :class:`ValueError`，两类非法角度可区分。
    """

    __slots__ = ("degrees",)

    def __init__(self, degrees):
        if isinstance(degrees, bool) or not isinstance(degrees, (int, float)):
            raise TypeError("degrees 必须为 int/float 数值，收到 %r" % (degrees,))
        deg = float(degrees)
        if not math.isfinite(deg):
            raise ValueError("degrees 必须为有限实数，不能为 NaN 或 Inf")
        self.degrees = deg

    # -- 公开 API -------------------------------------------------------

    def to_hsv(self, rgb):
        """RGB(0~1) → HSV，返回 ``(h∈[0,360), s∈[0,1], v∈[0,1])``。"""
        if not isinstance(rgb, (tuple, list)) or len(rgb) != 3:
            raise ValueError("rgb 必须是长度为 3 的 (r, g, b) 序列")
        r, g, b = rgb
        _check_channels(r, g, b)
        r, g, b = float(r), float(g), float(b)
        xmax = max(r, g, b)
        xmin = min(r, g, b)
        delta = xmax - xmin
        if delta == 0.0:
            hue = 0.0
        elif xmax == r:
            hue = 60.0 * (((g - b) / delta) % 6.0)
        elif xmax == g:
            hue = 60.0 * ((b - r) / delta + 2.0)
        else:
            hue = 60.0 * ((r - g) / delta + 4.0)
        if hue >= 360.0:
            hue = 0.0
        sat = 0.0 if xmax == 0.0 else delta / xmax
        return hue, sat, xmax

    def rotate(self, rgb):
        """色相旋转。

        接受三种输入：
        - 单像素 ``(r, g, b)``（恰好 3 个标量）→ 返回 ``tuple``；
        - 像素序列 ``[(r,g,b), ...]``（图像）→ 返回等长的 ``list``；
        - 长度为 3N 的扁平数值缓冲 → 返回等长扁平 ``list``。
        """
        if not isinstance(rgb, (tuple, list)):
            raise TypeError(
                "rgb 必须是 tuple/list 序列，收到 %s" % type(rgb).__name__
            )
        n = len(rgb)
        # 单像素：恰好 3 个标量通道。
        if n == 3 and all(isinstance(ch, (int, float)) for ch in rgb):
            r, g, b = rgb
            _check_channels(r, g, b)
            return _rotate_pixel(float(r), float(g), float(b), self.degrees)
        # 图像：元素本身是像素序列。
        if n > 0 and isinstance(rgb[0], (tuple, list)):
            return self._rotate_image(rgb)
        # 扁平缓冲：长度必须能被 3 整除。
        if n % 3 != 0:
            raise ValueError("扁平 rgb 缓冲长度必须为 3 的倍数，收到长度 %d" % n)
        return self._rotate_flat(rgb)

    def _rotate_image(self, image):
        deg = self.degrees
        out = []
        append = out.append
        for px in image:
            if not isinstance(px, (tuple, list)) or len(px) != 3:
                raise ValueError("每个像素必须是长度为 3 的 (r, g, b) 序列")
            r, g, b = px
            _check_channels(r, g, b)
            # int 通道直接参与浮点运算，省去热路径上的 float() 转换。
            append(_rotate_pixel(r, g, b, deg))
        return out

    def _rotate_flat(self, buf):
        deg = self.degrees
        total = len(buf)
        out = [0.0] * total
        j = 0
        for i in range(0, total, 3):
            r = buf[i]
            g = buf[i + 1]
            b = buf[i + 2]
            _check_channels(r, g, b)
            nr, ng, nb = _rotate_pixel(r, g, b, deg)
            out[j] = nr
            out[j + 1] = ng
            out[j + 2] = nb
            j += 3
        return out

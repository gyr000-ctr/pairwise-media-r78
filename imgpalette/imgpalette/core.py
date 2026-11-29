"""imgpalette 核心实现：中位切分（median cut）调色板量化 + 有序抖动。

仅使用 Python 标准库。

图像约定：非空的二维行序列，每个像素为 [0, 1] 内的浮点灰度值，
或为 (r, g, b) 三分量序列（分量同样在 [0, 1] 内）。
调色板颜色统一为 (r, g, b) 三元组（灰度图像得到 (g, g, g)）。

误差处理：非法调色板大小与非法图像数据均抛出 PaletteError
（ValueError 的子类），便于与其他 ValueError 区分。
"""

__all__ = ["Palette", "PaletteError"]


class PaletteError(ValueError):
    """非法调色板大小或非法图像数据（可与普通 ValueError 区分）。"""


# ---------------------------------------------------------------------------
# 8x8 Bayer 有序抖动矩阵与偏移（均值为 0，保证平均色偏极小）
# ---------------------------------------------------------------------------

def _bayer8x8():
    m = [[0, 2], [3, 1]]
    while len(m) < 8:
        n = len(m)
        out = [[0] * (2 * n) for _ in range(2 * n)]
        for y in range(n):
            row = m[y]
            for x in range(n):
                v = row[x] * 4
                out[y][x] = v
                out[y][x + n] = v + 2
                out[y + n][x] = v + 3
                out[y + n][x + n] = v + 1
        m = out
    return m


_BAYER = _bayer8x8()
# 64 个相位偏移，索引为 (y & 7) * 8 + (x & 7)，整体均值恰为 0
_OFFSETS = [(_BAYER[y][x] - 31.5) / 64.0 for y in range(8) for x in range(8)]


# ---------------------------------------------------------------------------
# 输入校验
# ---------------------------------------------------------------------------

def _check_image(image):
    """规范化为行的 list，并验证结构合法。返回行列表。"""
    if isinstance(image, (str, bytes)) or not hasattr(image, "__iter__"):
        raise PaletteError("图像必须为非空的二维行序列")
    rows = []
    for row in image:
        if isinstance(row, (str, bytes)) or not hasattr(row, "__iter__"):
            raise PaletteError("图像的每一行必须为像素序列")
        if type(row) is not list:
            row = list(row)
        if not row:
            raise PaletteError("图像存在空行")
        rows.append(row)
    if not rows:
        raise PaletteError("图像为空：至少需要一行像素")
    return rows


def _gray_bins(rows):
    """灰度像素 -> 0..255 整数 bin（同时完成数值合法性校验）。"""
    try:
        bins = [[int(v * 255.0 + 0.5) for v in row] for row in rows]
    except (TypeError, ValueError, OverflowError) as exc:
        raise PaletteError(
            "非法像素值（需为 [0, 1] 内的有限数值）: %s" % exc
        ) from exc
    lo = min(map(min, bins))
    hi = max(map(max, bins))
    if lo < 0 or hi > 255:
        raise PaletteError("像素值必须位于 [0, 1] 区间")
    return bins


def _rgb_bins(rows):
    """RGB 像素 -> 0..31 整数 bin 三元组（同时完成校验）。"""
    out = []
    for row in rows:
        brow = []
        for p in row:
            try:
                r, g, b = p
                ri = int(r * 31.0 + 0.5)
                gi = int(g * 31.0 + 0.5)
                bi = int(b * 31.0 + 0.5)
            except (TypeError, ValueError, OverflowError) as exc:
                raise PaletteError("非法像素（需为三分量序列）: %r" % (p,)) from exc
            if not (0 <= ri <= 31 and 0 <= gi <= 31 and 0 <= bi <= 31):
                raise PaletteError("像素分量必须位于 [0, 1] 区间: %r" % (p,))
            brow.append((ri, gi, bi))
        out.append(brow)
    return out


# ---------------------------------------------------------------------------
# 中位切分 + Lloyd 精化（一维 / 三维）
# ---------------------------------------------------------------------------

def _split_box(box):
    """在加权中位处把（已排序的）box 一分为二，两半均非空。"""
    total = 0
    for _, c in box:
        total += c
    half = total * 0.5
    acc = 0
    cut = 1
    for j in range(len(box)):
        acc += box[j][1]
        if acc >= half:
            cut = j + 1
            break
    if cut >= len(box):
        cut = len(box) - 1
    return box[:cut], box[cut:]


def _median_cut_1d(items, k):
    """items: [(bin, count)] 按 bin 升序。返回 boxes（确定性）。"""
    boxes = [items]
    while len(boxes) < k:
        bi_best = -1
        score_best = 0
        for bi, box in enumerate(boxes):
            if len(box) < 2:
                continue
            cnt = 0
            for _, c in box:
                cnt += c
            score = (box[-1][0] - box[0][0]) * cnt
            if score > score_best:
                score_best = score
                bi_best = bi
        if bi_best < 0:
            break
        box = boxes.pop(bi_best)
        left, right = _split_box(box)
        boxes.append(left)
        boxes.append(right)
    return boxes


def _refine_1d(items, centers, iters=100):
    """加权 Lloyd 迭代（k-means 精化），使 SSE 接近暴力 k-means。"""
    nc = len(centers)
    for _ in range(iters):
        sums = [0.0] * nc
        cnts = [0] * nc
        j = 0
        for b, c in items:
            cj = centers[j]
            while j + 1 < nc:
                nj = centers[j + 1]
                if abs(nj - b) <= abs(cj - b):
                    j += 1
                    cj = nj
                else:
                    break
            sums[j] += b * c
            cnts[j] += c
        new = [sums[i] / cnts[i] if cnts[i] else centers[i] for i in range(nc)]
        new.sort()
        shift = 0.0
        for a, b_ in zip(new, centers):
            d = abs(a - b_)
            if d > shift:
                shift = d
        centers = new
        if shift < 1e-9:
            break
    return centers


def _lut_1d(centers):
    """每个 0..255 bin 的最近中心下标（centers 升序，确定性）。"""
    lut = [0] * 256
    j = 0
    nc = len(centers)
    for i in range(256):
        cj = centers[j]
        while j + 1 < nc:
            nj = centers[j + 1]
            if abs(nj - i) <= abs(cj - i):
                j += 1
                cj = nj
            else:
                break
        lut[i] = j
    return lut


def _nearest_3d(centers, px):
    r, g, b = px
    best = 0
    bd = None
    for i, (cr, cg, cb) in enumerate(centers):
        dr = r - cr
        dg = g - cg
        db = b - cb
        d = dr * dr + dg * dg + db * db
        if bd is None or d < bd:
            bd = d
            best = i
    return best


def _median_cut_3d(items, k):
    """items: [((r, g, b), count)]。返回 boxes（确定性）。"""
    boxes = [list(items)]
    while len(boxes) < k:
        bi_best = -1
        ch_best = 0
        score_best = 0
        for bi, box in enumerate(boxes):
            if len(box) < 2:
                continue
            cnt = 0
            for _, c in box:
                cnt += c
            for ch in range(3):
                lo = 1 << 30
                hi = -1
                for px, _ in box:
                    v = px[ch]
                    if v < lo:
                        lo = v
                    if v > hi:
                        hi = v
                score = (hi - lo) * cnt
                if score > score_best:
                    score_best = score
                    bi_best = bi
                    ch_best = ch
        if bi_best < 0:
            break
        box = boxes.pop(bi_best)
        box.sort(key=lambda it, ch=ch_best: it[0][ch])
        left, right = _split_box(box)
        boxes.append(left)
        boxes.append(right)
    return boxes


def _refine_3d(items, centers, iters=25):
    nc = len(centers)
    for _ in range(iters):
        sums = [[0.0, 0.0, 0.0] for _ in range(nc)]
        cnts = [0] * nc
        for px, c in items:
            i = _nearest_3d(centers, px)
            s = sums[i]
            s[0] += px[0] * c
            s[1] += px[1] * c
            s[2] += px[2] * c
            cnts[i] += c
        new = []
        shift = 0.0
        for i in range(nc):
            if cnts[i]:
                c = centers[i]
                n = (sums[i][0] / cnts[i], sums[i][1] / cnts[i],
                     sums[i][2] / cnts[i])
            else:
                c = centers[i]
                n = c
            d = max(abs(n[0] - c[0]), abs(n[1] - c[1]), abs(n[2] - c[2]))
            if d > shift:
                shift = d
            new.append(n)
        centers = new
        if shift < 1e-9:
            break
    return centers


# ---------------------------------------------------------------------------
# 量化模型（针对单张图像构建一次）
# ---------------------------------------------------------------------------

class _GrayModel:
    def __init__(self, bins, k):
        hist = [0] * 256
        for row in bins:
            for b in row:
                hist[b] += 1
        items = [(i, c) for i, c in enumerate(hist) if c]
        boxes = _median_cut_1d(items, k)
        centers = []
        for box in boxes:
            w = 0
            s = 0.0
            for b, c in box:
                w += c
                s += b * c
            centers.append(s / w)
        centers.sort()
        self.centers = _refine_1d(items, centers)  # bin 单位 (0..255)，升序
        self.bins = bins
        self.hist = hist
        self._lut = _lut_1d(self.centers)
        self._pvals = [c / 255.0 for c in self.centers]

    def palette_colors(self):
        return [(v, v, v) for v in self._pvals]

    def _dither_index_luts(self):
        nc = len(self.centers)
        amp = (self.centers[-1] - self.centers[0]) / (nc - 1) if nc > 1 else 0.0
        base = self._lut
        luts = []
        for o in _OFFSETS:
            off = o * amp
            lut = [0] * 256
            for i in range(256):
                b = int(i + off + 0.5)
                if b < 0:
                    b = 0
                elif b > 255:
                    b = 255
                lut[i] = base[b]
            luts.append(lut)
        return luts

    def _spread(self, luts, fill):
        out = []
        for y, row in enumerate(self.bins):
            o = [fill] * len(row)
            base = (y & 7) << 3
            for p in range(8):
                o[p::8] = map(luts[base + p].__getitem__, row[p::8])
            out.append(o)
        return out

    def apply(self, dither):
        if not dither:
            p = self._pvals
            vlut = [p[i] for i in self._lut]
            get = vlut.__getitem__
            return [list(map(get, row)) for row in self.bins]
        p = self._pvals
        luts = [[p[i] for i in lut] for lut in self._dither_index_luts()]
        return self._spread(luts, 0.0)

    def index(self, dither):
        if not dither:
            lut = self._lut
            get = lut.__getitem__
            return [list(map(get, row)) for row in self.bins]
        return self._spread(self._dither_index_luts(), 0)

    def sse(self):
        lut = self._lut
        p = self._pvals
        total = 0.0
        for i, c in enumerate(self.hist):
            if c:
                d = i / 255.0 - p[lut[i]]
                total += c * d * d
        return float(total)


class _RgbModel:
    def __init__(self, bins, k):
        hist = {}
        for row in bins:
            for px in row:
                hist[px] = hist.get(px, 0) + 1
        items = list(hist.items())
        boxes = _median_cut_3d(items, k)
        centers = []
        for box in boxes:
            w = 0
            sr = sg = sb = 0.0
            for (r, g, b), c in box:
                w += c
                sr += r * c
                sg += g * c
                sb += b * c
            centers.append((sr / w, sg / w, sb / w))
        self.centers = _refine_3d(items, centers)  # bin 单位 (0..31)
        self.bins = bins
        self.items = items
        self._pvals = [(r / 31.0, g / 31.0, b / 31.0)
                       for r, g, b in self.centers]
        self._cache = {}

    def _assign(self, px):
        cache = self._cache
        idx = cache.get(px)
        if idx is None:
            idx = _nearest_3d(self.centers, px)
            cache[px] = idx
        return idx

    def _amps(self):
        nc = len(self.centers)
        if nc < 2:
            return (0.0, 0.0, 0.0)
        amps = []
        for ch in range(3):
            lo = min(c[ch] for c in self.centers)
            hi = max(c[ch] for c in self.centers)
            amps.append((hi - lo) / (nc - 1))
        return tuple(amps)

    def palette_colors(self):
        return list(self._pvals)

    def apply(self, dither):
        pvals = self._pvals
        if not dither:
            return [[pvals[self._assign(px)] for px in row] for row in self.bins]
        amps = self._amps()
        out = []
        for y, row in enumerate(self.bins):
            orow = []
            for x, px in enumerate(row):
                o = _OFFSETS[((y & 7) << 3) + (x & 7)]
                adj = []
                for ch in range(3):
                    b = int(px[ch] + o * amps[ch] + 0.5)
                    if b < 0:
                        b = 0
                    elif b > 31:
                        b = 31
                    adj.append(b)
                orow.append(pvals[self._assign((adj[0], adj[1], adj[2]))])
            out.append(orow)
        return out

    def index(self, dither):
        if not dither:
            return [[self._assign(px) for px in row] for row in self.bins]
        amps = self._amps()
        out = []
        for y, row in enumerate(self.bins):
            orow = []
            for x, px in enumerate(row):
                o = _OFFSETS[((y & 7) << 3) + (x & 7)]
                adj = []
                for ch in range(3):
                    b = int(px[ch] + o * amps[ch] + 0.5)
                    if b < 0:
                        b = 0
                    elif b > 31:
                        b = 31
                    adj.append(b)
                orow.append(self._assign((adj[0], adj[1], adj[2])))
            out.append(orow)
        return out

    def sse(self):
        total = 0.0
        pvals = self._pvals
        for px, c in self.items:
            pr, pg, pb = pvals[self._assign(px)]
            dr = px[0] / 31.0 - pr
            dg = px[1] / 31.0 - pg
            db = px[2] / 31.0 - pb
            total += c * (dr * dr + dg * dg + db * db)
        return float(total)


# ---------------------------------------------------------------------------
# 公开 API
# ---------------------------------------------------------------------------

class Palette:
    """调色板量化器：中位切分构建调色板，可选有序抖动。"""

    def __init__(self, colors, dither=False):
        if isinstance(colors, bool) or not isinstance(colors, int):
            raise PaletteError(
                "调色板大小必须为整数，收到 %r" % (colors,))
        if colors < 1:
            raise PaletteError(
                "调色板大小必须为正整数，收到 %d" % colors)
        self.colors = colors
        self.dither = bool(dither)

    def _model(self, image):
        rows = _check_image(image)
        px = rows[0][0]
        if isinstance(px, (list, tuple)):
            return _RgbModel(_rgb_bins(rows), self.colors)
        return _GrayModel(_gray_bins(rows), self.colors)

    def palette(self, image):
        """返回调色板：[(r, g, b), ...]，色调数 <= 请求值。"""
        return self._model(image).palette_colors()

    def apply(self, image):
        """返回量化后的图像（与输入同形状，值在 [0, 1] 内）。"""
        return self._model(image).apply(self.dither)

    def index(self, image):
        """返回每个像素对应的调色板下标（与输入同形状）。"""
        return self._model(image).index(self.dither)

    def sse(self, image):
        """返回量化（不抖动）的平方误差和（float）。"""
        return self._model(image).sse()

"""audiotransientmap 核心 API（纯 Python 标准库）。

实现要点
--------
* ``detect``：短时能量帧级筛选 + 前缀和短窗阶跃的样本级定位，阈值
  由信号幅度的稳健 M 估计给出（抗噪、抗孤立大样本）。
* ``warp``：把检测到的源瞬态按顺序对齐到目标瞬态位置；每个锚点处
  保留一段短“瞬态块”（斜率 1，原样重放），块之间的非瞬态段严格线性
  伸缩（即按比例映射），因此输出瞬态位置与目标的误差 ≤1 采样。
* 尾部余量沿用最后一段的伸缩比例，映射连续、单调（不折叠）。
* 输出长度由 ``length_of`` 给出的解析式决定（最后一个目标位置 +1）。
* 生成结果后乘以一个全局增益，使总能量与输入一致（误差 < 1%）。
"""

from __future__ import annotations

import math


class TransientMapError(ValueError):
    """所有输入错误的基类。"""


class InvalidTransientTableError(TransientMapError):
    """源采样（瞬态表）非法：为空、含 NaN/Inf 或非数值。"""


class InvalidTargetLengthError(TransientMapError):
    """目标瞬态表长度为 0。"""


class InvalidTargetOrderError(TransientMapError):
    """目标瞬态位置非法：非有限、为负或非严格递增。"""


# 便于外部引用时语义更直观的别名
InvalidTransientError = InvalidTransientTableError
InvalidTargetsError = InvalidTargetLengthError


class TransientMap:
    """瞬态检测与分段线性时间扭曲。"""

    #: 检测窗口（样本），hop = win // 2
    WINDOW = 32
    #: 样本级定位所用的短窗长度
    _REFINE_W = 2
    #: 瞬态块（原样重放）的最大长度
    _TRANSIENT_SPAN = 8

    def __init__(self):
        self._last_monotone = True
        self._last_detected = []
        self._last_length = 0

    # ------------------------------------------------------------------
    # 校验
    # ------------------------------------------------------------------
    @staticmethod
    def _as_sample_list(samples):
        try:
            data = list(samples)
        except TypeError:
            raise InvalidTransientTableError("transient table is not iterable")
        if not data:
            raise InvalidTransientTableError("transient table is empty")
        try:
            if not all(math.isfinite(v) for v in data):
                raise InvalidTransientTableError(
                    "transient table contains NaN or infinity"
                )
        except TypeError:
            raise InvalidTransientTableError(
                "transient table contains non-numeric values"
            )
        return data

    @staticmethod
    def _as_target_list(targets):
        try:
            data = list(targets)
        except TypeError:
            raise InvalidTargetLengthError("target table is not iterable")
        if not data:
            raise InvalidTargetLengthError("target table length is 0")
        try:
            finite = all(math.isfinite(v) for v in data)
        except TypeError:
            raise InvalidTargetOrderError("target table contains non-numeric values")
        if not finite:
            raise InvalidTargetOrderError("target table contains NaN or infinity")
        prev = None
        for v in data:
            if v < 0:
                raise InvalidTargetOrderError("target positions must be >= 0")
            if prev is not None and v <= prev:
                raise InvalidTargetOrderError(
                    "target positions must be strictly increasing"
                )
            prev = v
        return data

    # ------------------------------------------------------------------
    # 长度解析式
    # ------------------------------------------------------------------
    def length_of(self, targets):
        """返回扭曲后输出的样本数（解析式：floor(最后目标位置)+1）。"""
        data = self._as_target_list(targets)
        return int(math.floor(data[-1])) + 1

    # ------------------------------------------------------------------
    # 瞬态检测
    # ------------------------------------------------------------------
    def detect(self, samples):
        """检测源信号中的瞬态，返回升序的样本下标列表。"""
        a = self._as_sample_list(samples)
        n = len(a)
        if n == 0:
            self._last_detected = []
            return []

        # 前缀能量（O(n) 一次）
        pre = [0.0] * (n + 1)
        acc = 0.0
        for i in range(n):
            v = a[i]
            acc += v * v
            pre[i + 1] = acc

        w = self._REFINE_W  # 样本级定位用的短窗宽度
        hop = max(1, min(self.WINDOW // 2, max(1, n // 2)))

        # 帧能量：hop 步进、2*hop 窗（半重叠），由前缀和在 O(帧数) 内得到。
        # 末尾不足一窗时按实际长度截断，避免漏掉信号末尾的瞬态。
        block_starts = list(range(0, n, hop))
        if not block_starts:
            block_starts = [0]
            hop = max(1, n)
        energy = [pre[min(s + 2 * hop, n)] - pre[s] for s in block_starts]
        nframes = len(energy)

        # 自适应阈值：用信号绝对值的 M 估计刻画底噪水平（多数样本属于
        # 噪声），以此排除把噪声起伏当成瞬态。
        peak_abs = 0.0
        for v in a:
            av = v if v >= 0.0 else -v
            if av > peak_abs:
                peak_abs = av
        noise = 0.0
        if n > 0:
            step = 1 if n <= 5000 else (n // 5000) + 1
            sample_abs = [abs(a[i]) for i in range(0, n, step)]
            med = sorted(sample_abs)[len(sample_abs) // 2]
            acc = 0.0
            count = 0
            cap = med * 2.0 if med > 0.0 else peak_abs * 0.01
            for v in sample_abs:
                if v <= cap:
                    acc += v
                    count += 1
            if count == 0:
                noise = med
            else:
                noise = acc / count
            # 修正截断偏差：截断为 2 倍中位数
            noise = noise / 1.246 if noise > 0.0 else 0.0
        thr_abs = max(4.0 * noise, 1e-12)
        # 瞬态最小能量：短窗 w 个样本整体超过噪声水平
        floor = (thr_abs * thr_abs) * w
        # 帧级门限：与能量区间和噪声都相关
        max_body = max(energy) if energy else 0.0
        threshold = max(0.05 * max_body, floor)

        # 帧级候选：能量显著高于噪声门限且处于上升中的帧。
        # 相邻候选合并成同一搜索区间，交由样本级定位细分。
        cand = []
        for j in range(1, nframes):
            e = energy[j]
            if e > threshold and e > energy[j - 1]:
                cand.append(j)
        w0 = self._REFINE_W
        regions = []
        for j in cand:
            # 帧 j 覆盖 [j*hop, j*hop+2*hop)，两侧各留 w 的定位余量
            lo = max(0, j * hop - w0)
            hi = min(n, (j + 2) * hop + w0)
            if regions and lo <= regions[-1][1] + hop:
                regions[-1][1] = max(regions[-1][1], hi)
            else:
                regions.append([lo, hi])

        # 区间内做样本级定位：jump[k] = E[k,k+w) - E[k-w,k)
        detected = []  # (jump_value, sample_position)
        for lo, hi in regions:
            vals = []
            for k in range(lo, hi):
                v = pre[min(k + w, n)] - pre[k]
                v -= pre[k] - pre[max(0, k - w)]
                vals.append(v)
            m = len(vals)
            i = 0
            while i < m:
                v = vals[i]
                prev = vals[i - 1] if i > 0 else -1.0
                nxt = vals[i + 1] if i + 1 < m else -1.0
                if v <= floor or prev > v or nxt > v:
                    i += 1
                    continue
                # 平顶（能量阶跃在同一水平上）取最后一个样本，使位置对齐
                # 能量突变的第一个样本（浮点噪声容差内视为相等）
                j = i
                if v > 0.0:
                    tol = v * (1.0 - 1e-9)
                    while j + 1 < m and vals[j + 1] >= tol:
                        j += 1
                strength = v
                pos = lo + j
                i = j + 1
                # 用幅度包络把位置对齐到起振的样本：在跳变峰值附近
                # 取最强样本，并回退到该突发中第一个达到一半峰值的样本
                lo2 = max(0, pos - w)
                hi2 = min(n, pos + w + 1)
                amp = 0.0
                peak_at = pos
                for k in range(lo2, hi2):
                    av = a[k] if a[k] >= 0.0 else -a[k]
                    if av > amp:
                        amp = av
                        peak_at = k
                half = amp * 0.5
                if half > 0.0:
                    k = peak_at
                    while k > 0:
                        av = a[k - 1] if a[k - 1] >= 0.0 else -a[k - 1]
                        if av >= half:
                            k -= 1
                        else:
                            break
                    peak_at = k
                pos = peak_at
                if detected and pos - detected[-1][1] < 2:
                    if strength >= detected[-1][0]:
                        detected[-1] = (strength, pos)
                    continue
                detected.append((strength, pos))

        # 起始瞬态：信号一开始就处于高能量并随后显著衰减
        if energy and energy[0] > 0.0:
            following = energy[1] if len(energy) > 1 else 0.0
            if following == 0.0 or energy[0] > 2.0 * following:
                if not detected or detected[0][1] > hop:
                    detected.insert(0, (energy[0], 0))

        result = sorted({pos for _, pos in detected})
        self._last_detected = result
        return result

    # ------------------------------------------------------------------
    # 时间扭曲
    # ------------------------------------------------------------------
    def warp(self, samples, targets):
        """按目标瞬态位置做分段线性时间扭曲，返回浮点采样列表。"""
        a = self._as_sample_list(samples)
        tgt = self._as_target_list(targets)
        n = len(a)
        out_len = int(math.floor(tgt[-1])) + 1

        transients = self.detect(a)
        anchors = []
        for i in range(min(len(transients), len(tgt))):
            anchors.append((float(tgt[i]), float(transients[i])))

        spans = self._build_spans(anchors, n, out_len)

        # 单调性：所有段斜率非负且锚点递增 -> 映射非折叠
        self._last_monotone = True
        prev_span = None
        for (ya, yb, slope, xa) in spans:
            if slope < 0.0:
                self._last_monotone = False
                break
            if prev_span is not None and ya < prev_span[0]:
                self._last_monotone = False
                break
            prev_span = (ya, yb)

        out = self._render(a, spans, out_len)
        self._last_length = out_len

        # 能量归一（全局增益）
        ein = 0.0
        for v in a:
            ein += v * v
        eout = 0.0
        for v in out:
            eout += v * v
        if ein > 0.0 and eout > 0.0:
            gain = math.sqrt(ein / eout)
            if abs(gain - 1.0) > 1e-15:
                out = [v * gain for v in out]
        return out

    def _build_spans(self, anchors, n, out_len):
        """构造分段映射段列表 (y_start, y_end, slope, x_at_start)。

        * 每个锚点处取一段短“瞬态块”（斜率 1，原样重放瞬态样本）；
        * 块与块之间是严格线性的非瞬态段（段内按比例伸缩）；
        * 映射连续、单调，锚点对齐，末端到达源末尾。
        """
        trans = self._TRANSIENT_SPAN
        spans = []
        if not anchors:
            # 未检测到瞬态：把整个源信号线性重采样到目标时间轴
            if out_len > 1 and n > 1:
                spans.append((0.0, float(out_len),
                              (n - 1) / float(out_len - 1), 0.0))
            else:
                spans.append((0.0, float(out_len), 0.0, 0.0))
            return spans

        pts = [(float(y), float(x)) for y, x in anchors]
        # 去重/保证 y、x 均严格递增
        clean = [pts[0]]
        for y, x in pts[1:]:
            if y <= clean[-1][0]:
                clean[-1] = (clean[-1][0], max(clean[-1][1], x))
            elif x <= clean[-1][1]:
                clean.append((y, clean[-1][1] + 1.0))
            else:
                clean.append((y, x))
        pts = clean
        m = len(pts)

        # 每个锚点的瞬态块长度（输出/源两侧相同），块尾后必须保留
        # 至少一个非瞬态样本（末锚点之后直接进入尾部伸缩段）
        blocks = []
        for k in range(m):
            y, x = pts[k]
            ny = pts[k + 1][0] if k + 1 < m else float(out_len)
            nx = pts[k + 1][1] if k + 1 < m else float(n)
            t = min(trans, ny - y, nx - x)
            if k + 1 < m:
                t = min(t, (ny - y) * 0.5, (nx - x) * 0.5)
            blocks.append(max(0, int(t)))

        # 相邻锚点间的非瞬态段严格线性；段尾停在瞬态样本前 guard 个样本，
        # 避免插值把瞬态样本“拖”成渐入斜坡（破坏 ≤1 采样定位）。
        guard = 1
        segs = []  # (ya, xa, yb, xb)
        y = 0.0
        x = 0.0
        for k in range(m):
            yk, xk = pts[k]
            if yk > y:
                xb = xk - guard
                if xb < x:
                    xb = x
                segs.append((y, x, yk, xb))
            y, x = yk, xk
            t = blocks[k]
            if t > 0:
                segs.append((y, x, y + t, x + t))
                y += t
                x += t
        if out_len > y:
            ny = float(out_len)
            nx = float(max(x, n - 1))
            segs.append((y, x, ny, nx))
        for ya, xa, yb, xb in segs:
            if yb <= ya:
                continue
            if xb < xa:
                xb = xa
            spans.append((ya, yb, (xb - xa) / (yb - ya), xa))
        return spans

    @staticmethod
    def _render(a, spans, out_len):
        """按段线性插值生成输出。"""
        n = len(a)
        out = []
        append = out.append
        last = n - 1
        for (ya, yb, slope, xa) in spans:
            start = int(math.ceil(ya))
            end = int(math.ceil(yb))
            if start < 0:
                start = 0
            if end > out_len:
                end = out_len
            if start >= end:
                continue
            base = xa - ya * slope
            for y in range(start, end):
                x = base + y * slope
                if x <= 0.0:
                    append(a[0])
                    continue
                if x >= last:
                    append(a[last])
                    continue
                i = int(x)
                frac = x - i
                v0 = a[i]
                append(v0 + (a[i + 1] - v0) * frac)
        # 理论上必为 out_len；防御性补齐/截断
        if len(out) < out_len:
            fill = a[last] if n else 0.0
            out.extend([fill] * (out_len - len(out)))
        elif len(out) > out_len:
            del out[out_len:]
        return out

    # ------------------------------------------------------------------
    # 度量
    # ------------------------------------------------------------------
    def monotone(self):
        """最近一次 warp 的映射是否单调（不折叠）。"""
        return bool(self._last_monotone)

    def energy_error(self, samples, targets):
        """扭曲后总能量与输入总能量的相对误差。

        warp 最后会做全局增益归一，因此该值应远小于 1%。
        """
        out = self.warp(samples, targets)
        a = self._as_sample_list(samples)
        ein = 0.0
        for v in a:
            ein += v * v
        eout = 0.0
        for v in out:
            eout += v * v
        if ein == 0.0:
            return 0.0 if eout == 0.0 else 1.0
        return float(abs(eout - ein) / ein)

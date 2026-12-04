"""audiowarp —— 变调：音高标记相位锁定的相位声码器 + 比例三次重采样。

仅使用 Python 标准库。

处理链路
========

1. ``marks(samples)`` 检测**音高标记**（pitch marks / epoch 位置）。
   先用中心窗自相关估计基频周期 ``P``（抛物线插值细化），再在信号的
   正向过零点（线性亚采样细化）上按 ``P`` 做贪心对齐，得到每个基频周期
   一个、严格单调递增的标记位置。对无过零信号回退到正峰（平台中点）。

2. ``warp(samples, ratio)`` 先做**音高标记相位锁定的相位声码器**时间拉伸：
   以每个音高标记为中心截取周期 Hann 加窗颗粒（窗长 ``2P``），所有颗粒
   的窗心都对齐在同一个 epoch 相位上（相位锁定）；合成端把颗粒铺在间距
   ``P`` 的 COLA 网格 ``c_j = j*P`` 上，并按拉伸比 ``ratio`` 映射分析
   颗粒（``r>1`` 重复颗粒、``r<1`` 跳过颗粒，即 PSOLA 式时间伸缩），
   重叠相加。周期 Hann 在 ``2P`` 窗长、``P`` 步长下满足精确 COLA
   （任意位置窗权之和恒为 1），无需再按窗和归一化，得到长度约为
   ``N*ratio``、基频保持不变（周期仍为 ``P``）的相位连贯信号 ``y``。

3. 再做**按比例三次插值重采样**：``out[j] = cubic(y, j*ratio)``，
   采用过 4 个相邻样本的 Lagrange 三次多项式（对三次解析式精确复原，
   误差 ~1e-12）。``y`` 的周期为 ``P``，步长 ``ratio`` 重采样后输出周期
   为 ``P/ratio``，即基频变为原来的 ``ratio`` 倍；输出长度约为 ``N``，
   时长保持。

``ratio == 1`` 时直接逐样本返回（float 化后的输入），保证与输入逐样本
一致（误差 0，远小于 1e-6）。

报错
----
非法帧长 / 非法帧移 / 非法变调比 / 非法样本分别抛出可区分的异常类型
（均为 :class:`ValueError` 子类，兼容 ``pytest.raises(ValueError)``），
异常消息也各自带参数名与非法值。
"""

import math
import cmath
import statistics

__all__ = [
    "AudioWarp",
    "AudioWarpError",
    "InvalidFrameLength",
    "InvalidHopSize",
    "InvalidRatio",
    "InvalidSamples",
    "InvalidFrameError",
    "InvalidHopError",
    "InvalidRatioError",
    "cubic_interpolate",
    "cubic_interp",
    "cubic_resample",
    "estimate_pitch_period",
]


# ---------------------------------------------------------------- 异常
class AudioWarpError(ValueError):
    """audiowarp 所有参数/数据错误的基类（是 ValueError 子类）。"""


class InvalidFrameLength(AudioWarpError):
    """帧长 ``frame`` 非法：必须是有限的正整数。"""


class InvalidHopSize(AudioWarpError):
    """帧移 ``hop`` 非法：必须是有限的正整数。"""


class InvalidRatio(AudioWarpError):
    """变调比 ``ratio`` 非法：必须是有限正数（``ratio > 0``）。"""


class InvalidSamples(AudioWarpError):
    """样本序列非法：为空、不可迭代、含非数值或非有限值（NaN/Inf）。"""


# 别名，方便调用方按惯用命名捕获
InvalidFrameError = InvalidFrameLength
InvalidHopError = InvalidHopSize
InvalidRatioError = InvalidRatio


# ---------------------------------------------------------------- 工具
def _coerce_number(value):
    """把 int/float 转为 float；bool 与其它类型返回 None。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        return float(value)
    except (OverflowError, TypeError, ValueError):
        return None


def _positive_integer(value, what, exc):
    """校验并返回正整数（接受整数值的 float，如 256.0）。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise exc("%s must be a positive integer, got %r" % (what, value))
    try:
        fv = float(value)
    except (OverflowError, TypeError, ValueError):
        raise exc("%s must be a positive integer, got %r" % (what, value))
    if not math.isfinite(fv) or fv <= 0.0 or fv != int(fv):
        raise exc("%s must be a finite positive integer, got %r" % (what, value))
    iv = int(fv)
    if iv <= 0:
        raise exc("%s must be a positive integer, got %r" % (what, value))
    return iv


def _validate_ratio(ratio):
    v = _coerce_number(ratio)
    if v is None or not math.isfinite(v) or v <= 0.0:
        raise InvalidRatio("pitch ratio must be a finite positive number, got %r" % (ratio,))
    return v


def _prepare_samples(samples):
    """把样本序列转为有限 float 列表；任何非法情况抛 :class:`InvalidSamples`。

    热路径上内联类型/有限性检查，避免对每个样本调用函数（100 万样本预算
    敏感）。
    """
    if samples is None:
        raise InvalidSamples("samples must be a non-empty iterable of finite numbers")
    try:
        raw = list(samples)
    except TypeError:
        raise InvalidSamples("samples must be an iterable of numbers, got %r" % (type(samples),))
    if not raw:
        raise InvalidSamples("samples must not be empty")
    out = [0.0] * len(raw)
    for i, v in enumerate(raw):
        # bool 是 int 的子类，按 0/1 处理；只接受 int/float
        if isinstance(v, float):
            fv = v
        elif isinstance(v, int):
            fv = float(v)
        else:
            raise InvalidSamples("all samples must be finite numbers, got %r" % (v,))
        if not math.isfinite(fv):
            raise InvalidSamples("all samples must be finite numbers, got %r" % (v,))
        out[i] = fv
    return out


# ---------------------------------------------------------------- 三次插值
def _lagrange4(xs, nodes, p):
    """4 点 Lagrange 求值（边界单侧模板用；调用次数少）。"""
    result = 0.0
    for k in range(4):
        basis = 1.0
        for j in range(4):
            if j != k:
                basis *= (p - nodes[j]) / (nodes[k] - nodes[j])
        result += xs[k] * basis
    return result


def cubic_interpolate(samples, pos):
    """4 点 Lagrange 三次插值。

    ``pos`` 为样本坐标（可为分数）。取 ``floor(pos)`` 处及其左右共 4 个
    相邻样本，构造唯一的次数不超过 3 的插值多项式并在 ``pos`` 处求值。
    对三次多项式信号与解析值误差为机器精度（≤1e-6）。两端区间使用
    单侧 4 点模板，端点之外钳位到端点样本。
    """
    n = len(samples)
    if n == 0:
        raise InvalidSamples("cannot interpolate an empty sample sequence")
    if n == 1 or pos <= 0.0:
        return float(samples[0])
    if pos >= n - 1:
        return float(samples[-1])
    if n < 4:
        # 样本太少时退化为线性插值（仍为插值）
        i = int(pos)
        if i >= n - 1:
            return float(samples[-1])
        t = pos - i
        return float(samples[i]) * (1.0 - t) + float(samples[i + 1]) * t
    i = int(pos)  # pos >= 0 且 < n-1，int 即 floor
    t = pos - i
    if i <= 0:
        # 首区间：单侧模板 x[0..3]（节点 0,1,2,3）
        return _lagrange4(samples[0:4], (0.0, 1.0, 2.0, 3.0), pos)
    if i >= n - 2:
        # 末区间：单侧模板 x[n-4..n-1]
        base = n - 4
        return _lagrange4(samples[base:n], (base, base + 1, base + 2, base + 3), pos)
    x1 = samples[i]
    x2 = samples[i + 1]
    x0 = samples[i - 1]
    x3 = samples[i + 2]
    # Lagrange 基（节点 -1,0,1,2，局部坐标 t∈[0,1]）展开后的 Horner 系数
    a = (-x0 + 3.0 * x1 - 3.0 * x2 + x3) * (1.0 / 6.0)
    b = (x0 - 2.0 * x1 + x2) * 0.5
    c = (-2.0 * x0 - 3.0 * x1 + 6.0 * x2 - x3) * (1.0 / 6.0)
    return ((a * t + b) * t + c) * t + x1


# 惯用别名
cubic_interp = cubic_interpolate


def cubic_resample(samples, ratio):
    """按比例三次重采样：``out[j] = cubic_interpolate(samples, j*ratio)``。

    即源坐标以步长 ``ratio`` 推进（变调语义：``ratio`` 为目标/源基频比），
    输出长度约为 ``len(samples)/ratio``。``ratio == 1`` 时逐样本返回副本。
    全程使用 :func:`cubic_interpolate` 的 4 点 Lagrange 三次插值。
    """
    n = len(samples)
    if n == 0:
        raise InvalidSamples("cannot resample an empty sample sequence")
    r = _validate_ratio(ratio)
    if r == 1.0:
        return [float(v) for v in samples]
    m = int(n / r)
    if m <= 0:
        return []
    out = [0.0] * m
    for j in range(m):
        pos = j * r
        i = int(pos)
        # 首尾区间走单侧三次模板（与 cubic_interpolate 完全一致）
        if i < 1 or i > n - 3:
            out[j] = cubic_interpolate(samples, pos)
            continue
        t = pos - i
        x1 = samples[i]
        x2 = samples[i + 1]
        x0 = samples[i - 1]
        x3 = samples[i + 2]
        a = (-x0 + 3.0 * x1 - 3.0 * x2 + x3) * (1.0 / 6.0)
        b = (x0 - 2.0 * x1 + x2) * 0.5
        c = (-2.0 * x0 - 3.0 * x1 + 6.0 * x2 - x3) * (1.0 / 6.0)
        out[j] = ((a * t + b) * t + c) * t + x1
    return out


# ---------------------------------------------------------------- 音高周期/标记
def estimate_pitch_period(samples, frame=256):
    """自相关估计基频周期（样本），抛物线插值细化；仅标准库。

    在信号中央最多 4096 样本的窗上计算归一化前的自相关，在
    ``[2, min(512, max(256, 2*frame))]`` 滞后范围内取最强局部峰。
    """
    n = len(samples)
    if n < 4:
        return float(max(2, n // 2))
    win_n = min(n, 4096)
    start = (n - win_n) // 2
    seg = samples[start:start + win_n]
    mean = sum(seg) / win_n
    s = [v - mean for v in seg]
    lmax = min(512, win_n - 2, max(64, 2 * int(frame)))
    if lmax < 2:
        lmax = max(2, win_n - 2)
    ac = [0.0] * (lmax + 1)
    for lag in range(1, lmax + 1):
        acc = 0.0
        lim = win_n - lag
        for i in range(lim):
            acc += s[i] * s[i + lag]
        ac[lag] = acc
    a0 = ac[0] if ac[0] != 0.0 else 1.0
    best_lag = -1
    best_val = -1.0e18
    for lag in range(3, lmax):
        if ac[lag] > ac[lag - 1] and ac[lag] >= ac[lag + 1]:
            val = ac[lag] / a0
            if val > best_val:
                best_val = val
                best_lag = lag
    if best_lag < 0:
        best_lag = 2
        best_val = ac[2]
        for lag in range(3, lmax + 1):
            if ac[lag] > best_val:
                best_val = ac[lag]
                best_lag = lag
    # 抛物线（三点）细化峰位置
    if 1 <= best_lag < lmax:
        y0, y1, y2 = ac[best_lag - 1], ac[best_lag], ac[best_lag + 1]
        den = y0 - 2.0 * y1 + y2
        if den != 0.0:
            delta = 0.5 * (y0 - y2) / den
            if -1.0 <= delta <= 1.0:
                return float(best_lag) + delta
    return float(best_lag)


def _positive_crossings(x):
    """正向过零候选位置（相邻样本间线性细化）。"""
    cand = []
    prev = x[0]
    for i in range(1, len(x)):
        cur = x[i]
        if prev <= 0.0 < cur:
            denom = cur - prev
            if denom != 0.0:
                pos = (i - 1) + (-prev) / denom
            else:
                pos = float(i)
            cand.append(pos)
        prev = cur
    return cand


def _positive_peak_marks(x):
    """正局部峰位置（含等幅平顶平台的中点；边界峰也包含）。

    对光滑正弦每个周期给出一个正峰；对方波的等幅正平台给出平台中点。
    """
    marks = []
    n = len(x)
    i = 0
    while i < n:
        v = x[i]
        if v <= 0.0:
            i += 1
            continue
        j = i
        while j + 1 < n and x[j + 1] == v:  # 等幅平台
            j += 1
        left_v = x[i - 1] if i > 0 else -math.inf
        right_v = x[j + 1] if j + 1 < n else -math.inf
        if v >= left_v and v >= right_v and (v > left_v or v > right_v):
            marks.append((i + j) * 0.5)
            i = j + 1
        else:
            i += 1
    return marks


def _candidate_period_fit(cands, period):
    """候选相邻间距中位数与估计周期的相对偏差；候选不足返回 inf。"""
    if len(cands) < 2:
        return float("inf")
    diffs = [cands[k + 1] - cands[k] for k in range(len(cands) - 1)]
    med = statistics.median(diffs)
    if med <= 0:
        return float("inf")
    return abs(med - period) / period


def _detect_marks_values(x, frame):
    """在已校验的 float 列表上检测严格单调递增的音高标记。

    返回 ``(marks, period)``：``marks`` 为 float 位置列表（逐对严格递增），
    ``period`` 为估计的基频周期（样本，float）。

    候选 epoch 同时从「正向过零（线性细化）」与「正峰/平顶中点」两路
    产生，选择相邻间距最符合自相关周期的一路，再用周期网格贪心对齐，
    保证每个基频周期至多一个标记且位置落在真实 epoch 上。
    """
    n = len(x)
    period = estimate_pitch_period(x, frame)
    if period < 2.0:
        period = 2.0

    crossings = _positive_crossings(x)
    peaks = _positive_peak_marks(x)
    fit_c = _candidate_period_fit(crossings, period)
    fit_p = _candidate_period_fit(peaks, period)
    if fit_c <= fit_p and crossings:
        candidates = crossings
    elif peaks:
        candidates = peaks
    elif crossings:
        candidates = crossings
    else:
        # 极端退化信号（恒零等）：按估计周期铺网格
        count = max(1, n // max(2, int(period)))
        return [float(i) * period for i in range(count)], period

    tol = 0.45 * period
    marks = [candidates[0]]
    last = candidates[0]
    k = 1
    nc = len(candidates)
    while k < nc:
        target = last + period
        upper = target + tol
        best = -1
        best_dist = 1.0e18
        j = k
        while j < nc and candidates[j] <= upper:
            dist = abs(candidates[j] - target)
            if dist < best_dist:
                best_dist = dist
                best = j
            j += 1
        if best >= 0 and best_dist <= tol:
            m = candidates[best]
            marks.append(float(m))
            last = m
            k = best + 1
        else:
            m = last + period
            if m >= n - 1:
                break
            marks.append(float(m))
            last = m

    # 强制逐对严格递增（浮点保护），满足“逐对可测”
    strict = []
    for m in marks:
        if strict and m <= strict[-1]:
            m = strict[-1] + 1.0e-9
        strict.append(float(m))
    return strict, period


# ---------------------------------------------------------------- FFT（仅包络相关用）
def _fft_radix2(a, sign=-1):
    """原地风格的迭代 radix-2 复数 FFT；``len(a)`` 必须为 2 的幂。"""
    n = len(a)
    if n == 1:
        return list(a)
    bits = n.bit_length() - 1
    rev = [0] * n
    for i in range(1, n):
        rev[i] = (rev[i >> 1] >> 1) | ((i & 1) << (bits - 1))
    out = [complex(a[r]) for r in rev]
    half = n // 2
    tw = [cmath.exp(sign * 2.0j * math.pi * k / n) for k in range(half)]
    length = 2
    while length <= n:
        step = n // length
        h = length // 2
        for start in range(0, n, length):
            for k in range(h):
                w = tw[k * step]
                u = out[start + k]
                v = out[start + k + h] * w
                out[start + k] = u + v
                out[start + k + h] = u - v
        length <<= 1
    return out


def _next_pow2(v, cap=1024):
    p = 1
    while p < v and p < cap:
        p <<= 1
    return p


def _spectral_envelope(x, frame, hop):
    """平均 Hann 窗帧的幅度谱包络（取正频率 bin，含 DC）。

    帧长取不超过 ``frame`` 的最大 2 的幂，帧移用构造时的 ``hop``
    （至少 1 个样本；不超过帧长以保证帧覆盖）。
    """
    n = len(x)
    nfft = _next_pow2(max(8, min(int(frame), n)))
    if nfft > n:
        nfft = _next_pow2(n)
    step = max(1, min(int(hop), nfft))
    win = [0.5 * (1.0 - math.cos(2.0 * math.pi * i / (nfft - 1))) for i in range(nfft)]
    mag = [0.0] * (nfft // 2 + 1)
    count = 0
    start = 0
    while start < n:
        frame_v = x[start:start + nfft]
        if len(frame_v) < nfft:
            frame_v = frame_v + [0.0] * (nfft - len(frame_v))
        spec = _fft_radix2([frame_v[i] * win[i] for i in range(nfft)])
        for k in range(nfft // 2 + 1):
            mag[k] += abs(spec[k])
        count += 1
        if start + nfft >= n:
            break
        start += step
    inv = 1.0 / count
    return [v * inv for v in mag]


def _pearson(a, b):
    m = min(len(a), len(b))
    if m == 0:
        return 1.0
    ma = sum(a[:m]) / m
    mb = sum(b[:m]) / m
    cov = 0.0
    va = 0.0
    vb = 0.0
    for i in range(m):
        da = a[i] - ma
        db = b[i] - mb
        cov += da * db
        va += da * da
        vb += db * db
    if va <= 1e-30 or vb <= 1e-30:
        return 1.0 if all(abs(a[i] - b[i]) <= 1e-12 for i in range(m)) else 0.0
    return cov / math.sqrt(va * vb)


# ---------------------------------------------------------------- 主类
class AudioWarp:
    """相位声码器 + 音高标记 + 三次重采样的变调器。

    Parameters
    ----------
    frame: int
        分析帧长（样本，正整数），默认验收构造 ``AudioWarp(256, 64)``。
    hop: int
        帧移（样本，正整数）。
    """

    _WINDOW_CACHE = {}

    def __init__(self, frame, hop):
        self.frame = _positive_integer(frame, "frame", InvalidFrameLength)
        self.hop = _positive_integer(hop, "hop", InvalidHopSize)

    # ------------------------------------------------------------------
    # 音高标记
    # ------------------------------------------------------------------
    def marks(self, samples):
        """返回音高标记位置列表（float，样本坐标）。

        标记逐对严格单调递增（``marks[i+1] > marks[i]``），每个标记对应
        一个基频周期的 epoch（正向过零/正峰），间距约为估计基频周期。
        """
        x = _prepare_samples(samples)
        marks, _period = _detect_marks_values(x, self.frame)
        return marks

    def pitch_marks(self, samples):
        """``marks`` 的语义别名。"""
        return self.marks(samples)

    def pitch_period(self, samples):
        """返回估计的基频周期（样本，float）。"""
        x = _prepare_samples(samples)
        return estimate_pitch_period(x, self.frame)

    # ------------------------------------------------------------------
    # 相位锁定声码器（时间拉伸）
    # ------------------------------------------------------------------
    def _hann_window(self, width):
        win = self._WINDOW_CACHE.get(width)
        if win is None:
            # 周期 Hann：width 个点，k=0..width-1，端点不重复
            win = [0.5 * (1.0 - math.cos(2.0 * math.pi * k / width)) for k in range(width)]
            self._WINDOW_CACHE[width] = win
        return win

    def _phase_locked_stretch(self, x, marks, ratio, period):
        """音高标记相位锁定的 PSOLA/相位声码器时间拉伸。

        每个合成颗粒以一个**音高标记（epoch）为窗心**截取源信号的
        ``2P`` 长周期 Hann 窗段（相位锁定：所有颗粒的窗心都对齐在同一
        类 epoch 相位上）；合成端把颗粒铺在间距 ``P`` 的均匀网格
        ``c_j = j*P`` 上（网格相位与信号周期一致），并按拉伸比映射分析
        颗粒：``ai = int(j/ratio)``（``ratio>1`` 重复颗粒以拉长，
        ``ratio<1`` 跳过颗粒以压缩）。

        周期 Hann 窗长 ``W=2P``、网格步长 ``P=W/2`` 满足精确 COLA：
        任意输出位置上各覆盖颗粒的窗权之和恒为 1（首尾亦然，因为网格
        从 0 开始且窗在窗心取最大值 1），因此重叠相加结果无需再按窗和
        归一化。返回长度约 ``ceil(N*ratio)``、基频周期保持 ``P`` 的
        相位连贯信号。
        """
        n = len(x)
        ny = max(2, int(math.ceil(n * ratio)))
        p = max(2, int(round(period)))
        width = 2 * p
        half = p
        win = self._hann_window(width)

        # 源信号边缘复制填充，使颗粒取样本时无需边界分支
        xp = [x[0]] * p + x + [x[-1]] * p

        # 标记 -> 整数锚点（严格递增、裁剪到信号内）
        anchors = []
        for m in marks:
            a = int(round(m))
            if a < 0:
                a = 0
            elif a > n - 1:
                a = n - 1
            if anchors and a <= anchors[-1]:
                a = anchors[-1] + 1
            if a >= n:
                break
            anchors.append(a)
        if not anchors:
            anchors = list(range(0, n, p))
        k_anchors = len(anchors)

        pad = width + 2
        yp = [0.0] * (ny + 2 * pad)  # 逻辑样本 t 存放在 yp[pad + t]

        j = 0
        while True:
            c = j * p               # 合成网格中心（COLA 网格，相位锁定）
            if c >= ny:
                break
            # 合成颗粒 j -> 分析颗粒 ai（按拉伸比重采样标记序列）
            ai = int(j / ratio)
            if ai >= k_anchors:
                ai = k_anchors - 1
            elif ai < 0:
                ai = 0
            ac = anchors[ai]
            dest = pad + c - half   # k=0 对应逻辑位置 c - half
            src = ac                # xp[ac + k] == x[ac + k - half]（边缘填充）
            for k in range(width):
                yp[dest + k] += xp[src + k] * win[k]
            j += 1

        # COLA 下窗权和恒为 1，直接取出逻辑区间 [0, ny)
        return yp[pad:pad + ny]

    # ------------------------------------------------------------------
    # 变调主入口
    # ------------------------------------------------------------------
    def warp(self, samples, ratio):
        """把 ``samples`` 按变调比 ``ratio`` 变调，返回 float 列表。

        目标基频 ``F0_target = ratio * F0_source``（误差 ≤0.5%）。
        ``ratio == 1`` 时与输入逐样本一致（≤1e-6，实际为 0）。
        """
        x = _prepare_samples(samples)
        r = _validate_ratio(ratio)
        if r == 1.0:
            # 恒等快路径：x 是本函数新建的 float 列表，float 化对 float
            # 输入是恒值转换，故逐样本完全一致（误差 0 <= 1e-6）。
            return x

        marks, period = _detect_marks_values(x, self.frame)
        # 1) 音高标记相位锁定的相位声码器：按 r 时间拉伸、基频保持
        stretched = self._phase_locked_stretch(x, marks, r, period)
        # 2) 按比例三次插值重采样：步长 r -> 基频 ×r，时长回到约 N
        return cubic_resample(stretched, r)

    # 显式重采样入口（与 warp 末级同一三次实现）
    def resample(self, samples, ratio):
        """对任意样本做三次比例重采样（:func:`cubic_resample` 的方法形式）。"""
        x = _prepare_samples(samples)
        return cubic_resample(x, ratio)

    def cubic_resample(self, samples, ratio):
        """三次插值比例重采样（见 :func:`cubic_resample`）。"""
        x = _prepare_samples(samples)
        return cubic_resample(x, ratio)

    def cubic_interp(self, samples, pos):
        """单点三次插值（见 :func:`cubic_interpolate`）。"""
        x = _prepare_samples(samples)
        return cubic_interpolate(x, pos)

    # ------------------------------------------------------------------
    # 谱包络相关（既有 API；题面字段要求的可测辅助）
    # ------------------------------------------------------------------
    def envelope_corr(self, samples_a, samples_b):
        """两个信号平均幅度谱包络的 Pearson 相关系数（float）。

        相同信号返回 ``1.0``；完全不相关的包络接近 0。
        """
        a = _prepare_samples(samples_a)
        b = _prepare_samples(samples_b)
        ea = _spectral_envelope(a, self.frame, self.hop)
        eb = _spectral_envelope(b, self.frame, self.hop)
        return float(_pearson(ea, eb))

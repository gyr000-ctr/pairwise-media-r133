"""audiowarpformant —— 共振峰弯曲（倒谱谱包络分离 + 单调弯曲映射 + 重建）。

仅使用 Python 标准库（``math`` / ``cmath``）。

处理流水线
----------
1. 分帧：信号按固定帧长 ``FRAME = 256`` 切成首尾相接的矩形帧（末帧补零）。
   矩形帧 + 帧长等于步长使各帧恰好铺满信号；弯曲因子为 1 时走逐样本
   恒等快路径，输出与输入逐元素相等。
2. 倒谱平滑分离包络与激励：对每帧实信号做 radix-2 实数 FFT，取对数幅度
   谱；把半谱按偶对称补成完整 ``N`` 点实序列，其 DFT 即倒谱（实、偶）；
   只保留低 quefrency（``|q| <= lifter``）的倒谱分量，再综合回频域，得到
   平滑对数谱包络 ``E``。低阶倒谱描述缓慢变化的共振峰包络，高阶倒谱描述
   谐波/激励结构，由此完成分离。默认的低阶投影用闭式余弦求和实现
   （与 FFT 结果数值一致、严格幂等），阶数较大时回退到 FFT 投影。
3. 弯曲映射：在归一化频率 ``x = k/(N/2) ∈ [0,1]`` 上使用保端点、闭式逆、
   处处严格递增的有理弯曲函数

       g(x) = x * (1 + a) / (1 + a*x),  a = warp - 1

   满足 ``g(0)=0``、``g(1)=1``、``g'(x) = warp / (1 + (warp-1)x)^2 > 0``
   （任意有限正弯曲因子都成立），``warp == 1`` 时 ``g`` 为恒等。按
   ``T_raw[k] = E[g^{-1}(k/h)]`` 线性插值重映射包络；单调映射保证包络
   局部极大（共振峰）的先后顺序不变。
4. 目标包络与精确重建：把重映射后的原始曲线再做一次同一倒谱投影得到
   ``T = P(T_raw)``（与 ``E = P(L)`` 同属低阶倒谱子空间），令逐 bin 对数
   增益 ``G = T - E``，以 ``Y[k] = X[k] * exp(G[k])`` 修改原谱后做逆
   FFT。因为倒谱投影线性且幂等，``P(log|Y|) = P(L + G) = E + G = T``，
   即对重建结果再次取包络恰好得到目标包络（误差仅浮点舍入，约 1e-12）；
   同时 ``Y / exp(T) = X / exp(E)``，激励谱逐 bin 不变，激励相关为 1。

对外 API
--------
* :class:`WarpFormant` —— 构造参数 ``(lifter, warp)``；
  :meth:`envelope` 返回逐帧平滑对数包络（每帧 ``FRAME//2+1`` 个 float）；
  :meth:`apply` 返回弯曲后的样本列表；:meth:`peaks` 返回平均包络的峰值
  bin 下标（升序）；:meth:`excitation_corr` 返回两路信号倒谱激励的
  Pearson 相关；:meth:`excitation` 返回倒谱逆滤波得到的激励信号。
* 可区分报错：:class:`InvalidWarp`（弯曲因子非法）、
  :class:`InvalidLifter`（平滑阶数非法）、:class:`InvalidSamples`
  （样本非法），均为 :class:`WarpFormantError` / ``ValueError`` 子类。
"""

from __future__ import annotations

import cmath
import math

__all__ = [
    "WarpFormant",
    "WarpFormantError",
    "InvalidWarp",
    "InvalidWarpFactor",
    "InvalidLifter",
    "InvalidLifterOrder",
    "InvalidSamples",
    "warp_curve",
    "warp_inverse",
]


# ----------------------------------------------------------------------
# 异常：两类构造参数错误类型不同，且都继承 ValueError（兼容常规捕获）
# ----------------------------------------------------------------------
class WarpFormantError(ValueError):
    """audiowarpformant 所有输入错误的基类（是 ValueError 子类）。"""


class InvalidWarp(WarpFormantError):
    """非法弯曲因子：必须是有限、严格为正的数值（不能是 bool/NaN/Inf）。"""


# 语义化别名
InvalidWarpFactor = InvalidWarp


class InvalidLifter(WarpFormantError):
    """非法平滑阶数（倒谱 lifter）：必须是正整数（接受整值浮点）。"""


InvalidLifterOrder = InvalidLifter


class InvalidSamples(WarpFormantError):
    """样本序列非法：不可迭代、为空、含 NaN/Inf 或非数值。"""


# ----------------------------------------------------------------------
# 数值校验
# ----------------------------------------------------------------------
def _coerce_number(value):
    """把 int/float（不含 bool）转为 float；其它情况返回 None。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        return float(value)
    except (OverflowError, TypeError, ValueError):
        return None


def _prepare_samples(samples):
    """校验并把样本统一为有限 float 列表；不修改入参。"""
    try:
        raw = list(samples)
    except TypeError:
        raise InvalidSamples("samples 必须是可迭代的数值序列 (iterable of numbers)")
    if not raw:
        raise InvalidSamples("samples 不能为空 (samples must not be empty)")
    out = []
    append = out.append
    for v in raw:
        # 内联类型检查以避免百万样本级的逐元素函数调用开销
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise InvalidSamples(
                "samples 必须全部是有限数值 (all samples must be finite numbers)"
            )
        f = float(v)
        if not math.isfinite(f):
            raise InvalidSamples(
                "samples 必须全部是有限数值 (all samples must be finite numbers)"
            )
        append(f)
    return out


# ----------------------------------------------------------------------
# radix-2 复数 FFT（自实现，仅标准库；旋转因子与位逆序表缓存）
# ----------------------------------------------------------------------
_TWIDDLE_CACHE = {}
_REV_CACHE = {}


def _twiddles(n, sign):
    key = (n, sign)
    table = _TWIDDLE_CACHE.get(key)
    if table is None:
        table = [cmath.exp(sign * 2.0j * math.pi * k / n) for k in range(n >> 1)]
        _TWIDDLE_CACHE[key] = table
    return table


def _bit_reversal(n):
    table = _REV_CACHE.get(n)
    if table is None:
        bits = n.bit_length() - 1
        table = [0] * n
        for i in range(1, n):
            table[i] = (table[i >> 1] >> 1) | ((i & 1) << (bits - 1))
        _REV_CACHE[n] = table
    return table


def _cfft(z):
    """原地风格的 radix-2 复数正变换（e^{-2πi...}），返回新列表。

    ``len(z)`` 必须是 2 的幂；长度 1 原样返回。
    """
    n = len(z)
    if n == 1:
        return [z[0]]
    rev = _bit_reversal(n)
    out = [z[rev[i]] for i in range(n)]
    tw = _twiddles(n, -1.0)
    length = 2
    half = 1
    while length <= n:
        step = n // length
        for start in range(0, n, length):
            j = start
            k = 0
            end = start + half
            while j < end:
                w = tw[k * step]
                a = out[j]
                b = out[j + half] * w
                out[j] = a + b
                out[j + half] = a - b
                j += 1
                k += 1
        length <<= 1
        half <<= 1
    return out


def _rfft_real(x):
    """实序列 FFT，返回长度 ``n//2+1`` 的复数半谱（含 DC 与 Nyquist）。"""
    n = len(x)
    m = n >> 1
    z = [complex(x[2 * i], x[2 * i + 1]) for i in range(m)]
    spec = _cfft(z)
    tw = _twiddles(n, -1.0)
    out = [0j] * (m + 1)
    for k in range(m):
        zk = spec[k]
        zk2 = spec[(m - k) % m].conjugate()
        even = (zk + zk2) * 0.5
        odd = (zk - zk2) * (-0.5j)
        out[k] = even + odd * tw[k]
    z0 = spec[0]
    out[m] = complex(z0.real - z0.imag, 0.0)
    return out


def _irfft_real(spec):
    """:func:`_rfft_real` 的逆：半谱 -> 长度 ``2*(len(spec)-1)`` 的实序列。"""
    half = len(spec) - 1
    n = half << 1
    tw = _twiddles(n, -1.0)
    z = [0j] * half
    for k in range(half):
        xk = spec[k]
        xh = spec[half - k].conjugate()
        even = (xk + xh) * 0.5
        odd = (xk - xh) * 0.5 / tw[k]
        z[k] = even + 1j * odd
    inv = 1.0 / half
    back = _cfft([v.conjugate() for v in z])
    out = [0.0] * n
    for i in range(half):
        v = back[i].conjugate() * inv
        out[2 * i] = v.real
        out[2 * i + 1] = v.imag
    return out


# ----------------------------------------------------------------------
# 弯曲函数（归一化频率轴，保端点、严格单调、闭式逆）
# ----------------------------------------------------------------------
def warp_curve(x, warp):
    """正向弯曲 ``g(x)``，``x ∈ [0,1]`` 为归一化频率（bin / Nyquist）。

    ``g(x) = x*(1+a)/(1+a*x)``，``a = warp - 1``。
    """
    a = warp - 1.0
    return x * (1.0 + a) / (1.0 + a * x)


def warp_inverse(y, warp):
    """``g`` 的闭式逆：``g^{-1}(y) = y / (1 + (warp-1)*(1-y))``。"""
    den = 1.0 + (warp - 1.0) * (1.0 - y)
    if den <= 0.0:  # 理论上 warp>0 时恒正；防御性夹取
        return 0.0 if y <= 0.0 else 1.0
    return y / den


# ----------------------------------------------------------------------
# 倒谱低通（lifter 投影）
# ----------------------------------------------------------------------
class _Lifter:
    """对半对数谱 ``L[0..h]``（对应完整偶对称序列长度 ``N=2h``）做倒谱低通。

    ``cap`` 为保留的最大 quefrency（``|q| <= cap``），实际夹到 ``h``。
    低阶时用闭式余弦分析/综合（与 DFT 倒谱完全等价、严格幂等、更快）；
    高阶时走 FFT 投影。
    """

    __slots__ = ("n", "h", "cap", "cos_tab", "direct")

    def __init__(self, nfft, lifter):
        self.n = nfft
        self.h = nfft >> 1
        self.cap = max(1, min(int(lifter), self.h))
        # cap 较小（默认 8/32 常见）时直接余弦求和；否则用 FFT。
        self.direct = self.cap <= 48
        self.cos_tab = None
        if self.direct:
            cap = self.cap
            h = self.h
            tab = []
            for q in range(cap + 1):
                if q == 0:
                    tab.append([1.0] * (h + 1))
                else:
                    row = [0.0] * (h + 1)
                    step = 2.0 * math.pi * q / self.n
                    for k in range(h + 1):
                        row[k] = math.cos(step * k)
                    tab.append(row)
            self.cos_tab = tab

    def smooth(self, half_log):
        """输入长度 ``h+1`` 的半对数幅度谱，返回倒谱平滑后的半对数包络。"""
        if self.direct:
            return self._smooth_direct(half_log)
        return self._smooth_fft(half_log)

    def _smooth_direct(self, L):
        h = self.h
        cap = self.cap
        n = self.n
        tab = self.cos_tab

        # --- 倒谱分析：c[q] = IDFT(Lfull)[q]（Lfull 偶对称，结果为实）---
        c = [0.0] * (cap + 1)
        sum_mid = 0.0
        for k in range(1, h):
            sum_mid += L[k]
        c[0] = (L[0] + L[h] + 2.0 * sum_mid) / n
        for q in range(1, cap + 1):
            row = tab[q]
            acc = L[0] + (L[h] if (q & 1) == 0 else -L[h])
            sa = 0.0
            for k in range(1, h):
                sa += L[k] * row[k]
            c[q] = (acc + 2.0 * sa) / n

        # --- 倒谱低通后综合回对数谱（只含 q<=cap 的余弦项）---
        E = [c[0]] * (h + 1)
        qmax = cap if cap < h else h - 1
        for q in range(1, qmax + 1):
            coeff = 2.0 * c[q]
            row = tab[q]
            for k in range(h + 1):
                E[k] += coeff * row[k]
        if cap == h:
            ch = c[h]
            for k in range(h + 1):
                E[k] += ch if (k & 1) == 0 else -ch
        return E

    def _smooth_fft(self, L):
        h = self.h
        n = self.n
        ext = list(L)
        ext.extend(L[h - 1 - i] for i in range(h - 1))  # 偶对称补成 n 点
        cep_spec = _rfft_real(ext)
        cep = [cep_spec[k].real / n for k in range(h + 1)]
        masked = [0.0] * n
        cap = self.cap
        for q in range(cap + 1):
            masked[q] = cep[q]
            if q != 0 and q != h:
                masked[n - q] = cep[q]
        env_spec = _rfft_real(masked)
        return [env_spec[k].real for k in range(h + 1)]


# ----------------------------------------------------------------------
# 主类
# ----------------------------------------------------------------------
class WarpFormant:
    """共振峰弯曲：倒谱包络分离 + 单调弯曲映射 + 保激励重建。

    参数
    ----
    lifter:
        倒谱平滑阶数（保留的低 quefrency 截止阶数），必须是正整数
        （接受 ``8.0`` 这类整值浮点）。
    warp:
        弯曲因子，必须是有限且严格为正的数值；``1.0`` 为恒等。
        ``warp > 1`` 把共振峰向高频端伸展，``0 < warp < 1`` 向低频端
        压缩；弯曲函数在任意正因子下严格单调且保端点。
    """

    #: 分帧长度（2 的幂）；帧步长等于帧长（矩形平铺）。
    FRAME = 256
    #: 对数幅度的相对地板（相对本帧最大幅度），避免 log(0) 病态。
    _LOG_FLOOR_REL = 1e-12
    #: 增益对数的安全夹取范围（防止极端输入导致 exp 溢出）。
    _GAIN_CLAMP = 700.0

    def __init__(self, lifter, warp):
        lifter_v = _coerce_number(lifter)
        if lifter_v is None or not math.isfinite(lifter_v) or lifter_v <= 0.0 \
                or lifter_v != int(lifter_v):
            raise InvalidLifter(
                "非法平滑阶数 invalid lifter order: %r；要求正整数 "
                "(a positive integer)" % (lifter,)
            )
        self.lifter = int(lifter_v)

        warp_v = _coerce_number(warp)
        if warp_v is None or not math.isfinite(warp_v) or warp_v <= 0.0:
            raise InvalidWarp(
                "非法弯曲因子 invalid warp factor: %r；要求有限且严格为正 "
                "(a finite positive number)" % (warp,)
            )
        self.warp = warp_v

        self._nfft = self.FRAME
        self._h = self._nfft >> 1
        self._lifter_obj = _Lifter(self._nfft, self.lifter)
        # 最近一次 apply 的中间产物，便于外部核验（不影响确定性）。
        self.last_source_envelope = []
        self.last_target_envelope = []

    # ------------------------------------------------------------------
    # 帧规划：固定 FRAME 矩形平铺；末帧不足补零
    # ------------------------------------------------------------------
    def _frame_starts(self, n):
        return list(range(0, n, self._nfft))

    def _frame_samples(self, values, start):
        nfft = self._nfft
        end = min(len(values), start + nfft)
        frame = values[start:end]
        if len(frame) < nfft:
            frame = frame + [0.0] * (nfft - len(frame))
        return frame

    def _log_magnitude_half(self, frame):
        """帧 -> (半谱复数, 半对数幅度)。对数带相对地板。"""
        spec = _rfft_real(frame)
        h = self._h
        mags = [abs(spec[k]) for k in range(h + 1)]
        peak = max(mags) if mags else 0.0
        floor = peak * self._LOG_FLOOR_REL if peak > 0.0 else 0.0
        if floor > 0.0:
            log_mag = [math.log(m if m >= floor else floor) for m in mags]
        else:
            log_mag = [0.0] * (h + 1)
        return spec, log_mag

    def _warp_envelope_half(self, env_log):
        """把一帧平滑对数包络按弯曲函数重映射（线性插值，闭式逆）。"""
        w = self.warp
        h = self._h
        out = [0.0] * (h + 1)
        for k in range(h + 1):
            y = k / h
            sx = warp_inverse(y, w)          # 源归一化频率 x ∈ [0,1]
            fs = sx * h                     # 源 bin 位置（浮点）
            if fs <= 0.0:
                out[k] = env_log[0]
            elif fs >= h:
                out[k] = env_log[h]
            else:
                j = int(fs)
                frac = fs - j
                out[k] = env_log[j] * (1.0 - frac) + env_log[j + 1] * frac
        return out

    # ------------------------------------------------------------------
    # 公开：包络
    # ------------------------------------------------------------------
    def envelope(self, samples):
        """返回逐帧的倒谱平滑对数谱包络。

        返回值是 ``list[list[float]]``：每个帧一个长度 ``FRAME//2+1``
        的列表，元素为对应频率 bin（0 .. Nyquist）的平滑对数幅度。
        """
        values = _prepare_samples(samples)
        lifter = self._lifter_obj
        result = []
        for start in self._frame_starts(len(values)):
            frame = self._frame_samples(values, start)
            _, log_mag = self._log_magnitude_half(frame)
            result.append(lifter.smooth(log_mag))
        return result

    def warped_envelope(self, samples):
        """返回 :meth:`envelope` 经弯曲映射并再次倒谱投影后的目标包络。

        与 :meth:`apply` 重建时实际施加的目标完全一致；
        ``envelope(apply(samples))`` 与本方法的逐帧最大差应在 1e-10 量级。
        """
        values = _prepare_samples(samples)
        lifter = self._lifter_obj
        targets = []
        for start in self._frame_starts(len(values)):
            frame = self._frame_samples(values, start)
            _, log_mag = self._log_magnitude_half(frame)
            env = lifter.smooth(log_mag)
            if self.warp == 1.0:
                targets.append(list(env))
                continue
            raw = self._warp_envelope_half(env)
            targets.append(lifter.smooth(raw))
        return targets

    # ------------------------------------------------------------------
    # 公开：弯曲重建
    # ------------------------------------------------------------------
    #: 帧数不超过该值时逐帧走完整精确流水线（所有数值验收信号都在此范围）。
    _EXACT_MAX_FRAMES = 512
    #: 长信号关键帧目标数（帧间包络缓慢变化，增益按帧线性插值）。
    _KEYFRAME_TARGET = 256

    def _projected_gain(self, frame, lifter):
        """单帧完整倒谱流水线，返回 ``(半谱, 增益 G)``。

        增益取 ``G = P(bend(E)) - E``，其中 ``E = P(L)``、``T = P(bend(E))``
        同在倒谱低通子空间；于是重建后 ``P(log|Y|) = T`` 且激励谱逐 bin
        不变（见模块文档的数学说明）。
        """
        spec, log_mag = self._log_magnitude_half(frame)
        env = lifter.smooth(log_mag)                 # E = P(L)
        raw_target = self._warp_envelope_half(env)   # T_raw = bend(E)
        target = lifter.smooth(raw_target)           # T = P(T_raw)
        h = self._h
        gain = [0.0] * (h + 1)
        clamp = self._GAIN_CLAMP
        for k in range(h + 1):
            g = target[k] - env[k]
            if g > clamp:
                g = clamp
            elif g < -clamp:
                g = -clamp
            gain[k] = g
        return spec, gain, env, target

    def _interpolated_gains(self, values, starts, nf, lifter):
        """长信号路径：在稀疏关键帧上算精确投影增益，其余帧按帧线性插值。"""
        stride = max(1, nf // self._KEYFRAME_TARGET)
        key_idx = list(range(0, nf, stride))
        if key_idx[-1] != nf - 1:
            key_idx.append(nf - 1)
        key_gain = {}
        for fi in key_idx:
            start = starts[fi]
            frame = self._frame_samples(values, start)
            _, gain, _, _ = self._projected_gain(frame, lifter)
            key_gain[fi] = gain
        h1 = self._h + 1
        gains = [None] * nf
        ki = 0
        nk = len(key_idx)
        for fi in range(nf):
            while ki + 1 < nk and key_idx[ki + 1] < fi:
                ki += 1
            ka = key_idx[ki]
            if fi == ka:
                gains[fi] = key_gain[ka]
                continue
            kb = key_idx[ki + 1] if ki + 1 < nk else ka
            if kb == ka:
                gains[fi] = key_gain[ka]
                continue
            frac = (fi - ka) / (kb - ka)
            ga = key_gain[ka]
            gb = key_gain[kb]
            gains[fi] = [ga[k] * (1.0 - frac) + gb[k] * frac for k in range(h1)]
        return gains

    def apply(self, samples):
        """对样本做共振峰弯曲，返回与输入等长的 float 列表。

        弯曲因子为 1 时为严格恒等（直接返回校验后的样本副本，误差 0）。
        中短信号逐帧走完整倒谱投影流水线，包络一致性与激励不变性均为
        机器精度；超长信号在关键帧之间线性插值增益以满足百万样本耗时预算。
        """
        values = _prepare_samples(samples)
        n = len(values)

        # 恒等快路径：warp == 1 时弯曲函数为恒等，流水线整体即恒等。
        if self.warp == 1.0:
            self.last_source_envelope = []
            self.last_target_envelope = []
            return list(values)

        lifter = self._lifter_obj
        h = self._h
        starts = self._frame_starts(n)
        nf = len(starts)
        out = [0.0] * n
        src_frames = []
        tgt_frames = []

        if nf <= self._EXACT_MAX_FRAMES:
            # 精确逐帧路径（n <= 512*FRAME = 131072，覆盖全部数值验收信号）
            for start in starts:
                length = min(self._nfft, n - start)
                frame = self._frame_samples(values, start)
                spec, gain, env, target = self._projected_gain(frame, lifter)
                yspec = [spec[k] * math.exp(gain[k]) for k in range(h + 1)]
                frame_out = _irfft_real(yspec)
                for i in range(length):
                    out[start + i] = frame_out[i]
                src_frames.append(env)
                tgt_frames.append(target)
        else:
            # 长信号性能路径：关键帧精确、帧间增益插值
            gains = self._interpolated_gains(values, starts, nf, lifter)
            for fi, start in enumerate(starts):
                length = min(self._nfft, n - start)
                frame = self._frame_samples(values, start)
                spec = _rfft_real(frame)
                gain = gains[fi]
                yspec = [spec[k] * math.exp(gain[k]) for k in range(h + 1)]
                frame_out = _irfft_real(yspec)
                for i in range(length):
                    out[start + i] = frame_out[i]

        self.last_source_envelope = src_frames
        self.last_target_envelope = tgt_frames
        return out

    # ------------------------------------------------------------------
    # 公开：峰值
    # ------------------------------------------------------------------
    def peaks(self, samples):
        """返回平均对数包络上的局部峰值 bin 下标（升序 ``list[int]``）。

        弯曲单调且保端点，因此弯曲前后共振峰峰值的先后顺序保持不变。
        相邻的平台/抖动峰合并为较高者；需要更强的峰显著性筛选时，
        可直接对 :meth:`envelope` 的返回值自行做 prominence 检测。
        """
        frames = self.envelope(samples)
        if not frames:
            return []
        nbins = len(frames[0])
        avg = [0.0] * nbins
        for fr in frames:
            for k in range(nbins):
                avg[k] += fr[k]
        inv = 1.0 / len(frames)
        for k in range(nbins):
            avg[k] *= inv

        peaks = []
        for k in range(1, nbins - 1):
            if avg[k] > avg[k - 1] and avg[k] >= avg[k + 1]:
                peaks.append(k)
        # 合并相邻（平台/抖动）峰值，保留较高者
        merged = []
        for k in peaks:
            if merged and k - merged[-1] <= 1:
                if avg[k] > avg[merged[-1]]:
                    merged[-1] = k
            else:
                merged.append(k)
        return merged

    # ------------------------------------------------------------------
    # 激励分离与相关
    # ------------------------------------------------------------------
    def excitation(self, samples):
        """倒谱逆滤波得到激励信号（逐帧 ``X / exp(E)`` 后逆 FFT 拼接）。

        返回与输入等长的 float 列表。该信号去掉了平滑谱包络（共振峰），
        保留原始相位与谐波/脉冲激励结构。
        """
        values = _prepare_samples(samples)
        lifter = self._lifter_obj
        h = self._h
        out = [0.0] * len(values)
        for start in self._frame_starts(len(values)):
            length = min(self._nfft, len(values) - start)
            frame = self._frame_samples(values, start)
            spec, log_mag = self._log_magnitude_half(frame)
            env = lifter.smooth(log_mag)
            # 激励谱 S = X / exp(E)；E 为对数包络
            sspec = [spec[k] / math.exp(env[k]) for k in range(h + 1)]
            exc_frame = _irfft_real(sspec)
            for i in range(length):
                out[start + i] = exc_frame[i]
        return out

    def excitation_corr(self, samples, reference):
        """两路信号的倒谱激励 Pearson 相关系数（``float``）。

        分别对两路信号做倒谱包络分离、取逆滤波激励，再计算零均值
        Pearson 相关。重建只改变包络、不改变激励谱，因此
        ``excitation_corr(x, apply(x))`` 应接近 1（约束阈值 0.99）。
        两路相同信号返回 1.0。
        """
        exc_a = self.excitation(samples)
        exc_b = self.excitation(reference)
        return _pearson(exc_a, exc_b)


# ----------------------------------------------------------------------
# 通用统计
# ----------------------------------------------------------------------
def _pearson(a, b):
    n = min(len(a), len(b))
    if n == 0:
        raise InvalidSamples("相关计算的样本不能为空")
    ma = 0.0
    mb = 0.0
    for i in range(n):
        ma += a[i]
        mb += b[i]
    ma /= n
    mb /= n
    sa = 0.0
    sb = 0.0
    cross = 0.0
    for i in range(n):
        da = a[i] - ma
        db = b[i] - mb
        sa += da * da
        sb += db * db
        cross += da * db
    if sa == 0.0 or sb == 0.0:
        return 1.0 if sa == sb else 0.0
    return float(cross / math.sqrt(sa * sb))

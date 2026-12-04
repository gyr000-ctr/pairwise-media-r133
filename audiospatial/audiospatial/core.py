"""audiospatial 核心 API（简化 HRTF 空间化，仅标准库）。

方位角约定
----------
本模块统一使用球面方位角 ``az``（弧度），坐标系为右手系：

* x 轴指向听者右侧（``az = 0``）
* y 轴指向听者正前方（``az = pi/2``）
* z 轴指向头顶

即 ``az = atan2(y, x)``，取值范围 ``[-pi, pi]``。正前方为 ``pi/2``，
此时两耳完全对称（ITD = 0、ILD = 0）。

简化 HRTF
---------
用"侧向角" ``theta = asin(cos(az))``（``theta in [-pi/2, pi/2]``，
正前方为 0，右侧为正）描述声源偏离中垂面的程度：

* 耳间时间差（Woodworth 解析式）::

      ITD(theta) = (a / c) * (theta + sin(theta))

  其中 ``a`` 为头半径，``c`` 为声速。
* 耳间电平差::

      ILD(theta) = ILD_MAX * sin(theta)

  正前方为 0 dB，正侧方为 ±ILD_MAX dB。
* 左右耳增益由 ILD 折算，并做等功率归一化（``gL**2 + gR**2 == 1``）。

延迟与增益都按方位角在查找表上做线性插值（0.5° 网格），因此任意方位
角都得到连续的左右耳延迟与增益。渲染时延迟用线性插值实现分数延迟，
其相对解析式的误差远小于 1 个采样。

距离衰减
--------
``attenuation(d) = 1 / d``（参考距离 1），即与 1/d 严格成比例。

混音
----
每个声源按 ``1/d`` 衰减，并经等功率归一化的左右耳增益（``gL**2+gR**2==1``）。
多个声源按波形线性相加：混音输出严格等于各单声源输出的逐点和（未触发
防削波缩放时），因此各声源的能量按叠加自然相加；对互不相关的声源，交叉
项期望为零，总能量即各声源能量之和。叠加后若峰值绝对值超过 1.0，则对整段
立体声做一次等比例缩放，保证不削波。
"""

import math

__all__ = [
    "Spatial",
    "SpatialError",
    "InvalidRate",
    "InvalidAzimuth",
    "InvalidDistance",
    "InvalidSamples",
    "HEAD_RADIUS_M",
    "SPEED_OF_SOUND_MPS",
    "MAX_ILD_DB",
]

# 简化球形头模型参数
HEAD_RADIUS_M = 0.0875          # 头半径 8.75 cm
SPEED_OF_SOUND_MPS = 343.0      # 声速
MAX_ILD_DB = 20.0               # 正侧方的最大耳间电平差

_PI = math.pi
# 方位角查找表：[-pi, pi] 上 1° 一格，共 361 个节点
_TABLE_STEP = _PI / 180.0
_TABLE_N = 361
_MAX_ITD_S = HEAD_RADIUS_M / SPEED_OF_SOUND_MPS * (_PI / 2.0 + 1.0)


class SpatialError(ValueError):
    """空间化参数的通用错误（ValueError 子类，兼容常规异常处理）。"""


class InvalidRate(ValueError):
    """采样率非法（必须为有限正数）。"""


class InvalidAzimuth(SpatialError):
    """方位角非法（非有限值或超出 [-pi, pi]）。"""


class InvalidDistance(SpatialError):
    """距离非法（非有限值或非正数）。"""


class InvalidSamples(SpatialError):
    """样本序列非法（为空、含非有限值或不是数值序列）。"""


def _coerce_float(value):
    """把数值转为 float；非数值返回 None。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        return float(value)
    except (OverflowError, TypeError, ValueError):
        return None


def _build_table():
    """构造 (itd, gL, gR) 查找表。"""
    itds = []
    gains_l = []
    gains_r = []
    for i in range(_TABLE_N):
        az = -_PI + i * _TABLE_STEP
        s = math.cos(az)                     # 侧向因子 sin(theta)
        if abs(s) < 1e-15:
            s = 0.0
        theta = math.asin(max(-1.0, min(1.0, s)))
        itd = HEAD_RADIUS_M / SPEED_OF_SOUND_MPS * (theta + math.sin(theta))
        ild = MAX_ILD_DB * math.sin(theta)
        # 由 ILD 折算左右耳增益，再做等功率归一化
        gr = 10.0 ** (ild / 40.0)
        gl = 10.0 ** (-ild / 40.0)
        norm = 1.0 / math.sqrt(gr * gr + gl * gl)
        itds.append(itd)
        gains_l.append(gl * norm)
        gains_r.append(gr * norm)
    return tuple(itds), tuple(gains_l), tuple(gains_r)


_ITD_TABLE, _GAIN_L_TABLE, _GAIN_R_TABLE = _build_table()


def _table_index(az):
    """返回查找表的左端下标与插值系数。调用前 az 已在 [-pi, pi]。"""
    pos = (az + _PI) / _TABLE_STEP
    i = int(pos)
    if i < 0:
        return 0, 0.0
    if i >= _TABLE_N - 1:
        return _TABLE_N - 1, 0.0
    return i, pos - i


def _lookup(az):
    """按方位角插值，返回 ``(itd_seconds, gain_left, gain_right)``。"""
    i, t = _table_index(az)
    if t == 0.0:
        return _ITD_TABLE[i], _GAIN_L_TABLE[i], _GAIN_R_TABLE[i]
    itd = _ITD_TABLE[i] + (_ITD_TABLE[i + 1] - _ITD_TABLE[i]) * t
    gl = _GAIN_L_TABLE[i] + (_GAIN_L_TABLE[i + 1] - _GAIN_L_TABLE[i]) * t
    gr = _GAIN_R_TABLE[i] + (_GAIN_R_TABLE[i + 1] - _GAIN_R_TABLE[i]) * t
    return itd, gl, gr


def _validate_azimuth(az):
    v = _coerce_float(az)
    if v is None or not math.isfinite(v) or v < -_PI or v > _PI:
        raise InvalidAzimuth("invalid azimuth: %r" % (az,))
    return v


def _validate_distance(distance):
    v = _coerce_float(distance)
    if v is None or not math.isfinite(v) or v <= 0.0:
        raise InvalidDistance("invalid distance: %r" % (distance,))
    return v


def _prepare_samples(samples):
    """转为 float 列表并校验。"""
    try:
        values = list(samples)
    except TypeError:
        raise InvalidSamples("samples must be an iterable of numbers")
    if not values:
        raise InvalidSamples("samples must not be empty")
    out = []
    for v in values:
        f = _coerce_float(v)
        if f is None or not math.isfinite(f):
            raise InvalidSamples("samples must be finite numbers")
        out.append(f)
    return out


def _fractional_delay(samples, n_out, delay, gain):
    """把 samples 延迟 delay 个采样、乘 gain，补零到 n_out 长。

    采用线性插值实现分数延迟：现行系数 (1-f) 落在 floor(delay)，
    系数 f 落在 floor(delay)+1，群延迟恰为 delay。
    """
    if delay < 0.0:
        delay = 0.0
    k = int(delay)              # delay >= 0，int 即向下取整
    frac = delay - k
    # P[n+1] == samples[n - k]，P[n] == samples[n - k - 1]，越界为 0
    padded = [0.0] * (k + 1) + samples
    need = n_out + 1
    if len(padded) < need:
        padded.extend([0.0] * (need - len(padded)))
    elif len(padded) > need:
        del padded[need:]

    if frac == 0.0:
        return [gain * v for v in padded[1:]]

    # y[n] = frac * x[n-k-1] + (1-frac) * x[n-k]
    # 线性插值的群延迟恰为 k + frac。padded[n] 即 x[n-k-1]，x[n-k] 即 padded[n+1]。
    return [gain * (frac * p0 + (1.0 - frac) * p1) for p0, p1 in zip(padded, padded[1:])]


class Spatial:
    """简化 HRTF 空间化渲染器。"""

    def __init__(self, rate):
        v = _coerce_float(rate)
        if v is None or not math.isfinite(v) or v <= 0.0:
            raise InvalidRate("invalid sample rate: %r" % (rate,))
        self.rate = v
        self._rate_int = int(round(v))
        # 输出尾部预留的延迟长度（保证延迟后的信号不被截断）
        self._delay_pad = int(math.ceil((_MAX_ITD_S + 1.0 / v) * v))

    # ------------------------------------------------------------------
    # 模型查询
    # ------------------------------------------------------------------
    def itd(self, az):
        """耳间时间差（秒）。正值表示右耳先到（声源在右侧）。

        与 Woodworth 解析式在 1° 插值表上的误差远小于 1 个采样。
        """
        az = _validate_azimuth(az)
        return float(_lookup(az)[0])

    def ild(self, az):
        """耳间电平差（dB）。正值表示右耳更响（声源在右侧）。"""
        az = _validate_azimuth(az)
        _, gl, gr = _lookup(az)
        if gl == gr:
            return 0.0
        return float(20.0 * math.log10(gr / gl))

    def attenuation(self, distance):
        """距离衰减，严格等于 1/distance（参考距离 1）。"""
        return 1.0 / _validate_distance(distance)

    # ------------------------------------------------------------------
    # 渲染
    # ------------------------------------------------------------------
    def render(self, sources):
        """把多个声源渲染为立体声 ``[left, right]``（两个 float 列表）。

        ``sources`` 为 ``[(position, samples), ...]``，``position`` 为
        ``(x, y, z)``。输出长度 = 最长输入 + 最大可能 ITD（+1 采样插值余量），
        以便延迟后的信号尾部完整保留。
        """
        if sources is None:
            raise InvalidSamples("sources must be a sequence")
        try:
            items = list(sources)
        except TypeError:
            raise InvalidSamples("sources must be a sequence")

        prepared = []
        max_len = 0
        for item in items:
            try:
                position, samples = item
            except (TypeError, ValueError):
                raise InvalidSamples("each source must be (position, samples)")
            x, y, z = self._validate_position(position)
            values = _prepare_samples(samples)
            prepared.append((x, y, z, values))
            if len(values) > max_len:
                max_len = len(values)

        if not prepared:
            raise InvalidSamples("sources must not be empty")

        n_out = max_len + self._delay_pad
        out_l = None
        out_r = None

        for x, y, z, values in prepared:
            r = math.sqrt(x * x + y * y + z * z)
            if not math.isfinite(r) or r <= 0.0:
                raise InvalidDistance("source distance must be positive")
            rh = math.sqrt(x * x + y * y)
            if rh == 0.0:
                # 正上方/正下方：中垂面上，两耳对称
                az = _PI / 2.0
            else:
                az = math.atan2(y, x)
            itd_s, gl, gr = _lookup(az)
            att = 1.0 / r            # 与 1/d 严格成比例

            # 分数延迟（采样）：声源在右侧时右耳先到，左耳被延迟
            if itd_s > 0.0:
                delay_l = itd_s * self.rate
                delay_r = 0.0
            elif itd_s < 0.0:
                delay_l = 0.0
                delay_r = -itd_s * self.rate
            else:
                delay_l = 0.0
                delay_r = 0.0

            gl *= att
            gr *= att

            left = _fractional_delay(values, n_out, delay_l, gl)
            right = _fractional_delay(values, n_out, delay_r, gr)

            if out_l is None:
                out_l, out_r = left, right
            else:
                out_l = [a + b for a, b in zip(out_l, left)]
                out_r = [a + b for a, b in zip(out_r, right)]

        # 防削波：仅在峰值 > 1.0 时对整段立体声等比例缩放
        peak = max(max(out_l), max(out_r))
        trough = min(min(out_l), min(out_r))
        if trough < 0.0 and -trough > peak:
            peak = -trough
        if peak > 1.0:
            scale = 1.0 / peak
            out_l = [v * scale for v in out_l]
            out_r = [v * scale for v in out_r]

        return [out_l, out_r]

    # ------------------------------------------------------------------
    @staticmethod
    def _validate_position(position):
        try:
            x, y, z = position
        except (TypeError, ValueError):
            raise InvalidDistance("position must be an (x, y, z) triple")
        out = []
        for v in (x, y, z):
            f = _coerce_float(v)
            if f is None or not math.isfinite(f):
                raise InvalidDistance("position must contain finite numbers")
            out.append(f)
        return out[0], out[1], out[2]

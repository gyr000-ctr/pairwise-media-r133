"""audiospatial 核心 API（初始未实现，仅标准库）。"""


class Spatial:
    def __init__(self, rate):
        """构造"""
        raise NotImplementedError

    def itd(self, az):
        """耳间时间差"""
        raise NotImplementedError

    def render(self, sources):
        """渲染"""
        raise NotImplementedError

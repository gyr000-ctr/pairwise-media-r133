"""audiotransientmap 核心 API（初始未实现，仅标准库）。"""


class TransientMap:
    def __init__(self,):
        """构造"""
        raise NotImplementedError

    def detect(self, samples):
        """检测瞬态"""
        raise NotImplementedError

    def warp(self, samples, targets):
        """扭曲"""
        raise NotImplementedError

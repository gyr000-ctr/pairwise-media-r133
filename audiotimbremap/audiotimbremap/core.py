"""audiotimbremap 核心 API（初始未实现，仅标准库）。"""


class TimbreMap:
    def __init__(self, bands):
        """构造"""
        raise NotImplementedError

    def map_table(self, src, tgt):
        """映射表"""
        raise NotImplementedError

    def apply(self, samples, tgt):
        """映射"""
        raise NotImplementedError

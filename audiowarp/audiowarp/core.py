"""audiowarp 核心 API（初始未实现，仅标准库）。"""


class AudioWarp:
    def __init__(self, frame, hop):
        """构造"""
        raise NotImplementedError

    def marks(self, samples):
        """音高标记"""
        raise NotImplementedError

    def warp(self, samples, ratio):
        """变调"""
        raise NotImplementedError

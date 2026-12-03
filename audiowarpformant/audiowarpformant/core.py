"""audiowarpformant 核心 API（初始未实现，仅标准库）。"""


class WarpFormant:
    def __init__(self, lifter, warp):
        """构造"""
        raise NotImplementedError

    def envelope(self, samples):
        """包络"""
        raise NotImplementedError

    def apply(self, samples):
        """弯曲"""
        raise NotImplementedError

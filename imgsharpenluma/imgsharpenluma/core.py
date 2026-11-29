"""imgsharpenluma 核心 API（初始未实现，仅标准库）。"""


class SharpenLuma:
    def __init__(self, radius, amount, clamp):
        """构造"""
        raise NotImplementedError

    def split(self, rgb):
        """Y/C 分离"""
        raise NotImplementedError

    def apply(self, rgb):
        """锐化"""
        raise NotImplementedError

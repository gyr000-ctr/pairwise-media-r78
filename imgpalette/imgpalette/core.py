"""imgpalette 核心 API（初始未实现，仅标准库）。"""


class Palette:
    def __init__(self, colors, dither):
        """构造"""
        raise NotImplementedError

    def palette(self, image):
        """调色板"""
        raise NotImplementedError

    def apply(self, image):
        """量化"""
        raise NotImplementedError

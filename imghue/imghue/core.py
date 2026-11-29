"""imghue 核心 API（初始未实现，仅标准库）。"""


class Hue:
    def __init__(self, degrees):
        """构造"""
        raise NotImplementedError

    def rotate(self, rgb):
        """旋转"""
        raise NotImplementedError

    def to_hsv(self, rgb):
        """HSV"""
        raise NotImplementedError

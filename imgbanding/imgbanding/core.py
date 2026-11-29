"""imgbanding 核心 API（初始未实现，仅标准库）。"""


class Banding:
    def __init__(self, bits, strength, seed):
        """构造"""
        raise NotImplementedError

    def apply(self, image):
        """消除"""
        raise NotImplementedError

    def banding_score(self, image):
        """伪轮廓度量"""
        raise NotImplementedError

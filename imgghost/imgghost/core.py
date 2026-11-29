"""imgghost 核心 API（初始未实现，仅标准库）。"""


class Ghost:
    def __init__(self, strength, block):
        """构造"""
        raise NotImplementedError

    def mask(self, image):
        """处理掩码"""
        raise NotImplementedError

    def apply(self, image):
        """抑制"""
        raise NotImplementedError

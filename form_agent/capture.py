import mss
import numpy as np
from PIL import Image


class ScreenCapture:
    def __init__(self, monitor: int = 1, region=None):
        self.monitor = monitor
        self.region = region
        self.sct = mss.mss()

    def grab(self) -> Image.Image:
        mon = self.sct.monitors[self.monitor]
        area = self.region if self.region else mon
        shot = self.sct.grab(area)
        img = Image.frombytes("RGB", shot.size, shot.rgb)
        return img

    def to_np(self) -> np.ndarray:
        return np.array(self.grab())

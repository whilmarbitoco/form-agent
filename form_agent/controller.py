import pyautogui
import random
import time


class GUIController:
    def __init__(self, min_delay=0.5, max_delay=2.5, mouse_duration=0.3):
        self.min_delay = min_delay
        self.max_delay = max_delay
        self.mouse_duration = mouse_duration
        pyautogui.FAILSAFE = True

    def human_delay(self):
        time.sleep(random.uniform(self.min_delay, self.max_delay))

    def move(self, x, y):
        pyautogui.moveTo(x, y, duration=self.mouse_duration)

    def click(self):
        pyautogui.click()

    def type_text(self, text, interval=0.05):
        pyautogui.typewrite(text, interval=interval)

    def press(self, key):
        pyautogui.press(key)

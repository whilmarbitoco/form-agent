import random
import time

import pyautogui


class GUIController:
    def __init__(self, min_delay=0.5, max_delay=2.5, mouse_duration=0.3):
        self.min_delay = min_delay
        self.max_delay = max_delay
        self.mouse_duration = mouse_duration
        pyautogui.FAILSAFE = True

    def human_delay(self):
        time.sleep(random.uniform(self.min_delay, self.max_delay))

    def move(self, x, y, jitter=2):
        jitter_x = random.randint(-jitter, jitter) if jitter else 0
        jitter_y = random.randint(-jitter, jitter) if jitter else 0
        pyautogui.moveTo(x + jitter_x, y + jitter_y, duration=self.mouse_duration)

    def click(self):
        pyautogui.click()

    def type_text(self, text, interval=0.05):
        # pyautogui.typewrite interprets a literal "\n" as an Enter
        # keypress, which can prematurely submit a real form if a VLM
        # answer ever comes back multi-line — collapse to a single line.
        single_line = " ".join(text.splitlines())
        pyautogui.typewrite(single_line, interval=interval)

    def clear_field(self):
        # Home → Shift+End selects only the text inside the current input
        # line. Ctrl+A would select the entire page if no input is focused,
        # which silently nukes the form content.
        pyautogui.press("home")
        pyautogui.hotkey("shift", "end")
        pyautogui.press("delete")

    def press(self, key):
        pyautogui.press(key)

    def scroll(self):
        # Mouse-wheel scroll units are OS/app-dependent and unreliable for
        # covering a known distance; PageDown scrolls a consistent ~90% of
        # one viewport in virtually all browsers and document viewers.
        pyautogui.press("pagedown")

    def scroll_to_top(self):
        pyautogui.hotkey("ctrl", "home")

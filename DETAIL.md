Project: form-agent
Goal: Build a Python-based GUI agent that reads web forms from screen captures and fills them automatically using AI/OCR + PyAutoGUI.

Scope:
- User launches browser with form themselves
- Agent captures screen, reads questions via OCR/VLM, decides answers, and controls mouse/keyboard
- No DOM scraping, no browser automation

Architecture:
- capture.py: screen capture via mss
- reader.py: OCR via PaddleOCR + optional VLM (OpenAI-compatible)
- controller.py: PyAutoGUI wrapper with human-like delays/movements
- form_agent.py: main loop: capture → read → decide → act → repeat
- profile.py: user persona/fixed answers for consistency

Requirements:
- Python 3.13
- Dependencies: mss, paddleocr, paddlepaddle (or paddleocr-light), pyautogui, openai, pillow, numpy
- Configurable: screenshot region, OCR language, VLM endpoint, action delay

Output:
- Python package structure with working MVP
- README with setup and run instructions
- Example profile.json

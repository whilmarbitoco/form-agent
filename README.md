# form-agent

AI-powered GUI form automation agent. Reads live screen content, understands form fields via OCR and vision models, then fills answers using persona-backed decision logic and real OS mouse/keyboard input.

No browser automation. No DOM scraping. Screen-reading only.

## Stack

- Python 3.13
- mss — screen capture
- PaddleOCR — text extraction from screenshots
- OpenAI-compatible VLM — layout-aware form understanding
- PyAutoGUI — OS-level mouse and keyboard control
- PyYAML — configuration
- profile.json — persona and answer consistency

## Install

```bash
cd /opt/data/form-agent
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

## Run

```bash
python -m form_agent.main --config config.example.yml --profile profile.example.json
```

Fields that match the profile with high confidence are answered deterministically
(no model call); only ambiguous fields spend a single cached VLM call. Useful flags:

- `--region left,top,width,height` — limit capture to a screen region
- `--no-ocr` — disable PaddleOCR and read via the VLM only
- `--max-steps N` — stop after N scan cycles
- `--allow-submit` — click submit once the form is complete (off by default)

## Safety

- User launches browser manually. Agent does not control browser.
- Ctrl+Alt+Q stops the agent immediately.
- All actions go through real OS input events with randomized human-like delays.
- Refuse rules in profile.json prevent unwanted answers.

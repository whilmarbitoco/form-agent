# AGENTS.md — form-agent project context

## Project identity
- **Name:** form-agent
- **Goal:** Automate web form/questionnaire filling using AI + GUI screen interaction
- **Scope:** Screen-reading automation only. User opens browser themselves. Agent reads screen, decides, interacts.

## Key constraints
- No browser automation. No DOM scraping.
- No direct browser control at all.
- All interaction must go through OS-level GUI events (mouse, keyboard).
- All reasoning must come from what is visible on screen.

## Stack decisions
- **Capture:** mss for fast screen grabs.
- **OCR:** PaddleOCR for text extraction.
- **Vision:** OpenAI-compatible VLM for structured form understanding when OCR is ambiguous.
- **Control:** PyAutoGUI with humanized delays and movement.
- **Config:** YAML.
- **Persona/consistency:** JSON profile.

## User preferences
- Rapid prototyping and scaffolding.
- Real working code, no mocks or fabricated behavior.
- Clear separation between experimental and stable components.
- Honest reporting of limitations.

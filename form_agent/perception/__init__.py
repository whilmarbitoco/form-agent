"""Perception layer: turn the live screen into readable content.

- capture: raw screenshots via mss
- ocr: text lines via ocr.space cloud API
- vision: layout-aware understanding via an OpenAI-compatible VLM

Submodules are imported directly (e.g. ``from form_agent.perception.ocr import
OCRReader``) rather than re-exported here, so importing one heavy backend never
drags in the others — offline callers can pull in ``capture`` without httpx.
"""

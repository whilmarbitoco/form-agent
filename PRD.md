# PRD — form-agent

## Problem

Filling web forms and questionnaires manually is repetitive. Existing automation tools rely on DOM access or browser hooks, which:
- break when sites change markup
- trigger bot detection easily
- cannot see what the user actually sees

## Solution

A screen-reading GUI agent that:
1. observes the form through screen capture
2. extracts questions and answer options via OCR
3. uses a VLM plus a persona profile to choose answers
4. interacts through real mouse clicks and keystrokes

Anti-detection comes naturally from using real OS input with human timing.

## Core features

### Must have
- Monitor/region screen capture
- OCR-based question and option extraction
- Basic answer selection from profile
- Real mouse movement and keyboard typing
- Graceful stop via hotkey
- Action logging

### Should have
- VLM-assisted form parsing for complex layouts
- Cropped per-field OCR/VLM for accuracy
- Persona and fixed-answer consistency
- Humanized delays and micro-movements

### Could have
- Field-state tracking across scans
- Click-direct-from-bbox short-circuit
- Pre/post-submit validation checks
- Multi-form profile templates

## Non-goals
- Browser launching or control
- DOM scraping
- Headless/bot-friendly operation
- Fully unattended confidential form submission

## Success criteria
- A loop that can read a visible Google Form question and fill it without touching the DOM.
- Repeatable answer behavior under the same profile.
- Able to run across typical form layouts with minimal configuration.

## Risks
- OCR accuracy on styled or dense form layouts.
- Coordinate drift if screen resolution or scaling changes.
- Form validation errors from imprecise clicks or mistyped text.

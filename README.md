# SilentAssistant 🤫

> BUILDCORED ORCAS — Day 29 (Expert)

An end-to-end zero-keyboard pipeline. Your webcam watches your mouth. A vision model narrates what it sees. A local LLM responds. The response speaks itself aloud — all of it running concurrently in threaded stages with per-stage latency measurement.

---

## How It Works

```
Webcam
  │  (MediaPipe FaceMesh → mouth crop 256×256 px)
  ▼
Stage 1 — CAPTURE   thread
  │  Queue (maxsize=2, drops frames when full)
  ▼
Stage 2 — VISION    thread   ← moondream via ollama REST
  │  Queue (maxsize=2)
  ▼
Stage 3 — LLM       thread   ← qwen2.5:3b via ollama REST
  │  Queue (maxsize=2)
  ▼
Stage 4 — TTS/OUT   thread   ← pyttsx3 (optional) + terminal print
                              + per-run latency table
```

Every stage runs in its own daemon thread. Queues are bounded (`maxsize=2`) — if a downstream stage is busy the upstream frame/result is silently dropped to prevent pipeline back-pressure. This mirrors embedded DMA-buffer-full handling.

---

## Requirements

- Python 3.9+
- [ollama](https://ollama.ai) running locally (`ollama serve`)
- Models pulled:
  ```
  ollama pull moondream
  ollama pull qwen2.5:3b
  ```

---

## Python Packages

```
pip install opencv-python mediapipe numpy pyttsx3
```

> **Windows TTS note:** pyttsx3 uses the built-in Windows SAPI5 — no extra install needed.  
> **Linux TTS note:** `sudo apt install espeak` then `pip install pyttsx3`  
> TTS is optional — if pyttsx3 fails to init, the pipeline continues with text-only output.

---

## Setup

1. Clone / download this repo.
2. Install packages above.
3. Start ollama: `ollama serve`
4. Pull models (first run only):
   ```
   ollama pull moondream
   ollama pull qwen2.5:3b
   ```

---

## Usage

```bash
python silent_assistant.py
```

- A live webcam preview opens. A green rectangle shows the detected mouth crop.
- Every **3 seconds** a frame is captured and sent through the pipeline.
- After each full run the terminal prints a latency table:

```
────────────────────────────────────────────────────────────────
  RESPONSE: It looks like you're smiling. Looks like good news!
────────────────────────────────────────────────────────────────
  Latency breakdown:
    Capture  :      4.2 ms
    Vision   :   1823.5 ms
    LLM      :    941.0 ms
    TTS      :    312.7 ms
    ─────────────────────
    Pipeline :   3081.4 ms
    Wall E2E :   3091.2 ms
────────────────────────────────────────────────────────────────
```

- Press **q** in the preview window **or Ctrl-C** to stop.
- On exit, a session average latency report is printed.

---

## Common Fixes

| Problem | Fix |
|---|---|
| `ollama` not found | Add ollama to PATH or set `OLLAMA_BIN` in script |
| moondream very slow | Already set to 256 px crop; reduce `CAPTURE_INTERVAL` if you want fewer calls |
| Pipeline backs up / frames dropped | Normal — queue is bounded to 2; upstream drops gracefully |
| TTS crashes on Linux | `sudo apt install espeak` then `pip install pyttsx3` |
| No face detected | Ensure good lighting; script falls back to centre-frame crop |
| Threading deadlock | All queues use `get(timeout=1.0)` — no bare `.get()` calls |
| `moondream` REST fails | Script auto-retries via CLI subprocess |

---

## Hardware Concept: Sensor Fusion Pipeline & End-to-End Latency

This project models a classic embedded systems pattern:

| Embedded concept | Python equivalent |
|---|---|
| ISR (interrupt service routine) | `stage_capture` thread wakes on timer |
| DMA transfer | Queue `put_nowait` — zero-copy hand-off |
| DMA-full flag / frame drop | `queue.Full` exception → silent drop |
| Pipeline stage timing | `time.perf_counter()` wrapping each stage |
| ISR latency profiling | Per-stage `_ms` fields logged per run |
| End-to-end bus latency | `Wall E2E` = wall time from capture to audio out |

Measuring all four stages is the same discipline as timing ISRs and DMA transfers on real hardware — you need to know where your budget goes before you can optimise.

---

## Credits

- [MediaPipe](https://google.github.io/mediapipe/) — face mesh / mouth landmark detection
- [ollama](https://ollama.ai) — local model serving
- [moondream](https://github.com/vikhyat/moondream) — compact vision-language model
- [qwen2.5:3b](https://ollama.com/library/qwen2.5) — fast local LLM
- [pyttsx3](https://pyttsx3.readthedocs.io) — offline TTS

---

## Challenge Attribution

**BUILDCORED ORCAS — Day 29 (Expert)**  
SilentAssistant: end-to-end sensor-fusion pipeline with zero keyboard input, concurrent threading, and hardware-style latency profiling.

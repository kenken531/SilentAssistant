"""
SilentAssistant — BUILDCORED ORCAS Day 29
End-to-end zero-keyboard pipeline:
  Webcam → face/mouth crop → moondream (vision) → qwen2.5:3b (LLM) → terminal (+TTS)
All stages concurrent via threading Queues. Per-stage latency measured.

Fix log:
  v3: moondream /api/chat (not /api/generate) — correct endpoint for vision
      perf_counter for all timestamps (no time.time() clock mismatch)
      drain logic: stages exit only when queue empty AND no active upstream work
      mediapipe dropped entirely — use opencv haar cascade fallback instead
"""

import cv2
import threading
import queue
import time
import json
import base64
import os
import urllib.request
import numpy as np

# ── Optional TTS ──────────────────────────────────────────────────────────────
try:
    import pyttsx3
    _TTS_AVAILABLE = True
except ImportError:
    _TTS_AVAILABLE = False
    print("[WARN] pyttsx3 not found — TTS stage skipped (text output only)")

# ── Config ────────────────────────────────────────────────────────────────────
CAPTURE_INTERVAL = 12.0       # seconds — moondream takes 7-16s, don't flood it
FACE_SIZE        = 224        # px to resize face crop before sending to moondream
QUEUE_MAXSIZE    = 1          # drop frames when pipeline is busy
VISION_MODEL     = "moondream"
LLM_MODEL        = "qwen2.5:3b"
OLLAMA_URL       = "http://localhost:11434"

# ── Queues ────────────────────────────────────────────────────────────────────
q_vision = queue.Queue(maxsize=QUEUE_MAXSIZE)
q_llm    = queue.Queue(maxsize=QUEUE_MAXSIZE)
q_tts    = queue.Queue(maxsize=QUEUE_MAXSIZE)

# ── Active inference flags — for clean drain on shutdown ─────────────────────
_vision_active = threading.Event()
_llm_active    = threading.Event()

# ── Latency log ───────────────────────────────────────────────────────────────
latency_lock = threading.Lock()
latency_log  = []

# ── Terminal colours ──────────────────────────────────────────────────────────
CYAN    = "\033[96m"
GREEN   = "\033[92m"
YELLOW  = "\033[93m"
MAGENTA = "\033[95m"
RED     = "\033[91m"
DIM     = "\033[2m"
BOLD    = "\033[1m"
RESET   = "\033[0m"

def log(stage, msg, colour=RESET):
    ts = time.strftime("%H:%M:%S")
    print(f"{DIM}[{ts}]{RESET} {colour}{BOLD}[{stage}]{RESET} {msg}", flush=True)


# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 1 — CAPTURE
# Uses OpenCV Haar cascade for face detection (always available, no DLL issues).
# MediaPipe was dropped — tasks API crashes on this Python/DLL combo.
# ═══════════════════════════════════════════════════════════════════════════════
def _load_face_detector():
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    if os.path.exists(cascade_path):
        det = cv2.CascadeClassifier(cascade_path)
        if not det.empty():
            log("CAPTURE", "Using OpenCV Haar face detector", CYAN)
            return det
    log("CAPTURE", "Haar cascade not found — using full-frame crop fallback", YELLOW)
    return None


def _crop_face(frame, detector, size):
    h, w = frame.shape[:2]

    if detector is not None:
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(gray, scaleFactor=1.1,
                                          minNeighbors=5, minSize=(60, 60))
        if len(faces) > 0:
            x, y, fw, fh = max(faces, key=lambda r: r[2] * r[3])
            pad = int(max(fw, fh) * 0.2)
            x1 = max(0, x - pad);       y1 = max(0, y - pad)
            x2 = min(w, x + fw + pad);  y2 = min(h, y + fh + pad)
            crop = frame[y1:y2, x1:x2]
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 180), 2)
            return cv2.resize(crop, (size, size)), True

    # Fallback: centre quarter
    cy, cx   = h // 2, w // 2
    half_h   = h // 4
    half_w   = w // 4
    crop = frame[max(0, cy - half_h):cy + half_h,
                 max(0, cx - half_w):cx + half_w]
    return cv2.resize(crop, (size, size)), False


def stage_capture(stop_event):
    detector     = _load_face_detector()
    cap          = cv2.VideoCapture(0)

    if not cap.isOpened():
        log("CAPTURE", "Cannot open webcam.", RED)
        stop_event.set()
        return

    log("CAPTURE", f"Webcam open. Capturing every {CAPTURE_INTERVAL}s  (q to quit)", CYAN)
    next_capture = time.perf_counter()

    while not stop_event.is_set():
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.03)
            continue

        now = time.perf_counter()

        cv2.imshow("SilentAssistant — live  [q = quit]", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            stop_event.set()
            break

        if now < next_capture:
            continue

        next_capture = now + CAPTURE_INTERVAL
        t0           = time.perf_counter()
        crop, found  = _crop_face(frame, detector, FACE_SIZE)
        capture_ms   = (time.perf_counter() - t0) * 1000

        label = "face detected" if found else "no face — centre crop"
        payload = {
            "frame":      crop,
            "capture_ms": capture_ms,
            "t_capture":  time.perf_counter(),
        }
        try:
            q_vision.put_nowait(payload)
            log("CAPTURE", f"{label}  [{capture_ms:.1f} ms]", CYAN)
        except queue.Full:
            log("CAPTURE", "Vision queue full — frame dropped", YELLOW)

    cap.release()
    cv2.destroyAllWindows()
    log("CAPTURE", "Stage exited.", DIM)


# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 2 — VISION  (moondream via /api/generate, streaming)
# moondream on ollama uses /api/generate with a top-level "images" list.
# stream=True then read line-by-line and concatenate "response" tokens.
# This is what worked on the very first run (returned "urn") — just needed
# to read ALL lines, not just the last JSON object.
# ═══════════════════════════════════════════════════════════════════════════════
def _frame_to_b64(frame_bgr):
    _, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 75])
    return base64.b64encode(buf.tobytes()).decode()


def _moondream_describe(b64_image):
    """
    Call moondream via /api/generate with stream=True.
    Read each newline-delimited JSON chunk and join the "response" tokens.
    This is the simplest approach and the one confirmed to work.
    """
    body = json.dumps({
        "model":  VISION_MODEL,
        "prompt": "Describe what you see in one sentence.",
        "images": [b64_image],
        "stream": True,
    }).encode()

    req = urllib.request.Request(
        f"{OLLAMA_URL}/api/generate",
        data=body,
        headers={"Content-Type": "application/json"},
    )

    tokens = []
    with urllib.request.urlopen(req, timeout=120) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8").strip()
            if not line:
                continue
            try:
                chunk = json.loads(line)
                tokens.append(chunk.get("response", ""))
                if chunk.get("done", False):
                    break
            except json.JSONDecodeError:
                continue

    result = "".join(tokens).strip()
    log("VISION", f"[raw] {''.join(tokens[:60])!r}", DIM)
    return result if result else "[vision returned empty]"


def stage_vision(stop_event):
    log("VISION", f"model: {VISION_MODEL}  endpoint: /api/generate (stream)", GREEN)

    while True:
        try:
            payload = q_vision.get(timeout=1.0)
        except queue.Empty:
            if stop_event.is_set():
                break
            continue

        _vision_active.set()
        t0 = time.perf_counter()

        description = "[vision error]"
        try:
            b64         = _frame_to_b64(payload["frame"])
            description = _moondream_describe(b64)
        except Exception as e:
            log("VISION", f"Error: {e}", RED)

        vision_ms = (time.perf_counter() - t0) * 1000
        log("VISION", f"{description[:90]}  [{vision_ms:.0f} ms]", GREEN)

        payload["description"] = description
        payload["vision_ms"]   = vision_ms

        _vision_active.clear()

        try:
            q_llm.put_nowait(payload)
        except queue.Full:
            log("VISION", "LLM queue full — dropped", YELLOW)

    log("VISION", "Stage exited.", DIM)


# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 3 — LLM  (qwen2.5:3b via /api/generate — correct for text models)
# ═══════════════════════════════════════════════════════════════════════════════
def _llm_respond(description):
    system = (
        "You are a helpful assistant watching a webcam. "
        "Given a one-sentence description of what the camera sees, "
        "respond with 1-2 short natural sentences — an observation or comment."
    )
    body = json.dumps({
        "model":  LLM_MODEL,
        "system": system,
        "prompt": description,
        "stream": False,
    }).encode()

    req = urllib.request.Request(
        f"{OLLAMA_URL}/api/generate",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        parsed = json.loads(resp.read())

    return parsed.get("response", "").strip()


def stage_llm(stop_event):
    log("LLM", f"model: {LLM_MODEL}  endpoint: /api/generate", MAGENTA)

    while True:
        try:
            payload = q_llm.get(timeout=1.0)
        except queue.Empty:
            if stop_event.is_set() and not _vision_active.is_set() and q_vision.empty():
                break
            continue

        _llm_active.set()
        t0 = time.perf_counter()

        response = "[llm error]"
        try:
            response = _llm_respond(payload["description"])
        except Exception as e:
            log("LLM", f"Error: {e}", RED)

        llm_ms = (time.perf_counter() - t0) * 1000
        log("LLM", f"{response[:100]}  [{llm_ms:.0f} ms]", MAGENTA)

        payload["response"] = response
        payload["llm_ms"]   = llm_ms

        _llm_active.clear()

        try:
            q_tts.put_nowait(payload)
        except queue.Full:
            log("LLM", "Output queue full — dropped", YELLOW)

    log("LLM", "Stage exited.", DIM)


# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 4 — OUTPUT / TTS
# ═══════════════════════════════════════════════════════════════════════════════
def stage_tts(stop_event):
    engine = None
    if _TTS_AVAILABLE:
        try:
            engine = pyttsx3.init()
            engine.setProperty("rate", 165)
            log("TTS", "pyttsx3 ready", YELLOW)
        except Exception as e:
            log("TTS", f"pyttsx3 init failed ({e}) — text only", RED)

    while True:
        try:
            payload = q_tts.get(timeout=1.0)
        except queue.Empty:
            if (stop_event.is_set()
                    and not _vision_active.is_set()
                    and not _llm_active.is_set()
                    and q_vision.empty()
                    and q_llm.empty()):
                break
            continue

        t0       = time.perf_counter()
        response = payload.get("response", "")

        if engine:
            try:
                engine.say(response)
                engine.runAndWait()
            except Exception as e:
                log("TTS", f"Speak error: {e}", RED)

        tts_ms    = (time.perf_counter() - t0) * 1000
        cap_ms    = payload.get("capture_ms", 0)
        vision_ms = payload.get("vision_ms",  0)
        llm_ms    = payload.get("llm_ms",     0)
        total_ms  = cap_ms + vision_ms + llm_ms + tts_ms

        t_cap  = payload.get("t_capture")
        e2e_ms = (time.perf_counter() - t_cap) * 1000 if t_cap else total_ms

        entry = {k: round(v, 1) for k, v in {
            "capture": cap_ms, "vision": vision_ms, "llm": llm_ms,
            "tts": tts_ms, "total": total_ms, "e2e": e2e_ms,
        }.items()}
        with latency_lock:
            latency_log.append(entry)

        sep = "─" * 66
        print(f"\n{BOLD}{sep}{RESET}")
        print(f"{BOLD}  RESPONSE:{RESET} {response}")
        print(f"{sep}")
        print(f"  Latency breakdown:")
        print(f"    Capture  : {cap_ms:>9.1f} ms")
        print(f"    Vision   : {vision_ms:>9.1f} ms  ← moondream /api/chat")
        print(f"    LLM      : {llm_ms:>9.1f} ms  ← {LLM_MODEL}")
        print(f"    TTS      : {tts_ms:>9.1f} ms")
        print(f"    {'─'*30}")
        print(f"    Pipeline : {total_ms:>9.1f} ms")
        print(f"    Wall E2E : {e2e_ms:>9.1f} ms")
        print(f"{sep}\n")

    log("TTS", "Stage exited.", DIM)


# ═══════════════════════════════════════════════════════════════════════════════
# FINAL REPORT
# ═══════════════════════════════════════════════════════════════════════════════
def print_final_report():
    with latency_lock:
        runs = list(latency_log)
    if not runs:
        print(f"\n{YELLOW}No completed pipeline runs to report.{RESET}")
        return

    def avg(k): return sum(r[k] for r in runs) / len(runs)
    def mx(k):  return max(r[k] for r in runs)

    print(f"\n{'═'*66}")
    print(f"{BOLD}  SILENTASSISTANT — SESSION LATENCY REPORT{RESET}")
    print(f"{'═'*66}")
    print(f"  Completed runs : {len(runs)}")
    print(f"  {'Stage':<22}  {'Avg':>10}   {'Max':>10}")
    print(f"  {'─'*40}")
    for k, label in [
        ("capture", "Capture (cv2)"),
        ("vision",  "Vision (moondream)"),
        ("llm",     f"LLM ({LLM_MODEL})"),
        ("tts",     "TTS"),
        ("total",   "Pipeline total"),
        ("e2e",     "Wall E2E"),
    ]:
        print(f"  {label:<22}  {avg(k):>8.1f} ms   {mx(k):>8.1f} ms")
    print(f"{'═'*66}\n")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════
def main():
    print(f"\n{BOLD}{'═'*66}{RESET}")
    print(f"{BOLD}  SILENTASSISTANT  —  BUILDCORED ORCAS Day 29  (v3){RESET}")
    print(f"{'═'*66}")
    print(f"  Vision : {VISION_MODEL} via /api/chat")
    print(f"  LLM    : {LLM_MODEL} via /api/generate")
    print(f"  TTS    : {'pyttsx3' if _TTS_AVAILABLE else 'disabled'}")
    print(f"  Capture: every {CAPTURE_INTERVAL}s    Queue: {QUEUE_MAXSIZE}")
    print(f"{'─'*66}")
    print(f"  ollama serve must be running")
    print(f"  ollama pull moondream  &&  ollama pull {LLM_MODEL}")
    print(f"{'═'*66}\n")

    stop_event = threading.Event()

    threads = [
        threading.Thread(target=stage_capture, args=(stop_event,),
                         name="Capture", daemon=True),
        threading.Thread(target=stage_vision,  args=(stop_event,),
                         name="Vision",  daemon=False),
        threading.Thread(target=stage_llm,     args=(stop_event,),
                         name="LLM",     daemon=False),
        threading.Thread(target=stage_tts,     args=(stop_event,),
                         name="TTS",     daemon=False),
    ]

    for t in threads:
        t.start()

    try:
        while not stop_event.is_set():
            time.sleep(0.5)
    except KeyboardInterrupt:
        log("MAIN", "Ctrl-C — draining pipeline…", YELLOW)
        stop_event.set()

    for t in threads:
        if not t.daemon:
            t.join(timeout=180.0)
            if t.is_alive():
                log("MAIN", f"Thread {t.name} timed out.", YELLOW)

    print_final_report()
    log("MAIN", "Done.", DIM)


if __name__ == "__main__":
    main()
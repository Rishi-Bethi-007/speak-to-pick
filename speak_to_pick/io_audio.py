"""Speech in (Whisper) and speech out (text-to-speech).

Both are optional: if the libraries are missing, the system falls back to
text input and on-screen text, so it always runs.

    pip install faster-whisper sounddevice    # speech-to-text
    pip install pyttsx3                       # offline text-to-speech
"""

from __future__ import annotations

import math
import queue
import threading


BASE_VOCAB = ("pick the red square, white circle, black square, blue star, green star, white hexagon, "
              "black triangle, red hexagon, cube, ball, left, right, middle, front, back, "
              "next to, between, number one, number two, number three, yes, no")


def clean_transcript(text: str, max_words: int = 25) -> str:
    """Remove Whisper's repetition loops ('pink star, pink star, ...') and cap the length."""
    import re as _re

    words = text.split()
    for n in range(1, 5):  # collapse a phrase of n words repeated 3+ times in a row
        out, i = [], 0
        while i < len(words):
            chunk = words[i:i + n]
            j = i + n
            reps = 1
            while words[j:j + n] and [w.strip(",.") .lower() for w in words[j:j + n]] == [w.strip(",.").lower() for w in chunk]:
                reps += 1
                j += n
            if reps >= 3:
                out.extend(chunk)
                i = j
            else:
                out.append(words[i])
                i += 1
        words = out
    text = " ".join(words[:max_words])
    return _re.sub(r"[,\s]+$", "", text)


def speech_prompt(scene=None) -> str:
    """Words Whisper should expect: the parts on the table plus the command words.

    This is Whisper's 'initial prompt'. It biases recognition towards our
    vocabulary, so 'white circle' is no longer heard as 'wide circle'.
    """
    if scene is not None and getattr(scene, "objects", None):
        parts = ", ".join(sorted({f"{o.colour} {o.shape}" for o in scene.objects}))
        return f"Pick the {parts}. Left, right, middle, front, back, next to, number one, number two, yes, no."
    return BASE_VOCAB + "."


class SpeechInput:  # pragma: no cover - needs a microphone
    """Press to talk; recording stops by itself when you stop speaking.

    - waits up to `wait_s` for speech to start, records up to `max_s`
    - stops after `silence_s` of quiet once speech has started
    - the last recording is saved to logs/last_recording.wav, so you can listen
      to what the microphone actually picked up
    """

    def __init__(self, model_size: str = "small.en", language: str = "en", sample_rate: int = 16000,
                 device: str = "cpu", input_device=None, max_s: float = 8.0, wait_s: float = 5.0,
                 silence_s: float = 0.9, save_wav: str | None = "logs/last_recording.wav"):
        from faster_whisper import WhisperModel
        import sounddevice as sd

        self.sd = sd
        self.model = WhisperModel(model_size, device=device, compute_type="int8")
        self.language = language
        self.sr = sample_rate
        self.input_device = input_device
        self.max_s, self.wait_s, self.silence_s = max_s, wait_s, silence_s
        self.save_wav = save_wav
        dev = sd.query_devices(input_device, "input")
        print(f"[speech] microphone: {dev['name']}")

    def _record(self):
        import numpy as np

        block = int(0.1 * self.sr)  # 100 ms chunks
        chunks, started, quiet, floor = [], False, 0.0, None
        t = 0.0
        with self.sd.InputStream(samplerate=self.sr, channels=1, dtype="float32", blocksize=block,
                                 device=self.input_device) as stream:
            while t < self.max_s:
                data, _ = stream.read(block)
                x = data[:, 0].copy()
                chunks.append(x)
                t += 0.1
                rms = float(np.sqrt(np.mean(x * x)) + 1e-9)
                if floor is None:
                    floor = rms
                if not started:
                    floor = 0.9 * floor + 0.1 * rms if len(chunks) < 4 else floor
                    if rms > max(3.0 * floor, 0.008):
                        started = True
                    elif t > self.wait_s:
                        break
                else:
                    quiet = quiet + 0.1 if rms < max(2.0 * floor, 0.006) else 0.0
                    if quiet >= self.silence_s:
                        break
        audio = np.concatenate(chunks) if chunks else np.zeros(1, "float32")
        return audio, started

    def listen(self, prompt: str | None = None) -> tuple[str, float]:
        """Returns (text, confidence 0..1)."""
        import numpy as np

        print("[speech] listening ... (speak now, it stops when you stop)")
        audio, started = self._record()
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        if self.save_wav:
            self._save(audio)
        if not started:
            print(f"[speech] no speech heard (peak level {peak:.3f}). "
                  "Check the microphone with: python -m speak_to_pick mics")
            return "", 0.0
        if peak < 0.05:
            print(f"[speech] the microphone is very quiet (peak {peak:.3f}); raise its input volume in Windows")
        print(f"[speech] transcribing {len(audio) / self.sr:.1f} s ...")
        segments, _info = self.model.transcribe(
            audio, language=self.language, beam_size=5, vad_filter=False,
            initial_prompt=prompt or speech_prompt(), condition_on_previous_text=False,
            temperature=(0.0, 0.2, 0.4), compression_ratio_threshold=2.0)  # retry if it starts looping
        segments = list(segments)
        text = clean_transcript(" ".join(s.text.strip() for s in segments).strip())
        if not segments:
            return "", 0.0
        conf = math.exp(sum(s.avg_logprob for s in segments) / len(segments))
        return text, round(conf, 3)

    def _save(self, audio):
        import os
        import wave

        import numpy as np

        os.makedirs(os.path.dirname(self.save_wav) or ".", exist_ok=True)
        pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")
        with wave.open(self.save_wav, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(self.sr)
            w.writeframes(pcm.tobytes())


def list_microphones() -> list[int]:  # pragma: no cover - needs audio devices
    import sounddevice as sd

    default_in = sd.default.device[0]
    ids = []
    print("Microphones:")
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0 and sd.query_hostapis(d["hostapi"])["name"] in ("MME", "Windows WASAPI", "Core Audio", "ALSA"):
            ids.append(i)
            mark = "   <- current default" if i == default_in else ""
            print(f"  {i:3d}  {d['name']}  [{sd.query_hostapis(d['hostapi'])['name']}]{mark}")
    return ids


def level_test(device, seconds: float = 3.0, sr: int = 16000) -> float:  # pragma: no cover
    """Record a few seconds and show a live level bar; returns the peak (0..1)."""
    import numpy as np
    import sounddevice as sd

    print(f"Say something for {seconds:.0f} seconds ...")
    peak = 0.0
    with sd.InputStream(samplerate=sr, channels=1, dtype="float32", blocksize=int(sr * 0.1), device=device) as st:
        for _ in range(int(seconds / 0.1)):
            x, _ = st.read(int(sr * 0.1))
            lvl = float(np.max(np.abs(x)))
            peak = max(peak, lvl)
            bar = "#" * int(min(1.0, lvl * 3) * 40)
            print(f"\r  level |{bar:<40}| {lvl:.2f}", end="", flush=True)
    print()
    if peak < 0.05:
        print("  Very quiet. Raise the input volume (Windows Settings > System > Sound > Input) or try another mic.")
    elif peak < 0.15:
        print("  A bit quiet but usable. Speak a little closer or raise the input volume.")
    else:
        print("  Good level.")
    return peak


def choose_microphone(config_path: str = "config.yaml") -> None:  # pragma: no cover - interactive
    ids = list_microphones()
    while True:
        raw = input("\nNumber to test (Enter = stop): ").strip()
        if not raw:
            return
        try:
            dev = int(raw)
            assert dev in ids
        except (ValueError, AssertionError):
            print("  Pick a number from the list.")
            continue
        try:
            level_test(dev)
        except Exception as e:
            print(f"  Could not record from {dev}: {e}")
            continue
        if input("Use this microphone? (y/n) ").strip().lower().startswith("y"):
            _save_input_device(config_path, dev)
            print(f"Saved: speech.input_device = {dev} in {config_path}")
            return


def _save_input_device(path: str, dev: int) -> None:
    import re as _re

    with open(path, encoding="utf-8") as f:
        text = f.read()
    new, n = _re.subn(r"(?m)^(\s*input_device:)[^\n#]*", lambda m: f"{m.group(1)} {dev}       ", text, count=1)
    if n == 0:
        new = _re.sub(r"(?m)^speech:\s*$", f"speech:\n  input_device: {dev}", text, count=1)
    with open(path, "w", encoding="utf-8") as f:
        f.write(new)


SPEECH_ERROR = ""  # why speech could not start, shown once in the app


def make_speech_input(cfg: dict):
    global SPEECH_ERROR
    if not cfg.get("enabled", False):
        SPEECH_ERROR = "speech.enabled is false in config.yaml"
        return None
    try:
        model = cfg.get("model", "small.en")
        print(f"[speech] loading Whisper '{model}' (downloads on first use) ...")
        sp = SpeechInput(model, cfg.get("language", "en"), device=cfg.get("device", "cpu"),
                         input_device=cfg.get("input_device"), max_s=float(cfg.get("max_seconds", 8)),
                         silence_s=float(cfg.get("silence_seconds", 0.9)),
                         save_wav="logs/last_recording.wav" if cfg.get("save_last_recording", True) else None)
        print("[speech] ready: click the window and press SPACE to talk")
        return sp
    except ImportError as e:
        SPEECH_ERROR = f"{e}. Install with: pip install faster-whisper sounddevice"
    except Exception as e:  # microphone or model problem
        SPEECH_ERROR = f"{type(e).__name__}: {e}"
        if cfg.get("input_device") is not None:
            SPEECH_ERROR += (f" (input_device: {cfg.get('input_device')} may be wrong - "
                             "run: python -m speak_to_pick mics, or leave input_device empty)")
    print(f"[speech] NOT STARTED: {SPEECH_ERROR}")
    return None


class Speaker:
    """Text-to-speech on a worker thread, so speaking never blocks the camera view."""

    def __init__(self, engine: str = "pyttsx3", rate: int = 175):
        self.q: queue.Queue = queue.Queue()
        self.engine_name = engine
        self.rate = rate
        self.ok = engine != "none"
        if self.ok:
            threading.Thread(target=self._run, daemon=True).start()

    def _run(self):  # pragma: no cover - audio
        try:
            try:  # Windows: text-to-speech on a background thread needs COM set up
                import pythoncom

                pythoncom.CoInitialize()
            except ImportError:
                pass
            import pyttsx3

            eng = pyttsx3.init()
            eng.setProperty("rate", self.rate)
        except Exception as e:
            print(f"[tts] disabled: {e}. Install with: pip install pyttsx3")
            self.ok = False
            return
        while True:
            text = self.q.get()
            if text is None:
                break
            eng.say(text)
            eng.runAndWait()

    def say(self, text: str) -> None:
        if self.ok and text:
            self.q.put(text)

    def close(self) -> None:
        if self.ok:
            self.q.put(None)

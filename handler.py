import base64
import tempfile
from pathlib import Path

import runpod
from faster_whisper import WhisperModel

model = WhisperModel("large-v3-turbo", device="cuda", compute_type="float16")


def handler(job):
    inp = job["input"]
    audio_b64 = inp.get("audio_b64")
    if not audio_b64:
        return {"error": "audio_b64 required"}

    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
        f.write(base64.b64decode(audio_b64))
        tmp_path = f.name

    try:
        segments_iter, info = model.transcribe(
            tmp_path,
            vad_filter=True,
            beam_size=1,
        )
        segments, texts = [], []
        for s in segments_iter:
            text = s.text.strip()
            if text:
                segments.append({"start": round(s.start, 2), "end": round(s.end, 2), "text": text})
                texts.append(text)
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    return {
        "full_text": " ".join(texts),
        "segments": segments,
        "language": info.language or "hi",
    }


runpod.serverless.start({"handler": handler})

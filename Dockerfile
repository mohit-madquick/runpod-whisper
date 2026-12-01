FROM runpod/pytorch:2.2.0-py3.11-cuda12.1.1-devel-ubuntu22.04

RUN pip install --no-cache-dir faster-whisper runpod

# Pre-download model at build time so cold starts are fast
RUN python -c "from faster_whisper import WhisperModel; WhisperModel('large-v3-turbo', device='cpu', compute_type='int8')"

COPY handler.py .

CMD ["python", "-u", "handler.py"]

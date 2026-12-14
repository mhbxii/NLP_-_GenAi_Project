#!/usr/bin/env python3
"""Demo micro: Enter -> speak -> Enter -> Tunisian transcript + English translation."""
import os, select, signal, subprocess, sys, tempfile
from pathlib import Path
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np, soundfile as sf, torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

ROOT = Path(__file__).resolve().parent.parent
MAX_SEC, BEAMS = 30, 5

def load(path):
    proc = WhisperProcessor.from_pretrained(path)
    model = WhisperForConditionalGeneration.from_pretrained(path, dtype=torch.float32)
    return proc, model.to("cuda").eval()

def record(wav):
    input("\nEnter to start recording...")
    p = subprocess.Popen(["pw-record", "--rate", "16000", "--channels", "1", wav])
    print("Recording... press Enter to stop (max 30 s)")
    if select.select([sys.stdin], [], [], MAX_SEC)[0]:
        sys.stdin.readline()
    p.send_signal(signal.SIGINT)  # lets pw-record finalize the WAV
    p.wait()

def run(proc, model, audio, task):
    x = proc.feature_extractor(audio, sampling_rate=16000,
                               return_tensors="pt").input_features.to("cuda")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        out = model.generate(input_features=x, language="ar", task=task,
                             num_beams=BEAMS, max_new_tokens=200, use_cache=True)
    if hasattr(out, "sequences"):
        out = out.sequences
    return proc.tokenizer.batch_decode(out, skip_special_tokens=True)[0].strip()

def main():
    print("Loading models...")
    asr = load(ROOT / "models/asr_small/best")
    st = load(ROOT / "models/st_small/best")
    wav = os.path.join(tempfile.gettempdir(), "demo_mic.wav")
    try:
        while True:
            record(wav)
            audio, sr = sf.read(wav, dtype="float32")
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            audio = audio[: MAX_SEC * 16000]
            if len(audio) < 8000 or np.sqrt(np.mean(audio**2)) < 0.003:
                print("Too short or silent, skipped (Whisper hallucinates on silence).")
                continue
            print("TN :", run(*asr, audio, "transcribe"))
            print("EN :", run(*st, audio, "translate"))
    except KeyboardInterrupt:
        print("\nBye.")

if __name__ == "__main__":
    main()
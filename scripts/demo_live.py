#!/usr/bin/env python3
"""Near-real-time mic demo: live Tunisian transcript + English translation."""
import os, shutil, subprocess, threading, time
from pathlib import Path
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np, torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from transformers.utils import logging as hf_logging
hf_logging.set_verbosity_error()

ROOT = Path(__file__).resolve().parent.parent
SR, STEP, PAUSE, MAX_SEG, BEAMS = 16000, 1.5, 0.8, 25, 1
# STEP: seconds between updates | PAUSE: silence that ends a segment

def load(path):
    proc = WhisperProcessor.from_pretrained(path)
    m = WhisperForConditionalGeneration.from_pretrained(path, dtype=torch.float32)
    return proc, m.to("cuda").eval()

def run(proc, model, audio, task):
    x = proc.feature_extractor(audio, sampling_rate=SR,
                               return_tensors="pt").input_features.to("cuda")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        out = model.generate(input_features=x, language="ar", task=task,
                             num_beams=BEAMS, max_new_tokens=200, use_cache=True)
    if hasattr(out, "sequences"):
        out = out.sequences
    return proc.tokenizer.batch_decode(out, skip_special_tokens=True)[0].strip()

DRAWN = False
def show(tn, en, final):
    global DRAWN
    c = shutil.get_terminal_size().columns - 6
    if DRAWN:
        print("\033[2F\033[J", end="")  # erase previous 2 lines
    print("TN :", tn[-c:])
    print("EN :", en[-c:], flush=True)
    DRAWN = not final
    if final:
        print()

def main():
    print("Loading models...")
    asr, st = load(ROOT / "models/asr_small/best"), load(ROOT / "models/st_small/best")
    z = np.zeros(SR, np.float32)  # warm-up (first CUDA call is slow)
    run(*asr, z, "transcribe"); run(*st, z, "translate")

    p = subprocess.Popen(["parecord", "--raw", "--format=s16le", f"--rate={SR}",
                          "--channels=1"], stdout=subprocess.PIPE)
    buf, lock = [], threading.Lock()
    def reader():
        while True:
            d = p.stdout.read(3200)  # 0.1 s
            if not d:
                break
            with lock:
                buf.append(np.frombuffer(d, np.int16).astype(np.float32) / 32768)
    threading.Thread(target=reader, daemon=True).start()

    print("Stay quiet 1 s (calibrating)...")
    time.sleep(1.2)
    with lock:
        amb = np.concatenate(buf) if buf else z
        buf.clear()
    thr = max(0.005, 2.5 * float(np.sqrt(np.mean(amb ** 2))))
    print(f"Silence threshold = {thr:.4f}. Speak! (Ctrl+C to quit)\n")

    seg, spoken, sil, last = np.zeros(0, np.float32), False, 0.0, time.time()
    try:
        while True:
            time.sleep(0.1)
            with lock:
                new = list(buf); buf.clear()
            if not new:
                continue
            new = np.concatenate(new)
            n = len(new) // 1600
            if n:
                rms = np.sqrt((new[:n * 1600].reshape(n, 1600) ** 2).mean(1))
                for v in rms:
                    if v < thr:
                        sil += 0.1
                    else:
                        sil, spoken = 0.0, True
            seg = np.concatenate([seg, new])
            if not spoken:
                seg = seg[-SR // 2:]  # keep 0.5 s of lead-in only
                continue
            done = sil >= PAUSE or len(seg) >= MAX_SEG * SR
            if done or time.time() - last >= STEP:
                if len(seg) > SR // 2:
                    tn, en = run(*asr, seg, "transcribe"), run(*st, seg, "translate")
                    if tn or en:
                        show(tn, en, done)
                last = time.time()
                if done:
                    seg, spoken, sil = np.zeros(0, np.float32), False, 0.0
    except KeyboardInterrupt:
        print("\nBye.")
    finally:
        p.terminate()

if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""Évalue un modèle Whisper (zero-shot ou fine-tuné) sur dev/test.

Exemples (depuis la racine du projet) :
    python scripts/eval_whisper.py --task asr --limit 40 --splits dev     # test rapide
    python scripts/eval_whisper.py --task asr                             # baseline zero-shot
    python scripts/eval_whisper.py --task asr --model models/asr_small/best --tag asr_finetuned --beams 5
Sorties : results/<tag>.json (scores) et results/<tag>_<split>.csv (prédictions).
"""
import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from common import ROOT, SpeechDataset, TASKS, collate, generate_batch, load_manifest, score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["asr", "st"], required=True)
    ap.add_argument("--model", default="openai/whisper-small")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--splits", nargs="+", default=["dev", "test"])
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--beams", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    tag = a.tag or f"{a.task}_{Path(a.model).name}"
    res_dir = ROOT / "results"
    res_dir.mkdir(exist_ok=True)

    proc = WhisperProcessor.from_pretrained(a.model)
    model = WhisperForConditionalGeneration.from_pretrained(a.model, dtype=torch.float32)
    model.to("cuda").eval()

    summary = {"model": a.model, "task": a.task, "beams": a.beams}
    for split in a.splits:
        df = load_manifest(split, a.task, a.limit)
        dl = DataLoader(SpeechDataset(df, proc.feature_extractor), batch_size=a.bs,
                        num_workers=a.workers, collate_fn=collate)
        hyps, t0 = [], time.time()
        for b in tqdm(dl, desc=f"{tag}/{split}"):
            hyps += generate_batch(model, proc.tokenizer, b["input_features"].to("cuda"),
                                   a.task, a.beams)
        refs = df[TASKS[a.task]["text_col"]].tolist()
        sc = score(a.task, refs, hyps)
        sc["seconds"] = round(time.time() - t0, 1)
        summary[split] = sc
        print(f"\n[{split}] " + json.dumps({k: round(v, 2) for k, v in sc.items()}))
        pd.DataFrame({"id": df.id, "talk": df.talk, "ref": refs, "hyp": hyps}).to_csv(
            res_dir / f"{tag}_{split}.csv", index=False)
    (res_dir / f"{tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nRésultats -> results/{tag}.json")


if __name__ == "__main__":
    main()
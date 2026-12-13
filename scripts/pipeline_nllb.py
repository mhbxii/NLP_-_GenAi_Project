#!/usr/bin/env python3
"""Pipeline en deux étapes : transcription tunisienne (ASR) -> NLLB -> anglais.

Prend les prédictions ASR déjà calculées (results/<asr_tag>_<split>.csv, produites par
eval_whisper.py) et les traduit avec NLLB-200 (zero-shot, tunisien = aeb_Arab).
Calcule aussi une borne haute : NLLB appliqué à la transcription de référence (sans erreur ASR).

    python scripts/pipeline_nllb.py --asr_tag asr_finetuned
Sorties : results/pipeline_<asr_tag>.json et results/pipeline_<asr_tag>_<split>.csv
"""
import argparse
import json
import os
import time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from common import ROOT, load_manifest, st_scores


def translate(texts, tok, model, bs, beams):
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # batchs de longueurs proches
    out = [None] * len(texts)
    eng = tok.convert_tokens_to_ids("eng_Latn")
    for k in tqdm(range(0, len(order), bs)):
        idx = order[k:k + bs]
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True,
                  truncation=True, max_length=256).to("cuda")
        with torch.no_grad():
            gen = model.generate(**enc, forced_bos_token_id=eng, num_beams=beams, max_new_tokens=256)
        for i, t in zip(idx, tok.batch_decode(gen, skip_special_tokens=True)):
            out[i] = t.strip()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asr_tag", required=True, help="tag des prédictions ASR dans results/")
    ap.add_argument("--nllb", default="facebook/nllb-200-distilled-600M")
    ap.add_argument("--splits", nargs="+", default=["dev", "test"])
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--beams", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.nllb, src_lang="aeb_Arab")
    model = AutoModelForSeq2SeqLM.from_pretrained(a.nllb, dtype=torch.bfloat16).to("cuda").eval()

    summary = {"asr_tag": a.asr_tag, "nllb": a.nllb, "beams": a.beams}
    for split in a.splits:
        preds = pd.read_csv(ROOT / f"results/{a.asr_tag}_{split}.csv", keep_default_na=False)
        en = load_manifest(split, "st")[["id", "translation"]]
        df = preds.merge(en, on="id")            # garde les segments ayant une référence anglaise
        if a.limit:
            df = df.head(a.limit)
        t0 = time.time()
        df["en_pipeline"] = translate(df.hyp.tolist(), tok, model, a.bs, a.beams)   # ASR -> EN
        df["en_gold_src"] = translate(df.ref.tolist(), tok, model, a.bs, a.beams)   # transcription réf. -> EN
        refs = df.translation.tolist()
        summary[split] = {
            "pipeline": st_scores(refs, df.en_pipeline.tolist()),
            "nllb_on_gold_transcription": st_scores(refs, df.en_gold_src.tolist()),
            "seconds": round(time.time() - t0, 1),
        }
        print(f"[{split}] pipeline:", {k: round(v, 2) for k, v in summary[split]["pipeline"].items()})
        print(f"[{split}] borne haute (réf. tunisienne):",
              {k: round(v, 2) for k, v in summary[split]["nllb_on_gold_transcription"].items()})
        df.rename(columns={"ref": "src_ref", "hyp": "asr_hyp", "translation": "en_ref"}).to_csv(
            ROOT / f"results/pipeline_{a.asr_tag}_{split}.csv", index=False)
    (ROOT / f"results/pipeline_{a.asr_tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
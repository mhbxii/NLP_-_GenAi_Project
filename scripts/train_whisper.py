#!/usr/bin/env python3
"""Fine-tuning complet de Whisper-small (ASR ou traduction de la parole), reprenable.

Test rapide :
    python scripts/train_whisper.py --task asr --limit 64 --limit_dev 32 --epochs 1 --out models/smoke --fresh
Run complet (en arrière-plan) :
    mkdir -p logs && nohup python scripts/train_whisper.py --task asr > logs/train_asr.log 2>&1 &
    tail -f logs/train_asr.log
Si le run s'arrête : relancer la même commande, il reprend au dernier epoch terminé.
Mémoire GPU insuffisante : --bs 4 --accum 4.
"""
import argparse
import json
import os
import random
import time
from functools import partial
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from common import (PRIMARY, ROOT, TASKS, SpeechDataset, collate, generate_batch,
                    load_manifest, score)

DEV = "cuda"


def evaluate(model, loader, tok, task):
    """Perte + métriques sur dev (décodage glouton)."""
    model.eval()
    loss_sum, n_tok, hyps, refs = 0.0, 0, [], []
    for b in loader:
        x = b["input_features"].to(DEV)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_features=x, decoder_input_ids=b["decoder_input_ids"].to(DEV)).logits
        y = b["labels"].to(DEV)
        loss_sum += F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1),
                                    ignore_index=-100, reduction="sum").item()
        n_tok += (y != -100).sum().item()
        hyps += generate_batch(model, tok, x, task)
        refs += b["texts"]
    model.train()
    torch.cuda.empty_cache()
    return loss_sum / max(n_tok, 1), score(task, refs, hyps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["asr", "st"], required=True)
    ap.add_argument("--base", default="openai/whisper-small")
    ap.add_argument("--out", default=None)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--eval_bs", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--limit_dev", type=int, default=None)
    ap.add_argument("--no_gc", action="store_true", help="désactive le gradient checkpointing")
    ap.add_argument("--fresh", action="store_true", help="ignore un checkpoint existant")
    a = ap.parse_args()

    cfg = TASKS[a.task]
    out = Path(a.out) if a.out else ROOT / f"models/{a.task}_small"
    out.mkdir(parents=True, exist_ok=True)
    random.seed(a.seed)
    torch.manual_seed(a.seed)

    proc = WhisperProcessor.from_pretrained(a.base)
    tok = proc.tokenizer
    tok.set_prefix_tokens(language="arabic", task=cfg["whisper_task"], predict_timestamps=False)
    prefix = tok.convert_ids_to_tokens(tok("test").input_ids[:4])
    print("Préfixe des cibles :", prefix, flush=True)
    assert prefix[1:3] == ["<|ar|>", f"<|{cfg['whisper_task']}|>"], "préfixe tokenizer inattendu"

    tr = load_manifest("train", a.task, a.limit)
    dv = load_manifest("dev", a.task, a.limit_dev)
    print(f"train={len(tr)} segments ({tr.duration.sum() / 3600:.1f} h)  "
          f"dev={len(dv)} segments ({dv.duration.sum() / 3600:.1f} h)", flush=True)
    coll = partial(collate, pad_id=tok.eos_token_id)
    g = torch.Generator()
    tl = DataLoader(SpeechDataset(tr, proc.feature_extractor, tok, cfg["text_col"]),
                    batch_size=a.bs, shuffle=True, drop_last=True, generator=g,
                    num_workers=a.workers, collate_fn=coll, pin_memory=True,
                    persistent_workers=a.workers > 0)
    dl = DataLoader(SpeechDataset(dv, proc.feature_extractor, tok, cfg["text_col"]),
                    batch_size=a.eval_bs, num_workers=a.workers, collate_fn=coll)

    model = WhisperForConditionalGeneration.from_pretrained(a.base, dtype=torch.float32).to(DEV)
    model.config.use_cache = False
    if not a.no_gc:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    spe = len(tl) // a.accum          # pas d'optimisation par epoch
    total, warm = spe * a.epochs, max(1, int(0.05 * spe * a.epochs))
    sched = LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / max(1, total - warm)))

    start, history, best = 0, [], None
    last = out / "last.pt"
    if last.exists() and not a.fresh:
        ck = torch.load(last, map_location="cpu")
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start, history, best = ck["epoch"], ck["history"], ck["best"]
        print(f"Reprise après l'epoch {start}", flush=True)

    key, higher = PRIMARY[a.task]
    for ep in range(start, a.epochs):
        g.manual_seed(a.seed + ep)
        t0, run, n = time.time(), 0.0, 0
        opt.zero_grad(set_to_none=True)
        for i, b in enumerate(tl):
            x = b["input_features"].to(DEV, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_features=x, decoder_input_ids=b["decoder_input_ids"].to(DEV)).logits
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)),
                                   b["labels"].to(DEV).view(-1), ignore_index=-100)
            (loss / a.accum).backward()
            run, n = run + loss.item(), n + 1
            if (i + 1) % a.accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            if (i + 1) % 50 == 0:
                el = time.time() - t0
                print(f"ep {ep + 1}/{a.epochs} batch {i + 1}/{len(tl)} loss {run / n:.4f} "
                      f"lr {sched.get_last_lr()[0]:.2e} | {el / 60:.1f} min, "
                      f"reste ~{el / (i + 1) * (len(tl) - i - 1) / 60:.0f} min", flush=True)

        dev_loss, sc = evaluate(model, dl, tok, a.task)
        row = {"epoch": ep + 1, "train_loss": run / max(n, 1), "dev_loss": dev_loss,
               "minutes": round((time.time() - t0) / 60, 1), **sc}
        history.append(row)
        print("== EPOCH", json.dumps({k: round(v, 4) for k, v in row.items()}), flush=True)
        if best is None or (sc[key] > best if higher else sc[key] < best):
            best = sc[key]
            model.save_pretrained(out / "best"); proc.save_pretrained(out / "best")
            (out / "best_info.json").write_text(json.dumps({"epoch": ep + 1, key: best}))
            print(f"   nouveau meilleur ({key}={best:.2f}) sauvegardé", flush=True)
        (out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": ep + 1, "history": history, "best": best}, str(last) + ".tmp")
        os.replace(str(last) + ".tmp", last)

    print(f"Terminé. Meilleur {key} = {best}. Modèle : {out / 'best'}", flush=True)


if __name__ == "__main__":
    main()
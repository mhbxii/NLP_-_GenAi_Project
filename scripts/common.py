"""Fonctions communes (scripts + notebooks) : données, normalisation, métriques, génération.

Dans un notebook :
    import sys; sys.path.insert(0, "../scripts")   # adapter au dossier du notebook
    from common import *
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
MANIFESTS = ROOT / "data/manifests"
SR = 16000
MAX_SEC = 30.0  # limite d'entrée de Whisper

# asr : audio -> tunisien ; st : audio -> anglais (speech translation)
TASKS = {
    "asr": dict(text_col="transcription", whisper_task="transcribe"),
    "st": dict(text_col="translation", whisper_task="translate"),
}
# métrique de sélection du meilleur checkpoint : (clé, "plus grand = mieux")
PRIMARY = {"asr": ("wer_norm", False), "st": ("chrf", True)}


# ----------------------------------------------------------------- données
def load_manifest(split, task="asr", limit=None):
    """Manifeste d'un split. Retire les segments > 30 s et ceux sans texte cible."""
    df = pd.read_csv(MANIFESTS / f"{split}.csv", keep_default_na=False)
    col = TASKS[task]["text_col"]
    df = df[(df.duration <= MAX_SEC) & (df[col].astype(str).str.strip() != "")]
    df = df.reset_index(drop=True)
    if limit:  # échantillon aléatoire (tests rapides)
        df = df.sample(min(limit, len(df)), random_state=0).reset_index(drop=True)
    return df


class SpeechDataset:
    """Audio -> features log-mel Whisper (+ tokens cibles si tokenizer fourni)."""

    def __init__(self, df, feature_extractor, tokenizer=None, text_col="transcription"):
        self.df, self.fe, self.tok, self.col = df, feature_extractor, tokenizer, text_col

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        audio, _ = sf.read(ROOT / r["path"], dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        feats = self.fe(audio, sampling_rate=SR, return_tensors="np").input_features[0]
        item = {"feats": feats, "text": r[self.col]}
        if self.tok is not None:
            item["ids"] = self.tok(r[self.col], truncation=True, max_length=448).input_ids
        return item


def collate(batch, pad_id=0):
    """Batch : features, et si cibles : decoder_input_ids / labels décalés d'un cran."""
    import torch
    out = {
        "input_features": torch.from_numpy(np.stack([b["feats"] for b in batch])),
        "texts": [b["text"] for b in batch],
    }
    if "ids" in batch[0]:
        L = max(len(b["ids"]) for b in batch) - 1
        dec = torch.full((len(batch), L), pad_id, dtype=torch.long)
        lab = torch.full((len(batch), L), -100, dtype=torch.long)
        for i, b in enumerate(batch):
            ids = b["ids"]
            dec[i, : len(ids) - 1] = torch.tensor(ids[:-1])
            lab[i, : len(ids) - 1] = torch.tensor(ids[1:])
        lab[:, :3] = -100  # on ne calcule pas la perte sur <|ar|><|task|><|notimestamps|>
        out["decoder_input_ids"], out["labels"] = dec, lab
    return out


# ----------------------------------------------------------- normalisation
_DIAC = re.compile(r"[\u064B-\u0652\u0670\u0640]")  # voyelles brèves, shadda, tatwil
_PUNCT = re.compile(r"[^\w\s]|_")
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
_LETTERS = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه"})


def norm_raw(t):
    """Texte brut : seuls les espaces sont normalisés."""
    return " ".join(str(t).split())


def norm_light(t):
    """Normalisation légère : sans diacritiques/ponctuation, alef/ya/ta marbuta unifiés,
    chiffres arabes -> ASCII, minuscules (mots français/anglais du code-switching)."""
    t = str(t).translate(_DIGITS)
    t = _DIAC.sub("", t).translate(_LETTERS).lower()
    return " ".join(_PUNCT.sub(" ", t).split())


# ---------------------------------------------------------------- métriques
def asr_scores(refs, hyps):
    """WER/CER en % (brut et normalisé). Références vides ignorées."""
    import jiwer
    out = {"n": len(refs)}
    for name, f in (("raw", norm_raw), ("norm", norm_light)):
        pairs = [(f(r), f(h)) for r, h in zip(refs, hyps) if f(r)]
        R, H = [p[0] for p in pairs], [p[1] for p in pairs]
        out[f"wer_{name}"] = 100 * jiwer.wer(R, H)
        out[f"cer_{name}"] = 100 * jiwer.cer(R, H)
    return out


def st_scores(refs, hyps):
    import sacrebleu
    return {
        "n": len(refs),
        "bleu": sacrebleu.corpus_bleu(hyps, [refs]).score,
        "chrf": sacrebleu.corpus_chrf(hyps, [refs]).score,
    }


def score(task, refs, hyps):
    return asr_scores(refs, hyps) if task == "asr" else st_scores(refs, hyps)


# --------------------------------------------------------------- génération
def generate_batch(model, tokenizer, x, task, beams=1):
    """Décode un batch de features avec un modèle Whisper. Langue source : arabe."""
    import torch
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        out = model.generate(
            input_features=x, language="ar", task=TASKS[task]["whisper_task"],
            num_beams=beams, max_new_tokens=200, use_cache=True)
    if hasattr(out, "sequences"):
        out = out.sequences
    return [t.strip() for t in tokenizer.batch_decode(out, skip_special_tokens=True)]
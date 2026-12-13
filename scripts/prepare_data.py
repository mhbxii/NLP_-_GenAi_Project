#!/usr/bin/env python3
"""TEDxTN : télécharge l'audio des talks, puis le découpe en segments
alignés (transcription tunisienne + traduction anglaise).

Usage (depuis la racine du projet, venv activé) :
    python scripts/prepare_data.py download   # yt-dlp -> data/audio_full/*.wav (16 kHz mono)
    python scripts/prepare_data.py cut        # -> data/clips/<split>/*.wav + data/manifests/<split>.csv

Les deux étapes sont reprenables : relancer saute ce qui existe déjà.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd
import soundfile as sf

SR = 16000
SPLITS = ["train", "dev", "test"]


def read_urls(path):
    """Fichier 'URL<espace ou tab>nom'. Retourne [(url, nom)]."""
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        items.append((parts[0], parts[-1]))
    return items


def download(root):
    urls = read_urls(root / "DataSrc/Hugginface/TEDxTN_URLS.txt")
    out = root / "data/audio_full"
    out.mkdir(parents=True, exist_ok=True)
    failed = []
    for i, (url, name) in enumerate(urls, 1):
        wav = out / f"{name}.wav"
        if wav.exists():
            continue
        print(f"[{i}/{len(urls)}] {name}", flush=True)
        cmd = [
            sys.executable, "-m", "yt_dlp",
            "-f", "bestaudio/best", "-x", "--audio-format", "wav",
            "--postprocessor-args", f"ffmpeg:-ar {SR} -ac 1",
            "--no-playlist", "--no-progress",
            "-o", str(out / f"{name}.%(ext)s"), url,
        ]
        r = subprocess.run(cmd)
        if r.returncode != 0 or not wav.exists():
            failed.append((name, url))
    (root / "data/failed_downloads.txt").write_text(
        "\n".join(f"{n}\t{u}" for n, u in failed), encoding="utf-8")
    print(f"\nTéléchargés : {len(urls) - len(failed)}/{len(urls)}. "
          f"Échecs : {len(failed)} (voir data/failed_downloads.txt)")


def load_aligned(root, split):
    """Aligne transcription (.csv) et traduction (.en.csv) sur talk + start + end."""
    d = root / "DataSrc/Hugginface"
    a = pd.read_csv(d / f"{split}.csv")
    b = pd.read_csv(d / f"{split}.en.csv")
    keys = ["audio_filename", "s", "e"]
    for df in (a, b):
        df["s"] = df["start_time"].round(3)
        df["e"] = df["end_time"].round(3)
    print(f"[{split}] lignes ar={len(a)} en={len(b)}")
    for name, df in (("ar", a), ("en", b)):
        n = df.duplicated(keys).sum()
        if n:
            print(f"  {n} doublons (talk,start,end) dans {name} -> on garde le premier")
    a = a.drop_duplicates(keys)
    b = b.drop_duplicates(keys)
    m = a.merge(b[keys + ["translation"]], on=keys, how="outer", indicator=True)
    print(f"  alignés={int((m._merge == 'both').sum())} "
          f"seulement-ar={int((m._merge == 'left_only').sum())} "
          f"seulement-en={int((m._merge == 'right_only').sum())}")
    m = m[m._merge == "both"].drop(columns="_merge")
    m["transcription"] = m["transcription"].fillna("").astype(str).str.strip()
    m["translation"] = m["translation"].fillna("").astype(str).str.strip()
    return m.sort_values(["audio_filename", "s"]).reset_index(drop=True)


def cut(root):
    audio_dir = root / "data/audio_full"
    man_dir = root / "data/manifests"
    man_dir.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        df = load_aligned(root, split)
        clip_dir = root / "data/clips" / split
        clip_dir.mkdir(parents=True, exist_ok=True)
        rows, missing = [], []
        for talk, g in df.groupby("audio_filename", sort=False):
            wav = audio_dir / f"{talk}.wav"
            if not wav.exists():
                missing.append(talk)
                continue
            audio, sr = sf.read(wav, dtype="int16")
            if audio.ndim > 1:
                audio = audio[:, 0]
            assert sr == SR, f"{talk}: sample rate {sr} != {SR}"
            for k, r in enumerate(g.itertuples()):
                i0, i1 = int(r.s * sr), min(int(r.e * sr), len(audio))
                if i1 - i0 < 0.1 * sr:  # segment vide / hors audio
                    continue
                cid = f"{talk}__{k:04d}"
                path = clip_dir / f"{cid}.wav"
                if not path.exists():
                    sf.write(path, audio[i0:i1], sr, subtype="PCM_16")
                rows.append(dict(
                    id=cid, split=split, talk=talk, start=r.s, end=r.e,
                    duration=round((i1 - i0) / sr, 3),
                    path=str(path.relative_to(root)),
                    transcription=r.transcription, translation=r.translation))
        out = pd.DataFrame(rows)
        out.to_csv(man_dir / f"{split}.csv", index=False)
        if len(out):
            print(f"  -> {split}: {len(out)} segments, {out.duration.sum() / 3600:.2f} h, "
                  f"{(out.duration > 30).sum()} > 30 s, {len(missing)} talks sans audio\n")
        else:
            print(f"  -> {split}: AUCUN segment (audio manquant ?)\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["download", "cut"])
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    args = p.parse_args()
    download(args.root) if args.step == "download" else cut(args.root)

# Projet NLP & GenAI : traitement automatique de la parole tunisienne (TEDxTN)

Module NLP & GenAI, classe iGL5, Faculté des Sciences de Tunis (FST), année 2026 / 2027.
Enseignante : Asma Mekki. Auteurs : Moheb Ben Hamad, Amine Fezai, Mohamed Bechir Marweni.

## Contenu du projet

Deux tâches obligatoires sur le corpus TEDxTN :

1. **ASR** : reconnaissance automatique de la parole tunisienne (audio → texte tunisien).
2. **Speech-to-Text Translation** : traduction de la parole tunisienne vers l'**anglais**.

Les extensions optionnelles (normalisation du dialecte, identification des variantes) n'ont **pas** été réalisées.

## Résultats principaux (ensemble de test)

| Tâche | Système | Métriques |
|---|---|---|
| ASR | Whisper-small zero-shot | WER 114,3 / CER 85,2 |
| ASR | Whisper-small fine-tuné (4 époques, beam 5) | **WER 34,3 / CER 16,7** |
| Traduction | Whisper-small zero-shot | BLEU 4,76 / chrF 26,02 |
| Traduction | Pipeline ASR fine-tuné → NLLB-200-600M | BLEU 8,52 / chrF 34,60 |
| Traduction | NLLB sur transcription de référence (borne haute) | BLEU 12,04 / chrF 39,80 |
| Traduction | Whisper-small fine-tuné, approche directe | **BLEU 17,76 / chrF 45,13** |

L'analyse détaillée (erreurs, limites, comparaison) se trouve dans les notebooks.

## Organisation du dossier

```
PROJECT/
├── notebooks/
│   ├── 01_Tunisian_ASR.ipynb               # Partie A : ASR
│   └── 02_Speech_to_Text_Translation.ipynb # Partie B : traduction de la parole
├── scripts/                                 # code exécuté par les notebooks et en ligne de commande
│   ├── prepare_data.py                      # télécharge et découpe le corpus
│   ├── common.py                            # fonctions partagées (chargement, métriques, génération)
│   ├── train_whisper.py                     # fine-tuning Whisper (--task asr | st)
│   ├── eval_whisper.py                      # évaluation Whisper (--task asr | st)
│   └── pipeline_nllb.py                     # pipeline ASR → NLLB
├── DataSrc/Hugginface/                      # fichiers sources du corpus (HuggingFace)
├── data/manifests/                          # listes de segments train / dev / test (CSV)
├── results/                                 # métriques (JSON) et prédictions (CSV)
├── models/                                  # poids des modèles (non fournis, voir plus bas)
├── requirements.txt
└── README.md
```

`scripts/common.py` est partagé par les deux notebooks et tous les scripts : les notebooks l'importent en ajoutant `scripts/` au chemin Python.

## Installation

Testé sur Pop!_OS, Python 3.10, GPU RTX A2000 8 Go, 32 Go de RAM. Un GPU est nécessaire pour l'entraînement et l'évaluation (pas d'exécution sur CPU testée).

```bash
sudo apt install ffmpeg                       # requis pour le découpage audio
python3.10 -m venv .venv && source .venv/bin/activate
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130   # adapter à la version de CUDA
pip install -r requirements.txt
python -m ipykernel install --user --name tedxtn   # noyau Jupyter utilisé par les notebooks
```

## Ordre d'exécution

Toutes les commandes se lancent **depuis la racine du projet**.

### 0. Fichiers sources du corpus

Les scripts lisent les fichiers du corpus dans `DataSrc/Hugginface/` (`train.csv`, `dev.csv`, `test.csv`, `*.en.csv`, `TEDxTN_URLS.txt`). Ils sont inclus dans l'archive ZIP de rendu. Sinon, les télécharger depuis HuggingFace (commande `hf` de huggingface_hub) :

    hf download fbougares/TEDxTN --repo-type dataset --local-dir DataSrc/Hugginface

### 1. Données (une seule fois)

```bash
python scripts/prepare_data.py
```

Télécharge les 108 conférences du corpus TEDxTN (106 sur YouTube, 2 sur Facebook) et les découpe en segments ; crée `data/manifests/{train,dev,test}.csv`. Le découpage est fait par conférence : aucune conférence ne figure dans deux ensembles.
Les vidéos en ligne peuvent changer ou disparaître : le jeu exact dépend de leur disponibilité au moment du téléchargement.

### 2. ASR (notebook 01)

```bash
python scripts/eval_whisper.py --task asr --tag asr_whisper-small
python scripts/train_whisper.py --task asr --epochs 4            # ≈ 2,7 h
python scripts/eval_whisper.py --task asr --model models/asr_small/best --tag asr_finetuned --beams 5
```

Puis exécuter `notebooks/01_Tunisian_ASR.ipynb`.

### 3. Traduction de la parole (notebook 02)

```bash
python scripts/eval_whisper.py --task st --tag st_zeroshot
python scripts/train_whisper.py --task st --epochs 4             # ≈ 2,7 h
python scripts/eval_whisper.py --task st --model models/st_small/best --tag st_finetuned --beams 5
python scripts/pipeline_nllb.py --asr_tag asr_finetuned          # nécessite l'étape 2
```

Puis exécuter `notebooks/02_Speech_to_Text_Translation.ipynb`. Ce notebook charge les résultats déjà calculés (`results/`, `models/st_small/history.json`) : il ne relance aucun entraînement.

L'entraînement reprend automatiquement après une interruption si la même commande est relancée (point de reprise `models/<tâche>_small/last.pt`).

## Fichiers volumineux

Les fichiers suivants ne sont pas inclus dans le dossier de rendu :

- **Audio** (`data/`, hors manifests) : à régénérer avec `scripts/prepare_data.py`.
- **Poids des modèles** (`models/`) : à régénérer avec `scripts/train_whisper.py` (≈ 2,7 h par modèle sur RTX A2000).
- **Modèles préentraînés** : `openai/whisper-small` (≈ 1 Go) et `facebook/nllb-200-distilled-600M` (≈ 2,5 Go) sont téléchargés automatiquement depuis HuggingFace au premier lancement. Une connexion internet est donc requise une fois ; ensuite `export HF_HUB_OFFLINE=1` évite les tentatives de connexion.

Les résultats (`results/*.json`, `results/*.csv`) sont fournis : ils permettent de relire toutes les analyses sans recalcul.

## Choix techniques principaux

- Modèle : Whisper-small, fine-tuning complet en bf16, taux d'apprentissage 1e-5, lot 8 × 2 accumulations, *gradient checkpointing*, 4 époques.
- Deux modèles séparés (un pour l'ASR, un pour la traduction), tous deux sélectionnés sur l'ensemble de validation (WER pour l'ASR, chrF pour la traduction).
- Pipeline : NLLB-200-distilled-600M utilisé sans adaptation (`aeb_Arab` → `eng_Latn`).
- Métriques : WER et CER (jiwer) pour l'ASR ; BLEU et chrF (sacreBLEU) pour la traduction.
- Segments de plus de 30 s et cibles vides écartés au chargement (`load_manifest`).

## Références

- Article de référence : <https://aclanthology.org/2025.arabicnlp-main.22.pdf>
- Corpus : <https://huggingface.co/datasets/fbougares/TEDxTN>
- Whisper (Radford et al., 2023) ; NLLB (NLLB Team, 2022) ; sacreBLEU (Post, 2018).

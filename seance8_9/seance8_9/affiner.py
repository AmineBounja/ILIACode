"""
Fine-tuning LoRA de Qwen2.5-Coder-7B (Base ou Instruct).

Usage :
    python affiner_ameliore.py <dossier_modele> <dossier_adaptateur> [epoques]

Exemple :
    python affiner_ameliore.py ./Qwen2.5-Coder-7B ./adaptateur_qwen 3

Le script sépare paires.json en entraînement/validation, ne tronque pas
les réponses, masque la demande dans la loss, utilise LoRA, accumulation
de gradients, warmup/cosinus et sauvegarde le meilleur adaptateur.
"""

import json
import math
import random
import sys
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

# ------------------------------ Réglages ------------------------------

GRAINE = 42
RANG = 16
ALPHA = 32
DROPOUT = 0.05

CIBLES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]

LR = 1e-4
EPOQUES = 3
TAILLE_LOT = 1
ACCUMULATION = 8
LONGUEUR_MAX = 1024
TAUX_VALIDATION = 0.10
WARMUP_RATIO = 0.05
MAX_GRAD_NORM = 1.0

# ------------------------------ Arguments ------------------------------

if len(sys.argv) < 3:
    raise SystemExit(
        "Usage : python affiner_ameliore.py "
        "<dossier_modele> <dossier_adaptateur> [epoques]"
    )

modele_dir = sys.argv[1]
sortie = Path(sys.argv[2])

if len(sys.argv) >= 4:
    EPOQUES = int(sys.argv[3])

if EPOQUES < 1:
    raise ValueError("Le nombre d'époques doit être >= 1.")

if not torch.cuda.is_available():
    raise RuntimeError("CUDA est nécessaire pour exécuter ce script.")

random.seed(GRAINE)
torch.manual_seed(GRAINE)
torch.cuda.manual_seed_all(GRAINE)

# ------------------------------ Tokenizer ------------------------------

tok = AutoTokenizer.from_pretrained(modele_dir)

if tok.eos_token_id is None:
    raise ValueError("Le tokenizer ne possède pas de eos_token_id.")

if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token

FIN_TOUR = "<|im_end|>"
id_fin_tour = tok.convert_tokens_to_ids(FIN_TOUR)

if id_fin_tour is None or id_fin_tour == tok.unk_token_id:
    raise ValueError(f"Le tokenizer ne reconnaît pas {FIN_TOUR}.")

# Qwen Base utilise généralement <|endoftext|> comme EOS.
# Qwen Instruct utilise généralement <|im_end|>.
FIN_EXTRA = [] if tok.eos_token == FIN_TOUR else [tok.eos_token]

# ------------------------------ Données ------------------------------

fichier = Path("paires.json")
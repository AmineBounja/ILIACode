"""Affinage LoRA de Qwen2.5-Coder-7B (base ou Instruct).

Usage : python affiner.py <dossier_modele> <dossier_adaptateur> [epoques]

Changements par rapport à la version r=8 / q_proj+v_proj / 2 époques :
  - LoRA r=16 sur toutes les couches linéaires (attention + MLP)
  - 3 époques, lr 2e-4, scheduler cosine avec warmup
  - perte calculée seulement sur la réponse (la demande est masquée)
  - fin de séquence apprise : <|im_end|> puis <|endoftext|> si le modèle
    de base n'a pas <|im_end|> comme EOS (corrige « SANS ARRÊT »)
  - un exemple trop long pour LONGUEUR_MAX est écarté (jamais tronqué : une
    réponse coupée perdrait son <|im_end|> et réapprendrait à ne pas s'arrêter)
  - cache désactivé pendant l'entraînement (gradient checkpointing), suivi de
    la perte toutes les 50 mises à jour
"""
import json
import math
import random
import sys

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

# ---------------------------------------------------------------- réglages
RANG = 16                 # vLLM accepte 16 par défaut ; pour 32 : --max-lora-rank 32
ALPHA = 2 * RANG
DROPOUT = 0.05
CIBLES = ["q_proj", "k_proj", "v_proj", "o_proj",
          "gate_proj", "up_proj", "down_proj"]
LR = 2e-4
EPOQUES = 3
TAILLE_LOT = 4
ACCUMULATION = 2          # lot effectif = 8
LONGUEUR_MAX = 1024
GRAINE = 0

modele_dir = sys.argv[1]
sortie = sys.argv[2]
if len(sys.argv) > 3:
    EPOQUES = int(sys.argv[3])

random.seed(GRAINE)
torch.manual_seed(GRAINE)

# ---------------------------------------------------------------- données
tok = AutoTokenizer.from_pretrained(modele_dir)
if tok.pad_token is None:
    tok.pad_token = "<|endoftext|>"

FIN_TOUR = "<|im_end|>"
# Base : eos = <|endoftext|> ; Instruct : eos = <|im_end|> (pas de doublon)
FIN_EXTRA = "" if tok.eos_token == FIN_TOUR else tok.eos_token

paires = json.load(open("paires.json", encoding="utf-8"))


def encoder(p):
    demande = tok.apply_chat_template(
        [{"role": "user", "content": p["demande"]}],
        tokenize=False, add_generation_prompt=True)
    reponse = p["reponse"] + FIN_TOUR + FIN_EXTRA
    ids_demande = tok(demande, add_special_tokens=False).input_ids
    ids_reponse = tok(reponse, add_special_tokens=False).input_ids
    ids = (ids_demande + ids_reponse)[:LONGUEUR_MAX]
    labels = ([-100] * len(ids_demande) + ids_reponse)[:LONGUEUR_MAX]
    return ids, labels


exemples = []
for p in paires:
    ids, labels = encoder(p)
    if len(ids) < LONGUEUR_MAX:           # sinon la réponse serait coupée
        exemples.append((ids, labels))
print(f"{len(exemples)} exemples sur {len(paires)} "
      f"(longueur max {max(len(x[0]) for x in exemples)} tokens)")


def lot(indices):
    plus_long = max(len(exemples[i][0]) for i in indices)
    ids, labels, masque = [], [], []
    for i in indices:
        x, y = exemples[i]
        pad = plus_long - len(x)
        ids.append(x + [tok.pad_token_id] * pad)
        labels.append(y + [-100] * pad)
        masque.append([1] * len(x) + [0] * pad)
    return (torch.tensor(ids).cuda(), torch.tensor(labels).cuda(),
            torch.tensor(masque).cuda())


# ---------------------------------------------------------------- modèle
bf16 = torch.cuda.is_bf16_supported()
dtype = torch.bfloat16 if bf16 else torch.float16
modele = AutoModelForCausalLM.from_pretrained(modele_dir, dtype=dtype).cuda()
modele.config.use_cache = False
modele.gradient_checkpointing_enable()
modele.enable_input_require_grads()

config = LoraConfig(r=RANG, lora_alpha=ALPHA, lora_dropout=DROPOUT,
                    target_modules=CIBLES, task_type="CAUSAL_LM")
modele = get_peft_model(modele, config)
for p in modele.parameters():          # adaptateur en float32 (stabilité)
    if p.requires_grad:
        p.data = p.data.float()

n_train = sum(p.numel() for p in modele.parameters() if p.requires_grad)
print("paramètres entraînés", n_train)

# ---------------------------------------------------------------- entraînement
params = [p for p in modele.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)

lots_par_epoque = math.ceil(len(exemples) / TAILLE_LOT)
pas_total = max(1, EPOQUES * lots_par_epoque // ACCUMULATION)
pas_warmup = max(1, int(0.05 * pas_total))


def facteur_lr(pas):
    if pas < pas_warmup:
        return (pas + 1) / pas_warmup
    t = (pas - pas_warmup) / max(1, pas_total - pas_warmup)
    return 0.5 * (1 + math.cos(math.pi * t))


scaler = torch.amp.GradScaler("cuda", enabled=not bf16)
modele.train()
pas = 0
recente = []
for epoque in range(1, EPOQUES + 1):
    ordre = list(range(len(exemples)))
    random.shuffle(ordre)
    somme, nb = 0.0, 0
    for k in range(0, len(ordre), TAILLE_LOT):
        ids, labels, masque = lot(ordre[k:k + TAILLE_LOT])
        with torch.autocast("cuda", dtype=dtype):
            perte = modele(input_ids=ids, attention_mask=masque,
                           labels=labels).loss
        scaler.scale(perte / ACCUMULATION).backward()
        somme += perte.item()
        recente.append(perte.item())
        nb += 1
        if nb % ACCUMULATION == 0:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            for g in opt.param_groups:
                g["lr"] = LR * facteur_lr(pas)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            pas += 1
            if pas % 50 == 0:
                print(f"  mise à jour {pas}/{pas_total}, perte récente "
                      f"{sum(recente[-100:]) / len(recente[-100:]):.3f}", flush=True)
    print(f"époque {epoque}, perte moyenne {somme / nb:.3f}")

modele.save_pretrained(sortie)
print("adaptateur enregistré dans le dossier", sortie)
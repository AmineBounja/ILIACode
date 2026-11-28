import json
import math
import random
import sys

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

MOTEUR, SORTIE = sys.argv[1], sys.argv[2]

# --- Réglages -------------------------------------------------------------
EPOQUES = 2          # 2 passes suffisent pour apprendre le format et l'arrêt
LOT = 8              # 8 exemples par mise à jour (accumulation du gradient)
LR = 2e-4            # avec LoRA et un lot de 8, planning cosinus + échauffement
ECHAUFFEMENT = 0.05  # 5 % des mises à jour pour monter le taux d'apprentissage
RANG, ALPHA = 16, 32
MELANGE_CODE = 0.25  # part de code « brut » rejouée pour protéger la perplexité
MAX_EXPLICATION = 300  # même limite que maison() dans mesurer.py


def couper(texte, n=MAX_EXPLICATION):
    """Garde les phrases entières qui tiennent dans n caractères."""
    texte = texte.strip()
    if len(texte) <= n:
        return texte
    debut = texte[:n]
    fin = max(debut.rfind(". "), debut.rfind(".\n"))
    if debut.endswith("."):
        fin = max(fin, len(debut) - 1)
    return debut[:fin + 1].strip() if fin > 40 else None


def maison(type_demande, reponse):
    """Copie de maison() de mesurer.py : on n'entraîne que sur la manière maison."""
    reponse = reponse.strip()
    if type_demande == "explication":
        return "```" not in reponse and len(reponse) <= MAX_EXPLICATION
    return reponse.startswith("```python") and reponse.endswith("```") and reponse.count("```") == 2


def charger_paires():
    paires = json.load(open("paires.json", encoding="utf-8"))
    propres = []
    for p in paires:
        if p["type"] == "explication":
            p = {**p, "reponse": couper(p["reponse"])}
            if p["reponse"] is None:
                continue
        if maison(p["type"], p["reponse"]):
            propres.append(p)
    print(f"paires gardées {len(propres)} / {len(paires)}")
    return propres


def blocs_de_code(paires, tokeniseur, taille=512):
    """Petits « modules » de code brut (sans gabarit de conversation), pour la perplexité."""
    fonctions = [p["reponse"].strip().removeprefix("```python").removesuffix("```").strip()
                 for p in paires if p["type"] == "fonction"]
    random.shuffle(fonctions)
    blocs, courant = [], []
    for f in fonctions:
        courant.append(f)
        ids = tokeniseur("\n\n\n".join(courant))["input_ids"]
        if len(ids) >= taille:
            blocs.append(ids[:taille])
            courant = []
    return blocs


tokeniseur = AutoTokenizer.from_pretrained(MOTEUR)
moteur = AutoModelForCausalLM.from_pretrained(MOTEUR, torch_dtype=torch.bfloat16, device_map="cuda")
moteur.gradient_checkpointing_enable()
moteur.enable_input_require_grads()

moteur = get_peft_model(moteur, LoraConfig(
    r=RANG,
    lora_alpha=ALPHA,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    task_type="CAUSAL_LM"
))
entraines = [p for p in moteur.parameters() if p.requires_grad]
for p in entraines:
    p.data = p.data.float()
print("paramètres entraînés", sum(p.numel() for p in entraines))


def exemple(paire):
    demande = tokeniseur.apply_chat_template(
        [{"role": "user", "content": paire["demande"]}], tokenize=False, add_generation_prompt=True)
    ids_demande = tokeniseur(demande)["input_ids"]
    # Réponse tokenisée à part : aucun jeton ne peut fusionner avec le "\n" de la demande,
    # comme au moment de la génération. <|im_end|> reste dans les cibles : c'est l'arrêt.
    ids_reponse = tokeniseur(paire["reponse"] + "<|im_end|>")["input_ids"]
    ids = ids_demande + ids_reponse
    cibles = [-100] * len(ids_demande) + ids_reponse
    return torch.tensor([ids]).cuda(), torch.tensor([cibles]).cuda()


random.seed(0)
torch.manual_seed(0)
paires = charger_paires()
code_brut = blocs_de_code(paires, tokeniseur)
n_code = int(len(paires) * MELANGE_CODE / 8)  # blocs de 512 jetons, beaucoup plus longs qu'une paire
n_code = min(n_code, len(code_brut))
print("blocs de code brut par époque", n_code)

par_epoque = len(paires) + n_code
etapes = EPOQUES * math.ceil(par_epoque / LOT)
adam = torch.optim.AdamW(entraines, lr=LR, weight_decay=0.0)
planning = get_cosine_schedule_with_warmup(adam, int(ECHAUFFEMENT * etapes), etapes)

for epoque in range(EPOQUES):
    sequence = [("paire", p) for p in paires] + [("code", b) for b in random.sample(code_brut, n_code)]
    random.shuffle(sequence)
    pertes = []
    for k, (genre, x) in enumerate(sequence):
        if genre == "paire":
            ids, cibles = exemple(x)
        else:
            ids = torch.tensor([x]).cuda()
            cibles = ids
        perte = moteur(input_ids=ids, labels=cibles).loss
        (perte / LOT).backward()
        pertes.append(perte.item())
        if (k + 1) % LOT == 0 or k + 1 == len(sequence):
            torch.nn.utils.clip_grad_norm_(entraines, 1.0)
            adam.step()
            planning.step()
            adam.zero_grad()
    print(f"époque {epoque + 1}, perte moyenne {sum(pertes) / len(pertes):.3f}")

for p in entraines:
    p.data = p.data.to(torch.float16)
moteur.save_pretrained(SORTIE)
print("adaptateur enregistré dans le dossier", SORTIE)
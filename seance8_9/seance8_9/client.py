"""Client minimal pour le serveur vLLM (API compatible OpenAI).

    from client import demander
    texte, arrete = demander("Écris les tests de verifier_ticket.", "tests")

arrete = True  -> le modèle s'est arrêté seul (finish_reason == "stop")
arrete = False -> coupé à MAX_TOKENS
Le nom du modèle servi se règle avec le paramètre `modele` ou la variable
d'environnement MODELE_ILIACODE ("moteur" par défaut ; "iliacode" = adaptateur).
"""
import os

import requests

URL = os.environ.get("URL_ILIACODE", "http://127.0.0.1:8000/v1")
MODELE_PAR_DEFAUT = os.environ.get("MODELE_ILIACODE", "moteur")
MAX_TOKENS = 400
STOP_IDS = [151645]          # <|im_end|> (sans effet si le modèle ne l'émet pas)


def _entetes():
    return {"Authorization": "Bearer " + os.environ.get("CLE_ILIACODE", "")}


def demander(demande, genre="", modele=None, max_tokens=MAX_TOKENS):
    """Envoie `demande` au modèle ; renvoie (texte, arrete)."""
    corps = {
        "model": modele or MODELE_PAR_DEFAUT,
        "messages": [{"role": "user", "content": demande}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "skip_special_tokens": False,     # on veut VOIR les tokens parasites
        "stop_token_ids": STOP_IDS,
    }
    r = requests.post(URL + "/chat/completions", json=corps,
                      headers=_entetes(), timeout=300)
    if r.status_code != 200:
        raise RuntimeError(f"vLLM {r.status_code} : {r.text[:300]}")
    choix = r.json()["choices"][0]
    return choix["message"]["content"], choix["finish_reason"] == "stop"

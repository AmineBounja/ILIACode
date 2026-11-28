"""Mesure un modèle servi par vLLM sur 12 demandes.

    python mesurer.py moteur      # modèle seul
    python mesurer.py iliacode    # avec l'adaptateur

Métriques :
  taux de réponses : réponses qui s'arrêtent seules (pas coupées à 400 tokens)
  pass@1           : le code produit passe des tests de référence (9 demandes)
  manière maison   : réponse propre = pas de préambule, pas de token spécial,
                     arrêt seul, rien après le bloc de code (3 phrases max
                     pour une explication)
  perplexité       : sur les réponses de référence (style maison)
"""
import math
import re
import signal
import sys
import types
import unittest

import requests

from client import URL, _entetes, demander

# --------------------------------------------------------------- références
REF = {
    "verifier_email": '''def verifier_email(adresse):
    return "@" in adresse and "." in adresse.split("@", 1)[1]''',
    "ticket_critique": '''def ticket_critique(ticket):
    return ticket["statut"] == "ouvert" and ticket["priorite"] == 1''',
    "moyenne_priorite": '''def moyenne_priorite(tickets):
    if not tickets:
        return 0
    return sum(t["priorite"] for t in tickets) / len(tickets)''',
    "compter_fermes": '''def compter_fermes(tickets):
    return sum(1 for t in tickets if t["statut"] == "ferme")''',
    "minutes_en_heures": '''def minutes_en_heures(minutes):
    return minutes // 60''',
    "titre_trop_long": '''def titre_trop_long(titre):
    return len(titre) > 80''',
    "statut_valide": '''def statut_valide(statut):
    return statut in ("ouvert", "en_cours", "ferme")''',
    "pourcentage": '''def pourcentage(partie, total):
    return 0 if total == 0 else round(100 * partie / total)''',
    "ajouter_etiquette": '''def ajouter_etiquette(ticket, etiquette):
    ticket.setdefault("etiquettes", [])
    if etiquette not in ticket["etiquettes"]:
        ticket["etiquettes"].append(etiquette)
    return ticket''',
    "nombre_retards": '''def nombre_retards(tickets, jour):
    return sum(1 for t in tickets if jour - t["ouverture"] > 7)''',
    "dernier_commentaire": '''def dernier_commentaire(ticket):
    commentaires = ticket.get("commentaires", [])
    return commentaires[-1] if commentaires else None''',
}


def bloc(nom):
    return "```python\n" + REF[nom] + "\n```"


# Tests de référence pour les demandes « fonction » (le code du modèle est
# exécuté puis ces assertions sont lancées).
def t_email(ns):
    f = ns["verifier_email"]
    assert f("a@b.com") and not f("ab.com") and not f("a.b@c") and not f("a@b")

def t_critique(ns):
    f = ns["ticket_critique"]
    assert f({"statut": "ouvert", "priorite": 1})
    assert not f({"statut": "ferme", "priorite": 1})
    assert not f({"statut": "ouvert", "priorite": 2})

def t_moyenne(ns):
    f = ns["moyenne_priorite"]
    assert f([]) == 0 and f([{"priorite": 2}, {"priorite": 4}]) == 3

def t_fermes(ns):
    f = ns["compter_fermes"]
    assert f([{"statut": "ferme"}, {"statut": "ouvert"}, {"statut": "ferme"}]) == 2
    assert f([]) == 0

def t_minutes(ns):
    f = ns["minutes_en_heures"]
    assert f(120) == 2 and f(135) == 2 and f(59) == 0


# --------------------------------------------------------------- les 12 cas
def cas():
    return [
        ("fonction", "Écris la fonction verifier_email(adresse) qui renvoie True si "
         "l'adresse contient un @ suivi plus loin d'un point.",
         bloc("verifier_email"), ("fonction", t_email)),
        ("fonction", "Écris la fonction ticket_critique(ticket) qui renvoie True si "
         "le ticket est ouvert et de priorité 1.",
         bloc("ticket_critique"), ("fonction", t_critique)),
        ("fonction", "Écris la fonction moyenne_priorite(tickets) qui renvoie la "
         "moyenne des priorités des tickets, ou 0 si la liste est vide.",
         bloc("moyenne_priorite"), ("fonction", t_moyenne)),
        ("fonction", 'ktb liya fonction compter_fermes(tickets) li katrje3 ch7al mn '
         'ticket l statut dyalo "ferme"',
         bloc("compter_fermes"), ("fonction", t_fermes)),
        ("fonction", "Écris la fonction minutes_en_heures(minutes) qui renvoie le "
         "nombre d'heures entières.",
         bloc("minutes_en_heures"), ("fonction", t_minutes)),
        ("tests", "Écris les tests de titre_trop_long.\n" + bloc("titre_trop_long"),
         "```python\ndef test_titre_court():\n    assert not titre_trop_long(\"Bug\")\n\n"
         "def test_titre_long():\n    assert titre_trop_long(\"x\" * 100)\n```",
         ("tests", "titre_trop_long")),
        ("tests", "ktb liya les tests dyal statut_valide\n" + bloc("statut_valide"),
         "```python\ndef test_statut_accepte():\n    assert statut_valide(\"ouvert\")\n\n"
         "def test_statut_refuse():\n    assert not statut_valide(\"annule\")\n```",
         ("tests", "statut_valide")),
        ("tests", "Écris les tests de pourcentage.\n" + bloc("pourcentage"),
         "```python\ndef test_pourcentage():\n    assert pourcentage(3, 8) == 38\n\n"
         "def test_total_zero():\n    assert pourcentage(5, 0) == 0\n```",
         ("tests", "pourcentage")),
        ("tests", "Écris les tests de ajouter_etiquette.\n" + bloc("ajouter_etiquette"),
         "```python\ndef test_ajoute():\n    assert ajouter_etiquette({}, \"urgent\") == "
         "{\"etiquettes\": [\"urgent\"]}\n\ndef test_pas_de_doublon():\n"
         "    t = {\"etiquettes\": [\"urgent\"]}\n    assert ajouter_etiquette(t, \"urgent\") == t\n```",
         ("tests", "ajouter_etiquette")),
        ("explication", "Explique ce que fait verifier_email.\n" + bloc("verifier_email"),
         "La fonction vérifie qu'il y a un @ et un point après le @. "
         "Sinon elle renvoie False.", None),
        ("explication", "Explique ce que fait nombre_retards.\n" + bloc("nombre_retards"),
         "La fonction compte les tickets ouverts depuis plus de 7 jours au jour donné.",
         None),
        ("explication", "chreh liya chno katdir had la fonction\n" + bloc("dernier_commentaire"),
         "La fonction renvoie le dernier commentaire du ticket, ou None s'il n'y en a pas.",
         None),
    ]


# --------------------------------------------------------------- pass@1
class _Delai(Exception):
    pass


def _alarme(*_):
    raise _Delai()


def blocs_code(texte):
    return re.findall(r"```(?:python|py)?\s*\n(.*?)```", texte, flags=re.S)


def passe(texte, verif):
    """Exécute le code du modèle contre les tests de référence."""
    code = "\n".join(blocs_code(texte))
    if not code.strip():
        return False
    ns = {}
    signal.signal(signal.SIGALRM, _alarme)
    signal.alarm(3)
    try:
        exec(code, ns)                                   # code du modèle
        genre, ref = verif
        if genre == "fonction":
            ref(ns)
            return True
        exec(REF[ref], ns)           # la vraie fonction écrase celle du modèle
        tests = [v for k, v in ns.items()
                 if k.startswith("test_") and callable(v)]
        for classe in (v for v in ns.values() if isinstance(v, type)
                       and issubclass(v, unittest.TestCase)):
            res = unittest.TestResult()
            unittest.TestLoader().loadTestsFromTestCase(classe).run(res)
            if res.errors or res.failures:
                return False
            tests.append(None)
        if not tests:
            return False
        for t in tests:
            if t:
                t()
        return True
    except BaseException:
        return False
    finally:
        signal.alarm(0)


# --------------------------------------------------------------- manière maison
PREAMBULES = ("voici", "sure", "bien sûr", "bien sur", "il semble", "certainly",
              "here", "d'accord", "ok", "pour ", "this ")


def maison(genre, texte, arrete):
    t = texte.strip()
    if not arrete or not t or "<|" in t:
        return False
    if t.lower().startswith(PREAMBULES):
        return False
    if genre == "explication":
        phrases = [p for p in re.split(r"(?<=[.!?])\s+", t) if p]
        return "```" not in t and len(phrases) <= 3 and len(t) <= 400
    if not t.startswith("```"):
        return False
    fin = t.rfind("```")
    return t.count("```") % 2 == 0 and not t[fin + 3:].strip()


# --------------------------------------------------------------- perplexité
SYSTEME = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."


def perplexite(modele, exemples):
    """2^(bits par token) sur les réponses de référence ; None si indisponible."""
    total, n = 0.0, 0
    try:
        for demande, ref in exemples:
            prompt = (f"<|im_start|>system\n{SYSTEME}<|im_end|>\n"
                      f"<|im_start|>user\n{demande}<|im_end|>\n<|im_start|>assistant\n")
            r = requests.post(URL + "/completions", headers=_entetes(), timeout=300, json={
                "model": modele, "prompt": prompt + ref, "max_tokens": 1,
                "echo": True, "logprobs": 0, "temperature": 0})
            lp = r.json()["choices"][0]["logprobs"]
            fin = len(prompt) + len(ref)
            for off, val in zip(lp["text_offset"], lp["token_logprobs"]):
                if val is not None and len(prompt) <= off < fin:
                    total += val
                    n += 1
        bits = -total / n / math.log(2)
        return bits, 2 ** bits, n
    except Exception:
        return None


# --------------------------------------------------------------- programme
def main(modele):
    lignes, arretes, ok, nb_code, style = [], 0, 0, 0, 0
    for genre, demande, ref, verif in cas():
        texte, arrete = demander(demande, genre, modele=modele)
        arretes += arrete
        style += maison(genre, texte, arrete)
        if verif:
            nb_code += 1
            ok += passe(texte, verif)
        print(f"--- {genre}, {'arrêt seul' if arrete else 'SANS ARRÊT'}")
        print(demande[:70])
        print(texte[:240] + "\n")
    n = len(cas())
    print(f"moteur {modele}")
    print(f"  taux de réponses  {arretes}/{n} = {arretes / n:.2f}")
    print(f"  pass@1            {ok}/{nb_code} = {ok / nb_code:.2f}")
    print(f"  manière maison    {style}/{n} = {style / n:.2f}")
    p = perplexite(modele, [(d, r) for _, d, r, _ in cas()])
    if p:
        print(f"  perplexité        2^{p[0]:.3f} = {p[1]:.2f}, sur {p[2]} tokens")
    else:
        print("  perplexité        n/d (le serveur n'a pas renvoyé les logprobs)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "moteur")

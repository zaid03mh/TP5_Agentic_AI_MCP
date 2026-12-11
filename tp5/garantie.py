"""Outil local `consulter_garantie` : interroge le registre des garanties en lecture seule."""

from __future__ import annotations

import json
import re
from datetime import date
from functools import lru_cache
from types import MappingProxyType

from langchain_core.tools import tool

from tp5.config import FICHIER_GARANTIES


@lru_cache(maxsize=1)
def _registre() -> MappingProxyType:
    """Charge le registre une seule fois et l'expose en lecture seule (aucune écriture possible)."""
    with open(FICHIER_GARANTIES, encoding="utf-8") as f:  # ouverture en mode lecture
        lignes = json.load(f)
    return MappingProxyType({ligne["numero_serie"]: MappingProxyType(ligne) for ligne in lignes})


def _ajouter_mois(d: date, mois: int) -> date:
    annee, m = divmod(d.month - 1 + mois, 12)
    return date(d.year + annee, m + 1, min(d.day, 28))


def verifier_garantie(numero_serie: str, aujourd_hui: date | None = None) -> dict:
    numero = numero_serie.strip().upper()
    entree = _registre().get(numero)
    if entree is None:
        return {"numero_serie": numero, "trouve": False}
    achat = date.fromisoformat(entree["date_achat"])
    fin = _ajouter_mois(achat, entree["duree_mois"])
    jour = aujourd_hui or date.today()
    return {
        "numero_serie": numero,
        "trouve": True,
        "modele": entree["modele"],
        "date_achat": entree["date_achat"],
        "fin_garantie": fin.isoformat(),
        "sous_garantie": jour <= fin,
        "jours_restants": max((fin - jour).days, 0),
    }


@tool
def consulter_garantie(numero_serie: str) -> str:
    """Consulte le registre des garanties (lecture seule) à partir du numéro de série de l'appareil."""
    return json.dumps(verifier_garantie(numero_serie), ensure_ascii=False)


def extraire_numero_serie(texte: str) -> str | None:
    m = re.search(r"\b([A-Z]{2}\d{2,3}-\d{4})\b", texte.upper())
    return m.group(1) if m else None

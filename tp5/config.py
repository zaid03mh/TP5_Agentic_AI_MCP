"""Configuration du TP5 : chemins, serveur MCP et LLM (API compatible OpenAI)."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

RACINE = Path(__file__).resolve().parent.parent
load_dotenv(RACINE / ".env")

DOSSIER_DONNEES = RACINE / "donnees"
DOSSIER_MANUELS = DOSSIER_DONNEES / "manuels"
DOSSIER_PHOTOS = DOSSIER_DONNEES / "photos"
DOSSIER_FIGURES = DOSSIER_DONNEES / "figures_extraites"
FICHIER_GARANTIES = DOSSIER_DONNEES / "registre_garanties.json"
CHEMIN_CHROMA = RACINE / "chroma_manuels"

# Serveur MCP (transport streamable-http)
MCP_HOST = os.getenv("MCP_HOST", "127.0.0.1")
MCP_PORT = int(os.getenv("MCP_PORT", "23000"))
MCP_URL = os.getenv("MCP_URL", f"http://localhost:{MCP_PORT}/mcp")

# CLIP (identique au TP3)
CLIP_MODEL_NAME = "ViT-B-32"
CLIP_PRETRAINED = "laion2b_s34b_b79k"

# LLM : n'importe quelle API compatible OpenAI (OpenAI, Ollama local/cloud, vLLM, LM Studio...)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "").strip() or None
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")


def get_llm():
    """Retourne un ChatOpenAI configuré, ou None si aucun LLM n'est configuré.

    Sans LLM, le graphe fonctionne en « mode déterministe » : classification par règles et
    appels d'outils directs (les appels MCP restent réels). Cela permet d'exécuter le TP
    sans clé API, et de vérifier le routage de manière reproductible.
    """
    if not OPENAI_API_KEY:
        return None
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=OPENAI_MODEL, api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL, temperature=0)

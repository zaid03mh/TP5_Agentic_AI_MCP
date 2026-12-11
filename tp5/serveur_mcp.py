"""Serveur MCP (FastMCP, transport streamable-http) exposant l'outil distant `RAG_multimodal`.

Usage : uv run python -m tp5.serveur_mcp      ->  http://localhost:23000/mcp
"""

from __future__ import annotations

import logging

from mcp.server.fastmcp import FastMCP

from tp5.config import MCP_HOST, MCP_PORT

logging.basicConfig(level=logging.INFO, format="[serveur MCP] %(message)s")
log = logging.getLogger("serveur_mcp")

mcp = FastMCP("sav-documentation", host=MCP_HOST, port=MCP_PORT)


@mcp.tool(name="RAG_multimodal")
def rag_multimodal(question: str, image_id: str | None = None) -> str:
    """Recherche dans les manuels techniques (texte + figures) et renvoie une réponse sourcée.

    Args:
        question: la question du client sur le dépannage ou l'utilisation de l'appareil.
        image_id: référence optionnelle de la photo jointe par le client (ex. "img_px200_01").
    """
    from tp5.rag_multimodal import repondre

    log.info("RAG_multimodal(question=%r, image_id=%r)", question, image_id)
    return repondre(question, image_id)


if __name__ == "__main__":
    from tp5.indexation import charger_clip

    charger_clip()  # préchargement du modèle pour que le premier appel soit rapide
    log.info("Démarrage sur http://%s:%s/mcp", MCP_HOST, MCP_PORT)
    mcp.run(transport="streamable-http")

"""Exécute les deux scénarios de test du TP5 (le serveur MCP doit être démarré).

    Terminal 1 : uv run python -m tp5.serveur_mcp
    Terminal 2 : uv run python main.py
"""

from __future__ import annotations

import asyncio

from tp5.config import RACINE, get_llm
from tp5.orchestrateur import construire_graphe

SCENARIOS = [
    {
        "nom": "Exemple 1 - Assistance documentaire",
        "requete": "Mon imprimante PX-200 affiche un voyant clignotant. Que signifie le pictogramme sur la photo jointe ?",
        "image_id": "img_px200_01",
    },
    {
        "nom": "Exemple 2 - Vérification de garantie",
        "requete": "Est-ce que mon imprimante est encore sous garantie ? Son numéro de série est PX200-0042.",
        "image_id": None,
    },
]


async def main() -> None:
    graphe = construire_graphe()
    (RACINE / "graphe.mmd").write_text(graphe.get_graph().draw_mermaid(), encoding="utf-8")
    print("Mode :", "LLM (API compatible OpenAI)" if get_llm() else "déterministe (aucun OPENAI_API_KEY)")
    for s in SCENARIOS:
        print("\n" + "=" * 90 + f"\n{s['nom']}\nRequête : {s['requete']}  | photo : {s['image_id']}\n" + "-" * 90)
        etat = await graphe.ainvoke({"requete": s["requete"], "image_id": s["image_id"]})
        for ligne in etat["trace"]:
            print("  •", ligne)
        print("\nRéponse finale :\n" + etat["reponse"])


if __name__ == "__main__":
    asyncio.run(main())

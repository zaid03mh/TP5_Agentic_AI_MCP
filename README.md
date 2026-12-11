# TP5 — Agentic AI et MCP (LangChain & LangGraph)

**Module :** IA Générative Multi Modale (5 IADADA – EMSI)  
**Enseignant :** Pr. Mohamed YOUSSFI

## Contexte
Le SAV d'un distributeur d'appareils électroniques automatise deux catégories de demandes (une seule par demande) :
1. **Dépannage / assistance documentaire** : question texte + photo éventuelle de l'écran ;
2. **Vérification de garantie** : à partir d'un numéro de série.

## Architecture
```mermaid
graph TD
    S([START]) --> O[orchestrateur<br/>classification]
    O -- documentation --> D[agent_documentaire<br/>client MCP]
    O -- garantie --> G[agent_garantie<br/>outil local]
    D --> O
    G --> O
    O -- réponse finale --> E([END])
    D -. streamable-http .-> M[(Serveur MCP FastMCP<br/>localhost:23000/mcp<br/>outil RAG_multimodal)]
    M --> R[RAG multimodal<br/>CLIP + ChromaDB<br/>manuels PDF]
    G --> W[(registre_garanties.json<br/>lecture seule)]
```

| Fichier | Rôle |
|---|---|
| `tp5/donnees.py` | Génère les données **fictives** : manuels PDF PX-200 et SC-50 (texte + pictogrammes), photo client `img_px200_01`, registre des garanties |
| `tp5/indexation.py` | Pipeline du TP3 : PyMuPDF → CLIP `ViT-B-32 / laion2b_s34b_b79k` (512 dim., normalisé L2) → ChromaDB persistant |
| `tp5/rag_multimodal.py` | Agent RAG : Image→Image (photo → figure du manuel), Texte→Texte hybride (CLIP + lexical IDF, filtrage par modèle), Texte→Image ; réponse sourcée `[document, page, figure]` |
| `tp5/serveur_mcp.py` | Serveur **FastMCP** (`streamable-http`, `http://localhost:23000/mcp`) exposant l'outil `RAG_multimodal` |
| `tp5/garantie.py` | Outil local `consulter_garantie` (registre exposé en `MappingProxyType`, lecture seule) |
| `tp5/orchestrateur.py` | `StateGraph` LangGraph, `AgentState`, routage conditionnel, `agent_documentaire` (`MultiServerMCPClient`) et `agent_garantie` |
| `main.py` | Exécute les 2 scénarios de l'énoncé |
| `TP5_Agentic_AI_MCP.ipynb` / `.pdf` | Notebook exécuté (démarre le serveur MCP, lance les scénarios) et son export PDF |

## Installation (UV)
```bash
uv sync
uv run python -m tp5.donnees      # données fictives
uv run python -m tp5.indexation   # index CLIP + ChromaDB
```

## Exécution
```bash
# Terminal 1 : serveur MCP
uv run python -m tp5.serveur_mcp
# Terminal 2 : orchestrateur + scénarios
uv run python main.py
```

### Mode LLM ou mode déterministe
Copier `.env.example` en `.env` et renseigner une API compatible OpenAI (OpenAI, Ollama, vLLM…).
- **Avec LLM** : classification par sortie structurée (`with_structured_output`) et agents ReAct `create_agent` qui choisissent eux-mêmes leurs outils.
- **Sans clé** : classification par règles et appels d'outils directs. Les appels MCP restent réels (le serveur tourne dans un autre processus). C'est ce mode qui a servi à exécuter le notebook livré.

## Résultats attendus (obtenus)
| Scénario | Routage |
|---|---|
| « Mon imprimante PX-200 affiche un voyant clignotant… » + `img_px200_01` | `documentation` → `agent_documentaire` → MCP `RAG_multimodal` → *Figure 1 – Bourrage papier (E-01), manuel_PX-200.pdf p.2* |
| « …encore sous garantie ? … PX200-0042 » | `garantie` → `agent_garantie` → `consulter_garantie` → sous garantie jusqu'au 2027-06-15 |

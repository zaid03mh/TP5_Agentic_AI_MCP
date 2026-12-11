"""Orchestrateur LangGraph : classification de la demande et routage vers l'agent spécialisé.

    START -> orchestrateur --(documentation)--> agent_documentaire --> orchestrateur -> END
                          \--(garantie)------> agent_garantie -----/
"""

from __future__ import annotations

import json
import operator
from typing import Annotated, Literal, TypedDict

from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from tp5.config import MCP_URL, get_llm
from tp5.garantie import consulter_garantie, extraire_numero_serie

Categorie = Literal["documentation", "garantie"]


class AgentState(TypedDict, total=False):
    requete: str
    image_id: str | None
    categorie: Categorie
    reponse: str
    trace: Annotated[list[str], operator.add]  # journal des étapes (concaténé à chaque nœud)


class Classification(BaseModel):
    categorie: Categorie = Field(
        description="'garantie' si le client demande si son appareil est sous garantie (numéro de série), "
        "'documentation' pour toute question de dépannage ou d'utilisation."
    )


PROMPT_CLASSIFICATION = (
    "Tu es l'orchestrateur du service après-vente. Classe la demande client dans UNE seule catégorie : "
    "'documentation' (dépannage, assistance, signification d'un voyant/pictogramme) ou "
    "'garantie' (vérification de garantie à partir d'un numéro de série).\n\nDemande : {requete}"
)


def classifier_par_regles(requete: str) -> Categorie:
    texte = requete.lower()
    if "garantie" in texte or ("série" in texte and extraire_numero_serie(requete)):
        return "garantie"
    return "documentation"


# --------------------------------------------------------------------------- nœuds
async def orchestrateur(state: AgentState) -> AgentState:
    if state.get("reponse"):
        return {"trace": ["orchestrateur : réponse finale disponible -> END"]}
    llm = get_llm()
    if llm is not None:
        resultat = await llm.with_structured_output(Classification).ainvoke(
            PROMPT_CLASSIFICATION.format(requete=state["requete"])
        )
        categorie, methode = resultat.categorie, "LLM"
    else:
        categorie, methode = classifier_par_regles(state["requete"]), "règles"
    agent = "agent_documentaire" if categorie == "documentation" else "agent_garantie"
    return {"categorie": categorie, "trace": [f"orchestrateur : catégorie '{categorie}' ({methode}) -> {agent}"]}


def router(state: AgentState) -> str:
    if state.get("reponse"):
        return END
    return "agent_documentaire" if state["categorie"] == "documentation" else "agent_garantie"


def _appels_outils(messages) -> list[str]:
    return [f"{tc['name']}({json.dumps(tc['args'], ensure_ascii=False)})" for m in messages for tc in getattr(m, "tool_calls", []) or []]


async def agent_documentaire(state: AgentState) -> AgentState:
    """Agent documentaire : client MCP connecté au serveur qui expose `RAG_multimodal`."""
    client = MultiServerMCPClient({"sav_documentation": {"url": MCP_URL, "transport": "streamable_http"}})
    outils = await client.get_tools()
    llm = get_llm()
    if llm is not None:
        from langchain.agents import create_agent

        agent = create_agent(
            llm,
            outils,
            system_prompt=(
                "Tu es l'agent documentaire du SAV. Utilise l'outil RAG_multimodal pour chercher dans les "
                "manuels (en lui transmettant la référence de photo si elle existe), puis réponds en citant les sources."
            ),
        )
        photo = f"\n(Photo jointe : image_id={state['image_id']})" if state.get("image_id") else ""
        resultat = await agent.ainvoke({"messages": [("user", state["requete"] + photo)]})
        appels = _appels_outils(resultat["messages"])
        reponse = resultat["messages"][-1].content
    else:
        outil = next(o for o in outils if o.name == "RAG_multimodal")
        args = {"question": state["requete"], "image_id": state.get("image_id")}
        reponse = await outil.ainvoke(args)
        if isinstance(reponse, list):  # contenu MCP renvoyé sous forme de blocs
            reponse = "\n".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in reponse)
        appels = [f"RAG_multimodal({json.dumps(args, ensure_ascii=False)})"]
    return {"reponse": reponse, "trace": [f"agent_documentaire : appel MCP {a}" for a in appels]}


async def agent_garantie(state: AgentState) -> AgentState:
    """Agent garantie : outil local `consulter_garantie` (registre en lecture seule)."""
    llm = get_llm()
    if llm is not None:
        from langchain.agents import create_agent

        agent = create_agent(
            llm,
            [consulter_garantie],
            system_prompt="Tu es l'agent garantie du SAV. Utilise consulter_garantie puis réponds clairement au client.",
        )
        resultat = await agent.ainvoke({"messages": [("user", state["requete"])]})
        return {
            "reponse": resultat["messages"][-1].content,
            "trace": [f"agent_garantie : appel outil local {a}" for a in _appels_outils(resultat["messages"])],
        }

    numero = extraire_numero_serie(state["requete"])
    if numero is None:
        return {"reponse": "Merci d'indiquer le numéro de série de l'appareil.", "trace": ["agent_garantie : numéro absent"]}
    info = json.loads(consulter_garantie.invoke({"numero_serie": numero}))
    if not info["trouve"]:
        reponse = f"Le numéro de série {numero} est introuvable dans le registre des garanties."
    elif info["sous_garantie"]:
        reponse = (
            f"Oui, votre {info['modele']} (n° {numero}) est sous garantie jusqu'au {info['fin_garantie']} "
            f"({info['jours_restants']} jours restants)."
        )
    else:
        reponse = f"Non, la garantie de votre {info['modele']} (n° {numero}) a expiré le {info['fin_garantie']}."
    return {"reponse": reponse, "trace": [f"agent_garantie : appel outil local consulter_garantie({numero!r}) -> {info}"]}


def construire_graphe():
    graphe = StateGraph(AgentState)
    graphe.add_node("orchestrateur", orchestrateur)
    graphe.add_node("agent_documentaire", agent_documentaire)
    graphe.add_node("agent_garantie", agent_garantie)
    graphe.add_edge(START, "orchestrateur")
    graphe.add_conditional_edges(
        "orchestrateur", router, {"agent_documentaire": "agent_documentaire", "agent_garantie": "agent_garantie", END: END}
    )
    graphe.add_edge("agent_documentaire", "orchestrateur")
    graphe.add_edge("agent_garantie", "orchestrateur")
    return graphe.compile()

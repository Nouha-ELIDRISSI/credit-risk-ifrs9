from typing import Any, Dict, List, Optional, TypedDict
from langgraph.graph import END, StateGraph


class MourabahaAgentState(TypedDict, total=False):
    query: str
    salaire: float
    produit: str
    intent: str  # 'simulation' or 'information'
    montant: int
    duree: int  # in years
    taux_marge_annuel: float
    simulation_data: Optional[Dict[str, Any]]
    sources: List[Dict[str, str]]
    retrieved_chunks: List[Dict[str, Any]]
    answer: str
    actions: List[Dict[str, Any]]


def simulation_node(state: MourabahaAgentState) -> MourabahaAgentState:
    """Deterministic Mourabaha simulation (zero LLM arithmetic)."""
    m_fin = float(state["montant"])  # Financed amount (MAD)
    d_fin = float(state["duree"])  # Duration in years
    tau = float(
        state.get("taux_marge_annuel", 0.045)
    )  # Fixed annual profit margin
    salaire = float(state["salaire"])

    m_tot = m_fin * tau * d_fin  # Total fixed margin
    p_vente = m_fin + m_tot  # Deferred sale price
    mensualite = round(p_vente / (12.0 * d_fin))
    c_max = 0.45 * salaire  # BAM prudential DSTI ceiling (45%)

    state["simulation_data"] = {
        "marge_totale": m_tot,
        "prix_vente": p_vente,
        "mensualite": mensualite,
        "mensualite_max": c_max,
        "depassement": mensualite > c_max,
    }
    return state


def route_by_intent(state: MourabahaAgentState) -> str:
    return (
        "simulation"
        if state.get("intent") == "simulation"
        else "rag_retrieval"
    )


def build_mourabaha_langgraph(
    classify_intent_node,
    rag_retrieval_node,
    llm_synthesis_node,
    action_attachment_node,
):
    g = StateGraph(MourabahaAgentState)

    g.add_node("classify_intent", classify_intent_node)
    g.add_node("simulation", simulation_node)  # Deterministic arithmetic
    g.add_node("rag_retrieval", rag_retrieval_node)  # Vector document search
    g.add_node("llm_synthesis", llm_synthesis_node)  # Grounded synthesis
    g.add_node("action_attachment", action_attachment_node)

    g.set_entry_point("classify_intent")
    g.add_conditional_edges(
        "classify_intent",
        route_by_intent,
        {"simulation": "simulation", "rag_retrieval": "rag_retrieval"},
    )
    g.add_edge("simulation", "action_attachment")
    g.add_edge("rag_retrieval", "llm_synthesis")
    g.add_edge("llm_synthesis", "action_attachment")
    g.add_edge("action_attachment", END)

    return g.compile()

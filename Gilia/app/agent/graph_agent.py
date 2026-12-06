r"""The support-ops agent loop, rebuilt as a LangGraph state graph.

    classify -> retrieve -> draft -> gate --(approved + evidence)--> act
                                       \--(anything else)---------> END

Piece 4: the same loop as app/agent/agent.py, expressed as an explicit
graph instead of hand-rolled control flow. The step logic is NOT
duplicated — every node delegates to the original SupportAgent's
methods, so the two engines cannot drift apart in behavior; the graph
only owns the routing. What the graph buys: the flow is data (nodes
and edges you can draw, inspect, and rewire), the state is one typed
object passed node to node, and branching (the approval gate, the
no-evidence exit) is declared as conditional edges instead of ifs
buried in a method.

Select it with AGENT_ENGINE=graph (default stays AGENT_ENGINE=loop).
Both engines return the same AgentResult and record the same steps.
"""
from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

from app.agent.agent import AgentResult, SupportAgent
from app.agent.github_client import GitHubIssuesClient
from app.audit import AuditLog
from app.config import Settings
from app.connectors.slack_client import SlackClient
from app.retrieval.search import HybridSearcher
from app.tools import AgentToolPolicy, ToolRegistry
from app.tracing import start_span


class TicketState(TypedDict, total=False):
    title: str
    body: str
    approve: bool
    notify_slack: bool
    actor: str
    steps: Annotated[list[str], operator.add]
    category: str
    priority: str
    results: list          # kept SearchResults (above the evidence floor)
    draft: str
    sources: list[str]
    status: str
    action: dict | None


class LangGraphAgent:
    """Drop-in twin of SupportAgent, driven by a compiled StateGraph."""

    def __init__(self, searcher: HybridSearcher, settings: Settings,
                 github: GitHubIssuesClient | None = None,
                 slack: SlackClient | None = None,
                 audit_log: AuditLog | None = None,
                 agent_name: str = "support_ops",
                 tool_registry: ToolRegistry | None = None,
                 tool_policy: AgentToolPolicy | None = None) -> None:
        # The hand-rolled agent does the actual step work; the graph
        # only routes between its methods.
        self._impl = SupportAgent(
            searcher=searcher, settings=settings, github=github, slack=slack,
            audit_log=audit_log, agent_name=agent_name,
            tool_registry=tool_registry, tool_policy=tool_policy,
        )
        self.tools = self._impl.tools
        self.settings = settings
        self.graph = self._build_graph()

    # -- nodes (each returns a partial state update) ----------------------
    def _classify_node(self, state: TicketState) -> dict:
        steps: list[str] = []
        category, priority = self._impl._classify(
            state["title"], state["body"], steps)
        return {"category": category, "priority": priority, "steps": steps}

    def _retrieve_node(self, state: TicketState) -> dict:
        steps: list[str] = []
        results = self._impl._retrieve(
            state["title"], state["body"], steps,
            actor=state.get("actor", "api"),
        )
        return {"results": results,
                "sources": [r.chunk.source for r in results],
                "steps": steps}

    def _draft_node(self, state: TicketState) -> dict:
        steps: list[str] = []
        draft = self._impl._draft(state["title"], state["body"],
                                  state["results"], steps)
        return {"draft": draft, "steps": steps}

    def _gate_node(self, state: TicketState) -> dict:
        steps: list[str] = []
        decision = self._impl._gate(state["results"], state["approve"], steps)
        if decision != "approved":
            return {"status": decision, "action": None, "steps": steps}
        return {"status": "approved", "steps": steps}

    def _act_node(self, state: TicketState) -> dict:
        steps: list[str] = []
        action = self._impl._act(
            state["category"], state["priority"], state["title"],
            state["draft"], steps,
            approve=bool(state.get("approve", False)),
            notify_slack=bool(state.get("notify_slack", False)),
            actor=state.get("actor", "api"),
            sources=state.get("sources", []),
        )
        return {"status": "acted", "action": action, "steps": steps}

    # -- routing ------------------------------------------------------------
    @staticmethod
    def _after_gate(state: TicketState) -> str:
        return "act" if state["status"] == "approved" else END

    def _build_graph(self):
        builder = StateGraph(TicketState)
        builder.add_node("classify", self._classify_node)
        builder.add_node("retrieve", self._retrieve_node)
        builder.add_node("draft", self._draft_node)
        builder.add_node("gate", self._gate_node)
        builder.add_node("act", self._act_node)
        builder.add_edge(START, "classify")
        builder.add_edge("classify", "retrieve")
        builder.add_edge("retrieve", "draft")
        builder.add_edge("draft", "gate")
        builder.add_conditional_edges("gate", self._after_gate,
                                      {"act": "act", END: END})
        builder.add_edge("act", END)
        return builder.compile()

    # -- public API (identical shape to SupportAgent.process_ticket) -------
    def process_ticket(self, title: str, body: str = "",
                       approve: bool = False,
                       actor: str = "api",
                       notify_slack: bool = False) -> AgentResult:
        with start_span("agent.ticket", {
            "title": title[:200],
            "approve": approve,
            "engine": "graph",
        }, settings=self.settings) as span:
            final = self.graph.invoke({
                "title": title, "body": body, "approve": approve,
                "notify_slack": notify_slack, "actor": actor, "steps": [],
            })
            sources = final.get("sources", [])
            span.set_output(category=final["category"],
                            priority=final["priority"],
                            status=final["status"],
                            sources=sources)
            out = AgentResult(
                category=final["category"],
                priority=final["priority"],
                draft=final["draft"],
                sources=sources,
                status=final["status"],
                action=final.get("action"),
                steps=final.get("steps", []),
            )
            self._impl._record_run_audit(
                title=title, body=body, approve=approve, actor=actor,
                engine="graph", result=out,
            )
            return out

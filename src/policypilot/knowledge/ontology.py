"""Query layer over the policy ontology (OWL/RDF in Turtle, queried with SPARQL via rdflib)."""
import re
from decimal import Decimal
from pathlib import Path
from typing import Any, Optional

from rdflib import Graph, Namespace, URIRef
from rdflib.namespace import RDFS

from policypilot.config import DATA_DIR

PP = Namespace("http://policypilot.example/onto#")
NAMESPACES = {"pp": PP, "rdfs": RDFS}
ONTOLOGY_PATH = DATA_DIR / "policy_ontology.ttl"
_SKIP_KEYS = {"type", "subClassOf", "label", "comment"}


def _local(uri: Any) -> str:
    return str(uri).split("#")[-1]


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _py(value: Any) -> Any:
    """Convert an RDF term to a plain Python value (numbers become floats)."""
    if isinstance(value, URIRef):
        return _local(value)
    py = value.toPython()
    if isinstance(py, bool):
        return py
    if isinstance(py, (int, Decimal)):
        return float(py)
    return py


class PolicyOntology:
    def __init__(self, path: Optional[Path] = None) -> None:
        self.graph = Graph()
        self.graph.parse(str(path or ONTOLOGY_PATH), format="turtle")
        rows = self._select("SELECT ?c WHERE { ?c rdfs:subClassOf+ pp:ExpenseCategory }")
        self._by_name: dict[str, URIRef] = {_norm(_local(r.c)): r.c for r in rows}

    def _select(self, query: str) -> list:
        return list(self.graph.query(query, initNs=NAMESPACES))

    # ---- discovery -------------------------------------------------------
    def categories(self) -> list[str]:
        """Leaf categories (the ones a claim can actually be filed under)."""
        rows = self._select(
            "SELECT ?c WHERE { ?c rdfs:subClassOf+ pp:ExpenseCategory ."
            " FILTER NOT EXISTS { ?x rdfs:subClassOf ?c } }"
        )
        return sorted(_local(r.c) for r in rows)

    def resolve(self, name: str) -> Optional[URIRef]:
        """Match 'Hotel', 'hotel', 'client dinner', 'ClientDinner' to a category."""
        return self._by_name.get(_norm(name))

    def category_descriptions(self) -> dict[str, str]:
        """One-line description per leaf category (rdfs:comment), used to guide claim extraction."""
        rows = self._select(
            "SELECT ?c ?d WHERE { ?c rdfs:subClassOf+ pp:ExpenseCategory . ?c rdfs:comment ?d ."
            " FILTER NOT EXISTS { ?x rdfs:subClassOf ?c } }"
        )
        return {_local(r.c): str(r.d) for r in rows}

    def all_clause_ids(self) -> set[str]:
        rows = self._select("SELECT DISTINCT ?id WHERE { ?s pp:sourceClause ?id }")
        return {str(r.id) for r in rows}

    # ---- facts -----------------------------------------------------------
    def _lineage(self, node: URIRef) -> list[URIRef]:
        chain = [node]
        parent = self.graph.value(node, RDFS.subClassOf)
        while parent is not None:
            chain.append(parent)
            parent = self.graph.value(parent, RDFS.subClassOf)
        return chain

    def facts_for(self, category: str) -> Optional[dict[str, Any]]:
        """Facts for a category. The nearest class wins; source clauses accumulate."""
        uri = self.resolve(category)
        if uri is None:
            return None
        facts: dict[str, Any] = {}
        clauses: set[str] = set()
        for node in self._lineage(uri):
            for row in self._select(f"SELECT ?p ?o WHERE {{ <{node}> ?p ?o }}"):
                key = _local(row.p)
                if key in _SKIP_KEYS:
                    continue
                value = _py(row.o)
                if key == "sourceClause":
                    clauses.add(value)
                elif key not in facts:
                    facts[key] = value
        facts["category"] = _local(uri)
        facts["sourceClause"] = sorted(clauses)
        return facts

    def tier1_cities(self) -> list[str]:
        rows = self._select("SELECT ?n WHERE { ?c a pp:Tier1City ; pp:cityName ?n }")
        return sorted(str(r.n) for r in rows)

    def is_tier1_city(self, city: str) -> bool:
        return city.strip().lower() in {c.lower() for c in self.tier1_cities()}

    def limit_for(self, category: str, city: Optional[str] = None) -> Optional[dict[str, Any]]:
        facts = self.facts_for(category)
        if facts is None:
            return None
        base = {"unit": facts.get("limitUnit"), "sourceClause": facts["sourceClause"]}
        if "limitTier1" in facts:
            if not city:
                return {**base, "amount": None, "needs_city": True}
            tier1 = self.is_tier1_city(city)
            amount = facts["limitTier1"] if tier1 else facts["limitOtherCities"]
            return {**base, "amount": amount, "city_tier": "tier1" if tier1 else "other"}
        if "limit" in facts:
            return {**base, "amount": facts["limit"]}
        return None

    def evaluate_amount(
        self, category: str, amount_per_unit: float, city: Optional[str] = None
    ) -> dict[str, Any]:
        """Compare an amount (per the category's limit unit, e.g. per night) with the policy."""
        facts = self.facts_for(category)
        if facts is None:
            return {"status": "unknown_category"}
        src = facts["sourceClause"]
        if facts.get("reimbursable") is False:
            return {"status": "not_reimbursable", "sourceClause": src}
        if facts.get("restricted"):
            return {"status": "restricted", "approver": facts.get("requiresApprovalFrom"),
                    "sourceClause": src}
        lim = self.limit_for(category, city)
        if lim is None:
            return {"status": "no_limit", "approver": facts.get("requiresApprovalFrom"),
                    "sourceClause": src}
        if lim.get("needs_city"):
            return {"status": "needs_city", "sourceClause": src}
        limit = lim["amount"]
        tolerance = facts.get("overLimitTolerance", 0.0)
        result = {"limit": limit, "unit": lim["unit"], "sourceClause": src}
        if amount_per_unit <= limit:
            return {**result, "status": "within_limit",
                    "approver": facts.get("requiresApprovalFrom")}
        if tolerance and amount_per_unit <= limit * (1 + tolerance):
            return {**result, "status": "over_limit_within_tolerance",
                    "approver": facts.get("approverAboveLimit")}
        return {**result, "status": "over_limit",
                "approver": facts.get("approverAboveTolerance") or facts.get("approverAboveLimit")}

    # ---- roles -----------------------------------------------------------
    def roles(self) -> list[dict[str, Any]]:
        rows = self._select(
            "SELECT ?role ?rank ?limit WHERE { ?role a pp:Role ; pp:approvalRank ?rank ."
            " OPTIONAL { ?role pp:approvalLimit ?limit } } ORDER BY ?rank"
        )
        return [
            {"role": _local(r.role), "rank": int(r["rank"].toPython()),
             "limit": float(r["limit"].toPython()) if r["limit"] is not None else None}
            for r in rows
        ]

    def approver_for_amount(self, amount: float, claimant_role: str = "Employee") -> Optional[str]:
        """Lowest role above the claimant whose limit covers the amount (GEN-001, GEN-003)."""
        roles = self.roles()
        claimant = next((r for r in roles if r["role"].lower() == claimant_role.lower()), None)
        claimant_rank = claimant["rank"] if claimant else 0
        for r in roles:
            if r["rank"] > claimant_rank and (r["limit"] is None or amount <= r["limit"]):
                return r["role"]
        return None
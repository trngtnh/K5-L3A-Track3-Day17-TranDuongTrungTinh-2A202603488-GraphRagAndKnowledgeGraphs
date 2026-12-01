"""Part 6 — GraphRAG: answer by walking the knowledge graph, not by ranking chunks.

    seeds     entities/symbols named in the question  +  pages BM25 likes best
    expand    breadth-first walk up to `hops`, skipping structural edges and hub nodes
    textualize  typed facts  "head -[REL]-> tail  (source; evidence)"  + best chunk per reached page

Global/community summaries (Edge et al., 2024) are a stretch goal; this is the *local* variant.

    python -m kb.graph_rag "Can I use the 3D view together with map mode?"
    python -m kb.graph_rag --related "map mode"
"""
from __future__ import annotations

import argparse
import json
import re
from collections import deque
from functools import lru_cache

import networkx as nx

from . import config, llm
from .flat_rag import generate
from .graph_build import canon, load
from .retriever import get_retriever, tokenize

SKIP_RELATIONS = {"IN_SECTION", "NEXT", "MEMBER_OF"}   # structural: they connect everything to everything
HUB_DEGREE = 40                                        # do not expand *through* nodes busier than this
MAX_FACTS = 40
MAX_PAGES = 6


@lru_cache(maxsize=1)
def graph():
    return load()


def _label(g, n: str) -> str:
    return g.nodes[n].get("label", n)


# --------------------------------------------------------------------------- seeds
def seeds(question: str, g=None, k_pages: int = 3) -> list[str]:
    """Return seed node ids for the question, most specific first, no duplicates:
      1. every Symbol / Entity node whose canonical label occurs in the question
         (match whole words; for single-word labels require length >= 4 to avoid noise),
      2. the pages of the top-`k_pages` BM25 chunks for the question ("page:<slug>").
    """
    g = g or graph()
    q_canon = canon(question)
    candidates: list[tuple[str, str]] = []
    for n, d in g.nodes(data=True):
        if d.get("type") in ("Page", "Section", "Object"):
            continue
        lbl = canon(d.get("label", ""))
        if not lbl:
            continue
        if " " not in lbl and len(lbl) < 4:
            continue
        candidates.append((n, lbl))
    candidates.sort(key=lambda item: (-len(item[1]), item[0]))

    matched: list[str] = []
    for n, lbl in candidates:
        pattern = rf"(?<![a-z0-9_.]){re.escape(lbl)}(?!(?:[a-z0-9_]|\.[a-z0-9_]))"
        if re.search(pattern, q_canon):
            matched.append(n)

    page_seeds: list[str] = []
    for c in get_retriever().search(question, k_pages * 3):
        pnode = f"page:{c['slug']}"
        if pnode in g and pnode not in page_seeds:
            page_seeds.append(pnode)
            if len(page_seeds) >= k_pages:
                break

    return list(dict.fromkeys(matched + page_seeds))


# --------------------------------------------------------------------------- expand
def expand(g, start: list[str], hops: int = 2) -> tuple[set[str], list[tuple]]:
    """Breadth-first walk from the seeds over edges in BOTH directions (g.out_edges and
    g.in_edges), up to `hops` steps. Ignore edges whose relation is in SKIP_RELATIONS.
    A node with total degree > HUB_DEGREE may be reached but is not expanded further
    (seeds are always expanded). Returns (visited nodes, list of traversed edges as
    (u, v, data) tuples, each edge once)."""
    valid_starts = [s for s in dict.fromkeys(start) if s in g]
    seed_set = set(valid_starts)
    visited = set(valid_starts)
    frontier = valid_starts
    seen_edges: set[tuple[str, str, int | str]] = set()
    edges: list[tuple] = []

    for _ in range(hops):
        next_frontier: list[str] = []
        for n in frontier:
            if n not in seed_set and g.degree(n) > HUB_DEGREE:
                continue
            incident = list(g.out_edges(n, keys=True, data=True)) + list(g.in_edges(n, keys=True, data=True))
            for u, v, k, d in incident:
                if d.get("relation") in SKIP_RELATIONS:
                    continue
                if (u, v, k) not in seen_edges:
                    seen_edges.add((u, v, k))
                    edges.append((u, v, d))
                other = v if u == n else u
                if other not in visited:
                    visited.add(other)
                    next_frontier.append(other)
        frontier = next_frontier
        if not frontier:
            break
    return visited, edges


# --------------------------------------------------------------------------- textualize
def _edge_score(d: dict, question_tokens: set[str], g, u, v) -> float:
    """Prefer semantic (llm) edges and edges whose endpoints share words with the question."""
    words = set(tokenize(_label(g, u) + " " + _label(g, v)))
    return {"llm": 3.0, "derived": 1.0}.get(d.get("layer"), 0.5) + len(words & question_tokens)


def textualize(g, question: str, nodes: set[str], edges: list[tuple]) -> tuple[str, list[str]]:
    """Turn the subgraph into LLM context. Returns (context text, page slugs used).

    * Facts: keep llm-layer and RELATED/LINKS_TO/MENTIONS edges, rank them with _edge_score,
      keep the top MAX_FACTS, one line each:
          Chart.layout -[REQUIRES]-> chart.load   [graph-nexus-api-chart-layout] "evidence..."
      (llm edges carry an evidence quote; other edges just the source slug).
    * Passages: for the reached pages (page:<slug> nodes), rank them by how many kept facts
      cite them, keep MAX_PAGES, and add the best BM25 chunk *from that page* for the question.
      Format passages as "[slug] text" so generate() can cite them.
    """
    q_tokens = set(tokenize(question))
    kept = [
        (u, v, d) for u, v, d in edges
        if d.get("layer") == "llm" or d.get("relation") in {"RELATED", "LINKS_TO", "MENTIONS"}
    ]
    kept.sort(key=lambda e: _edge_score(e[2], q_tokens, g, e[0], e[1]), reverse=True)
    kept = kept[:MAX_FACTS]

    fact_lines: list[str] = []
    cite_counts: dict[str, int] = {n[5:]: 0 for n in nodes if n.startswith("page:")}
    for u, v, d in kept:
        src = d.get("source", "")
        if d.get("layer") == "llm" and d.get("evidence"):
            fact_lines.append(f"{_label(g, u)} -[{d['relation']}]-> {_label(g, v)}   [{src}] \"{d['evidence']}\"")
        else:
            fact_lines.append(f"{_label(g, u)} -[{d['relation']}]-> {_label(g, v)}   [{src}]")
        touched = set()
        if src and f"page:{src}" in nodes:
            touched.add(src)
        elif d.get("relation") == "RELATED":
            if u.startswith("page:") and u in nodes:
                touched.add(u[5:])
            if v.startswith("page:") and v in nodes:
                touched.add(v[5:])
        for slug in touched:
            cite_counts[slug] = cite_counts.get(slug, 0) + 1

    retriever = get_retriever()
    chunk_scores = retriever.bm25.scores(tokenize(question))
    best_chunk_for: dict[str, tuple[float, dict]] = {}
    for idx, ch in enumerate(retriever.chunks):
        slug = ch["slug"]
        if slug not in cite_counts:
            continue
        sc = chunk_scores[idx]
        if slug not in best_chunk_for or sc > best_chunk_for[slug][0]:
            best_chunk_for[slug] = (sc, ch)

    ranked_pages = sorted(
        cite_counts,
        key=lambda slug: (-cite_counts[slug], -best_chunk_for.get(slug, (-1.0, {}))[0], slug),
    )[:MAX_PAGES]

    passages = [
        f"[{best_chunk_for[slug][1]['slug']}] {best_chunk_for[slug][1]['text']}"
        for slug in ranked_pages
        if slug in best_chunk_for
    ]
    parts = []
    if fact_lines:
        parts.append("Facts:\n" + "\n".join(fact_lines))
    if passages:
        parts.append("Passages:\n" + "\n\n".join(passages))
    return "\n\n".join(parts), ranked_pages


# --------------------------------------------------------------------------- answer
def answer(question: str, hops: int = 2, hybrid: bool = False) -> dict:
    """GraphRAG answer. hybrid=True also appends the flat-RAG top-4 chunks (graph + text)."""
    g = graph()
    start = seeds(question, g)
    nodes, edges = expand(g, start, hops)
    context, pages = textualize(g, question, nodes, edges)
    if hybrid:
        extra = [c for c in get_retriever().search(question, 4) if c["slug"] not in pages]
        context += "\n\n" + "\n\n".join(f"[{c['slug']}] {c['text']}" for c in extra)
        pages += list(dict.fromkeys(c["slug"] for c in extra))
    return {"answer": generate(question, context), "pages": pages, "seeds": start[:10],
            "subgraph": {"nodes": len(nodes), "edges": len(edges)},
            "context_tokens": llm.approx_tokens(context)}


def related(entity: str, g=None) -> list[str]:
    """Every semantic (llm-layer) edge touching an entity, for exploration in class."""
    g = g or graph()
    key = canon(entity)
    nodes = [n for n, d in g.nodes(data=True) if canon(d.get("label", "")) == key]
    out = []
    for n in nodes:
        for u, v, d in list(g.out_edges(n, data=True)) + list(g.in_edges(n, data=True)):
            if d.get("layer") == "llm":
                out.append(f"{_label(g, u)} -[{d['relation']}]-> {_label(g, v)}  [{d['source']}]")
    return sorted(set(out))


# ---------------------------------------------------- stretch: global summaries (Louvain)
COMMUNITY_FILE = config.OUT / "community_summaries.json"
_COMM_SYSTEM = """Summarize one knowledge-graph community from the Graph Nexus SDK documentation.
Keep exact API names, options, defaults, limitations, and preserve source page slugs in [slug] format.
Write a concise 4-6 bullet summary of the main concepts, capabilities, and rules in this community."""
_MAP_SYSTEM = """Extract ONLY facts from this community summary that help answer the question.
Keep source citations in [slug] brackets exactly as written.
If the community summary contains nothing relevant to the question, reply exactly: NONE"""


def build_community_summaries(g=None, force: bool = False) -> list[dict]:
    """Bonus (Microsoft GraphRAG Global Search): cluster non-structural edges via Louvain
    and summarize each community, caching results in out/community_summaries.json."""
    if COMMUNITY_FILE.exists() and not force:
        return json.loads(COMMUNITY_FILE.read_text(encoding="utf-8"))
    g = g or graph()
    ug = nx.Graph()
    for u, v, d in g.edges(data=True):
        if d.get("relation") not in SKIP_RELATIONS:
            w = float(d.get("weight", 1.0))
            if ug.has_edge(u, v):
                ug[u][v]["weight"] += w
            else:
                ug.add_edge(u, v, weight=w)
    comms = sorted(nx.community.louvain_communities(ug, seed=42), key=len, reverse=True)

    jobs: list[tuple[int, list[str], str]] = []
    for cid, cnodes in enumerate(comms):
        pages = sorted(n[5:] for n in cnodes if n.startswith("page:"))
        lines: list[str] = []
        for u, v, d in g.edges(data=True):
            if u in cnodes and v in cnodes and d.get("layer") == "llm":
                src = d.get("source", "")
                lines.append(f"- {_label(g, u)} -[{d['relation']}]-> {_label(g, v)} [{src}] \"{d.get('evidence', '')}\"")
        if not lines:
            for u, v, d in g.edges(data=True):
                if u in cnodes and v in cnodes and d.get("relation") in {"MENTIONS", "LINKS_TO"}:
                    lines.append(f"- {_label(g, u)} -[{d['relation']}]-> {_label(g, v)} [{d.get('source', '')}]")
        if lines:
            jobs.append((cid, pages, "\n".join(lines[:60])))

    def _summarize(job):
        cid, pages, body = job
        prompt = f"Community {cid} pages: {', '.join(pages[:15])}\n\nFacts:\n{body}"
        text = llm.chat(prompt, system=_COMM_SYSTEM, tier="fast", max_tokens=500).strip()
        return {"id": cid, "size": len(comms[cid]), "pages": pages, "summary": text}

    summaries = llm.pmap(_summarize, jobs)
    COMMUNITY_FILE.write_text(json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8")
    return summaries


def global_answer(question: str) -> dict:
    """Global Search (Map-Reduce) over Louvain community summaries for corpus-wide / aggregation queries."""
    summaries = build_community_summaries()

    def _map(comm):
        prompt = f"Question: {question}\n\nCommunity {comm['id']} summary:\n{comm['summary']}"
        res = llm.chat(prompt, system=_MAP_SYSTEM, tier="fast", max_tokens=300).strip()
        return None if res.upper() == "NONE" else (comm, res)

    mapped = [m for m in llm.pmap(_map, summaries) if m is not None]
    if not mapped:
        context = "\n\n".join(f"Community {c['id']}: {c['summary']}" for c in summaries[:5])
        pages = list(dict.fromkeys(s for c in summaries[:5] for s in c["pages"]))[:MAX_PAGES]
    else:
        context = "\n\n".join(f"Community {c['id']}:\n{txt}" for c, txt in mapped)
        cited = re.findall(r"\[([a-z0-9][a-z0-9-]*)\]", context)
        known = {s for c, _ in mapped for s in c["pages"]}
        pages = list(dict.fromkeys(s for s in cited if s in known))
    return {"answer": generate(question, context), "pages": pages,
            "communities_used": len(mapped), "context_tokens": llm.approx_tokens(context)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*")
    ap.add_argument("--related")
    ap.add_argument("--hybrid", action="store_true")
    ap.add_argument("--global", dest="global_search", action="store_true", help="stretch: Louvain global search")
    args = ap.parse_args()
    if args.related:
        print("\n".join(related(args.related)) or "(no semantic edges: did you build with the LLM layer?)")
    elif args.global_search:
        q = " ".join(args.question) or "Which of the centrality measures documented by Nexus take link direction into account, and which one ignores it?"
        out = global_answer(q)
        print(out["answer"], "\n\npages:", ", ".join(out["pages"]))
        print("communities_used:", out["communities_used"], "| context_tokens:", out["context_tokens"])
    else:
        q = " ".join(args.question) or "Can I use the 3D view together with map mode?"
        out = answer(q, hybrid=args.hybrid)
        print(out["answer"], "\n\npages:", ", ".join(out["pages"]))
        print("seeds:", out["seeds"], "| subgraph:", out["subgraph"])

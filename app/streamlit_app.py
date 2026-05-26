"""HR Resume Chatbot — Hybrid RAG with 3 search modes."""

import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import streamlit as st
import logging
from datetime import datetime

from src.retrieval.langchain_rag import HybridRAGRetriever
from src.ingestion.graph_ingestor import GraphIngestor
from src.ingestion.langgraph_workflow import IngestionWorkflow
from config.settings import get_settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
#  Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="HR Resume Chatbot",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .main-header{font-size:2.2rem;font-weight:700;color:#1f77b4;text-align:center;margin-bottom:.3rem}
    .sub-header{font-size:1rem;color:#666;text-align:center;margin-bottom:1.5rem}
    .mode-vector  {border-left:4px solid #1f77b4;padding:8px 12px;background:#f0f7ff;border-radius:4px;margin:4px 0}
    .mode-graph   {border-left:4px solid #2ca02c;padding:8px 12px;background:#f0fff4;border-radius:4px;margin:4px 0}
    .mode-hybrid  {border-left:4px solid #9467bd;padding:8px 12px;background:#faf0ff;border-radius:4px;margin:4px 0}
    .source-tag   {font-size:.75rem;font-weight:600;padding:2px 8px;border-radius:10px;display:inline-block;margin-bottom:6px}
    .tag-vector   {background:#cfe2ff;color:#0a58ca}
    .tag-graph    {background:#d1e7dd;color:#146c43}
    .tag-hybrid   {background:#e8d5ff;color:#6f42c1}
    .chunk-card   {background:#f8f9fa;border:1px solid #dee2e6;border-radius:6px;padding:10px;margin:4px 0;font-size:.85rem}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
#  Constants
# ─────────────────────────────────────────────────────────────────────────────
MODES = {
    "🔵 Vector Search":   "vector",
    "🟢 Knowledge Graph": "graph",
    "🟣 Hybrid (Both)":   "hybrid",
}

MODE_DESCRIPTIONS = {
    "vector": "Semantic similarity search over resume text chunks.",
    "graph":  "Structured entity lookup (skills, companies, universities).",
    "hybrid": "Vector + Graph combined — most comprehensive answers.",
}

MODE_EXAMPLES = {
    "vector": [
        "Find candidates with cloud computing experience",
        "Who has worked on machine learning projects?",
        "Show me developers with microservices background",
        "Find someone with NLP and transformer experience",
    ],
    "graph": [
        "Who knows Python?",
        "Candidates who worked at NPCI",
        "Find people with React skills",
        "Who studied at VIT?",
    ],
    "hybrid": [
        "Senior ML engineers with TensorFlow and 4+ years",
        "Find Python developers who have worked at product companies",
        "Who has both cloud and data engineering skills?",
        "Candidates with a Master's degree and 3+ years experience",
    ],
}

SECTION_ICONS = {
    "overview":        "🧑",
    "work_experience": "💼",
    "education":       "🎓",
    "skills":          "🛠",
    "projects":        "🚀",
    "certifications":  "📜",
    "summary":         "📋",
    "awards":          "🏆",
    "other":           "📄",
}

# ─────────────────────────────────────────────────────────────────────────────
#  Cached initialisation
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource
def load_system():
    try:
        settings = get_settings()
        retriever = HybridRAGRetriever()
        graph_store = GraphIngestor()
        workflow = IngestionWorkflow()
        return {"retriever": retriever, "graph_store": graph_store,
                "settings": settings, "workflow": workflow}
    except Exception as e:
        logger.error(f"Startup error: {e}", exc_info=True)
        st.error(f"Failed to start: {e}")
        return None

# ─────────────────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    st.markdown('<div class="main-header">💼 HR Resume Chatbot</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Hybrid RAG — Vector DB · Knowledge Graph · Combined</div>', unsafe_allow_html=True)

    system = load_system()
    if system is None:
        st.stop()

    retriever   = system["retriever"]
    graph_store = system["graph_store"]
    settings    = system["settings"]
    workflow    = system["workflow"]

    # ── Tabs ─────────────────────────────────────────────────────────────────
    tab_chat, tab_ingest, tab_graph = st.tabs(["💬 Chat", "📥 Ingest Resumes", "🕸️ Graph Explorer"])
    with st.sidebar:
        st.header("🔍 Search Mode")

        mode_label = st.radio(
            "Choose how to search:",
            options=list(MODES.keys()),
            index=2,                     # default: Hybrid
            key="search_mode",
        )
        mode = MODES[mode_label]

        # Mode description box
        mode_class = f"mode-{mode}"
        st.markdown(
            f'<div class="{mode_class}">{MODE_DESCRIPTIONS[mode]}</div>',
            unsafe_allow_html=True,
        )

        st.divider()

        # ── System stats ─────────────────────────────────────────────────────
        st.header("📊 Index Stats")
        try:
            chunk_count = retriever.vector_store._collection.count()
            graph_stats = graph_store.get_stats()
            nodes = graph_stats.get("nodes", {})
            edges = graph_stats.get("edges", {})

            col1, col2 = st.columns(2)
            col1.metric("Chunks",     chunk_count)
            col1.metric("Candidates", nodes.get("Candidate", 0))
            col2.metric("Skills",     nodes.get("Skill", 0))
            col2.metric("Companies",  nodes.get("Company", 0))

            with st.expander("Full graph stats"):
                st.write("**Nodes**")
                for k, v in nodes.items():
                    st.write(f"  {k}: {v}")
                st.write("**Edges**")
                for k, v in edges.items():
                    st.write(f"  {k}: {v}")
        except Exception as e:
            st.warning("Stats unavailable")
            logger.error(e)

        st.divider()

        # ── Example queries ───────────────────────────────────────────────────
        st.header("💡 Example Queries")
        for ex in MODE_EXAMPLES[mode]:
            if st.button(ex, key=f"ex_{ex[:20]}", use_container_width=True):
                st.session_state["prefill"] = ex

        st.divider()

        # ── Controls ─────────────────────────────────────────────────────────
        st.header("⚙️ Settings")
        show_sources = st.toggle("Show retrieved sources", value=True)
        debug_mode   = st.toggle("Debug mode", value=False)

        st.caption(f"LLM: {settings.llm_provider} / {settings.model_name}")
        st.caption(f"Embeddings: {settings.embedding_model.split('/')[-1]} (1024d)")

        st.divider()

        if st.button("🗑️ Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    with tab_chat:
        # ── Chat area ──────────────────────────────────────────────────────────
        if "messages" not in st.session_state:
            st.session_state.messages = []

        # Render history
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant" and show_sources and msg.get("meta"):
                    _render_sources(msg["meta"])

        # Pre-fill from example button click
        prefill = st.session_state.pop("prefill", "")

        prompt = st.chat_input("Ask about candidates…") or prefill
        if prompt:
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                tag_class = f"tag-{mode}"
                tag_label = {"vector": "Vector DB", "graph": "Knowledge Graph", "hybrid": "Hybrid"}[mode]
                st.markdown(f'<span class="source-tag {tag_class}">⬡ {tag_label}</span>', unsafe_allow_html=True)

                with st.spinner("Searching…"):
                    try:
                        t0 = datetime.now()

                        if mode == "vector":
                            result = retriever.query_vector(prompt)
                        elif mode == "graph":
                            result = retriever.query_graph(prompt)
                        else:
                            result = retriever.query_hybrid(prompt)

                        duration = (datetime.now() - t0).total_seconds()
                        result["duration"] = duration

                        st.markdown(result["answer"])

                        if show_sources:
                            _render_sources(result)

                        if debug_mode:
                            with st.expander("🔧 Debug"):
                                st.json({k: v for k, v in result.items() if k != "answer"})

                        st.caption(f"⏱ {duration:.1f}s")

                    except Exception as e:
                        st.error(f"Error: {e}")
                        logger.error(e, exc_info=True)
                        result = {"answer": str(e)}

            st.session_state.messages.append({
                "role": "assistant",
                "content": result.get("answer", ""),
                "meta": result,
            })

    # ── Ingest tab ────────────────────────────────────────────────────────────
    with tab_ingest:
        _render_ingest_tab(workflow, retriever, graph_store)

    # ── Graph explorer tab ────────────────────────────────────────────────────
    with tab_graph:
        _render_graph_tab(graph_store)


def _render_ingest_tab(workflow, retriever, graph_store):
    """Render the resume upload and ingestion UI with real-time step logging."""
    import hashlib
    import logging as _logging

    st.subheader("Upload Resumes")
    st.caption(
        "Upload one or more PDF resumes. If a resume was previously uploaded, "
        "it will be **replaced** automatically — no duplicates."
    )

    uploaded_files = st.file_uploader(
        "Drop PDF files here",
        type=["pdf"],
        accept_multiple_files=True,
        key="resume_uploader",
    )

    if uploaded_files:
        st.write(f"**{len(uploaded_files)} file(s) selected:**")
        for f in uploaded_files:
            file_id = hashlib.md5(f.read()).hexdigest()[:8]
            f.seek(0)
            st.markdown(f"- `{f.name}` &nbsp; <small style='color:#888'>hash `{file_id}…`</small>",
                        unsafe_allow_html=True)

        if st.button("🚀 Ingest Selected Resumes", type="primary", use_container_width=True):

            overall_progress = st.progress(0, text="Starting…")

            for i, uploaded_file in enumerate(uploaded_files):
                overall_progress.progress(
                    i / len(uploaded_files),
                    text=f"Processing {i+1}/{len(uploaded_files)}: {uploaded_file.name}",
                )

                with st.status(
                    f"📄 {uploaded_file.name}", expanded=True
                ) as file_status:

                    # ── Real-time log capture ─────────────────────────────────
                    log_area   = st.empty()
                    log_lines  = []

                    class _UILogHandler(_logging.Handler):
                        def emit(self, record):
                            lvl  = record.levelname
                            # format() includes exception traceback if exc_info=True
                            msg  = self.format(record)
                            icon = {"INFO": "ℹ️", "WARNING": "⚠️",
                                    "ERROR": "❌", "DEBUG": "🔍"}.get(lvl, "•")
                            log_lines.append(f"{icon} {msg}")
                            # log_area can only be updated from the main Streamlit
                            # thread — worker threads (ThreadPoolExecutor) will raise
                            # NoSessionContext, so we swallow that silently.
                            try:
                                log_area.code("\n".join(log_lines[-40:]), language=None)
                            except Exception:
                                pass

                    handler = _UILogHandler(level=_logging.DEBUG)
                    handler.setFormatter(_logging.Formatter(
                        "%(name)s | %(message)s"
                    ))
                    _logging.getLogger().addHandler(handler)

                    try:
                        pdf_bytes = uploaded_file.read()
                        candidate = workflow.ingest_pdf_bytes(
                            pdf_bytes, uploaded_file.name
                        )

                        # ── Summary card on success ───────────────────────────
                        log_area.empty()
                        exp_str = (f"{candidate.total_years_experience:.1f}y"
                                   if candidate.total_years_experience else "?")
                        file_status.update(
                            label=(f"✅ {uploaded_file.name} — "
                                   f"**{candidate.name}** · {exp_str} exp"),
                            state="complete",
                        )
                        col1, col2, col3 = st.columns(3)
                        col1.metric("Skills",        len(candidate.skills))
                        col2.metric("Work entries",  len(candidate.work_experience))
                        col3.metric("Education",     len(candidate.education))

                        # Show full logs in expander
                        if log_lines:
                            with st.expander("📋 Full ingestion log", expanded=False):
                                st.code("\n".join(log_lines), language=None)

                    except Exception as e:
                        file_status.update(
                            label=f"❌ {uploaded_file.name} — failed",
                            state="error",
                        )
                        st.error(f"**Error:** {e}")
                        logger.error(f"Ingest failed for {uploaded_file.name}: {e}",
                                     exc_info=True)
                        # Show whatever logs we captured
                        if log_lines:
                            with st.expander("📋 Log (partial)", expanded=True):
                                st.code("\n".join(log_lines), language=None)

                    finally:
                        _logging.getLogger().removeHandler(handler)

            overall_progress.progress(1.0, text="All files processed!")

            # Refresh cached system stats
            st.cache_resource.clear()
            st.success("Done! Switch to the **💬 Chat** tab to query the updated index.")

    st.divider()

    # ── Current index contents ─────────────────────────────────────────────────
    st.subheader("Current Index")
    try:
        col1, col2, col3, col4 = st.columns(4)
        chunk_count = retriever.vector_store._collection.count()
        stats = graph_store.get_stats()
        nodes = stats.get("nodes", {})
        edges = stats.get("edges", {})
        col1.metric("Chunks (Vector)",  chunk_count)
        col2.metric("Candidates",        nodes.get("Candidate", 0))
        col3.metric("Skill Nodes",       nodes.get("Skill", 0))
        col4.metric("Company Nodes",     nodes.get("Company", 0))

        with st.expander("Full graph breakdown"):
            c1, c2 = st.columns(2)
            with c1:
                st.write("**Node counts**")
                for k, v in nodes.items():
                    st.write(f"  {k}: {v}")
            with c2:
                st.write("**Edge counts**")
                for k, v in edges.items():
                    st.write(f"  {k}: {v}")

        candidates = graph_store.find_nodes("Candidate")
        if candidates:
            st.write("**Ingested candidates:**")
            for c in candidates:
                name    = c.get("name", "Unknown")
                exp     = c.get("total_years_experience")
                curr    = c.get("current_company", "")
                loc     = c.get("location", "")
                exp_str = f"{exp:.1f}y" if exp else "—"
                st.markdown(
                    f"- **{name}** · {exp_str} experience"
                    f"{f' · at {curr}' if curr else ''}"
                    f"{f' · {loc}' if loc else ''}"
                )
        else:
            st.info("No candidates ingested yet. Upload resumes above.")
    except Exception as e:
        st.warning(f"Could not load index info: {e}")


def _render_sources(result: dict):
    """Render the source evidence panel below an answer."""
    mode = result.get("source", "")
    docs = result.get("retrieved_docs", [])
    graph_ctx = result.get("graph_context")

    with st.expander("📎 Sources used", expanded=False):
        if docs and mode in ("vector", "hybrid"):
            st.markdown("**Vector Store — retrieved chunks:**")
            for d in docs:
                icon  = SECTION_ICONS.get(d.get("section", ""), "📄")
                score = d.get("score")
                score_str = f" · score {score:.3f}" if score is not None else ""
                snippet = d.get("snippet", "")
                ellipsis = "…" if len(snippet) >= 180 else ""
                st.markdown(
                    f'<div class="chunk-card">'
                    f'{icon} <b>{d.get("candidate","?")}</b> · '
                    f'<i>{d.get("section","")}</i>'
                    f'<span style="color:#888;font-size:.8rem">{score_str}</span><br>'
                    f'<small>{snippet[:180]}{ellipsis}</small>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

        if graph_ctx and mode in ("graph", "hybrid"):
            st.markdown("**Knowledge Graph — entity context:**")
            st.code(graph_ctx[:800], language=None)


def _render_graph_tab(graph_store):
    """Interactive pyvis knowledge graph explorer."""
    import streamlit.components.v1 as components
    from pyvis.network import Network

    graph = graph_store.graph

    st.subheader("Knowledge Graph Explorer")
    st.caption("Drag nodes to rearrange · Scroll to zoom · Hover for details · Click to pin/unpin")

    # ── Node type colours & sizes ─────────────────────────────────────────────
    NODE_COLORS = {
        "Candidate":     "#4e9af1",
        "Skill":         "#ff9f40",
        "Domain":        "#2ecc71",
        "Company":       "#e74c3c",
        "University":    "#9b59b6",
        "Certification": "#f39c12",
        "Language":      "#1abc9c",
    }
    NODE_SIZES = {
        "Candidate":     32,
        "Domain":        24,
        "Company":       20,
        "University":    20,
        "Certification": 16,
        "Skill":         11,
        "Language":      11,
    }
    EDGE_COLORS = {
        "HAS_SKILL":       "#ff9f40",
        "WORKED_AT":       "#e74c3c",
        "STUDIED_AT":      "#9b59b6",
        "EARNED":          "#f39c12",
        "SPEAKS":          "#1abc9c",
        "WORKS_IN_DOMAIN": "#2ecc71",
    }

    # ── Sidebar-style controls (3 columns) ────────────────────────────────────
    col_a, col_b, col_c = st.columns([3, 3, 2])

    candidate_nodes = [
        (nid, data.get("name", nid))
        for nid, data in graph.nodes(data=True)
        if data.get("label") == "Candidate"
    ]
    candidate_names = [name for _, name in candidate_nodes]
    candidate_map   = {name: nid for nid, name in candidate_nodes}

    with col_a:
        selected_candidates = st.multiselect(
            "Candidates (empty = all)",
            options=candidate_names,
            default=[],
            key="graph_candidate_filter",
        )
    with col_b:
        show_types = st.multiselect(
            "Node types to include",
            options=["Skill", "Domain", "Company", "University", "Certification", "Language"],
            default=["Skill", "Domain", "Company"],
            key="graph_node_types",
        )
    with col_c:
        max_skills = st.slider("Max skills / candidate", 5, 60, 20, key="graph_max_skills")
        physics    = st.toggle("Physics simulation", value=True, key="graph_physics")

    # ── Build pyvis network ───────────────────────────────────────────────────
    focus_ids = (
        {candidate_map[n] for n in selected_candidates}
        if selected_candidates
        else {nid for nid, d in graph.nodes(data=True) if d.get("label") == "Candidate"}
    )

    net = Network(
        height="680px",
        width="100%",
        bgcolor="#0e1117",
        font_color="#e0e0e0",
        directed=True,
    )
    net.barnes_hut(gravity=-8000, central_gravity=0.3, spring_length=160, spring_strength=0.04)
    if not physics:
        net.toggle_physics(False)

    added_nodes: set = set()

    def _add_node(nid: str, data: dict):
        if nid in added_nodes:
            return
        ltype  = data.get("label", "Unknown")
        color  = NODE_COLORS.get(ltype, "#888888")
        size   = NODE_SIZES.get(ltype, 12)
        name   = data.get("name", nid.split("::")[-1])
        label  = (name[:22] + "…") if len(name) > 22 else name

        # Build hover tooltip
        if ltype == "Candidate":
            exp = data.get("total_years_experience")
            exp_str = f"{exp:.1f}y" if exp else "?"
            tip = (
                f"<b>{name}</b><br>"
                f"Experience: {exp_str}<br>"
                f"Role: {data.get('current_role', '?')}<br>"
                f"Company: {data.get('current_company', '?')}<br>"
                f"Location: {data.get('location', '?')}"
            )
        else:
            tip = f"<b>{ltype}</b>: {name}"

        net.add_node(
            nid,
            label=label,
            title=tip,
            color=color,
            size=size,
            font={"size": 13 if ltype == "Candidate" else 10,
                  "bold": ltype == "Candidate"},
            borderWidth=2 if ltype == "Candidate" else 1,
        )
        added_nodes.add(nid)

    # Add all candidate nodes first
    for cid in focus_ids:
        _add_node(cid, dict(graph.nodes.get(cid, {})))

    # Add edges and connected nodes
    skill_counts: dict = {cid: 0 for cid in focus_ids}

    for cid in focus_ids:
        for _, v, ed in graph.out_edges(cid, data=True):
            etype       = ed.get("type", "")
            target_data = dict(graph.nodes.get(v, {}))
            target_ltype = target_data.get("label", "")

            # Skip node types the user doesn't want
            if target_ltype not in (["Candidate"] + show_types):
                continue

            # Enforce max skills cap
            if etype == "HAS_SKILL":
                if skill_counts[cid] >= max_skills:
                    continue
                skill_counts[cid] += 1

            _add_node(v, target_data)

            # Edge tooltip
            if etype == "WORKED_AT":
                role   = ed.get("role", "")
                cur    = " (current)" if ed.get("is_current") else ""
                sen    = ed.get("seniority", "")
                e_tip  = f"{role}{cur}" + (f" · {sen}" if sen else "")
            elif etype == "HAS_SKILL":
                prof  = ed.get("proficiency", "")
                e_tip = prof if prof else "HAS SKILL"
            else:
                e_tip = etype.replace("_", " ").title()

            net.add_edge(
                cid, v,
                title=e_tip,
                color=EDGE_COLORS.get(etype, "#888888"),
                arrows="to",
                width=2.5 if etype in ("WORKS_IN_DOMAIN", "WORKED_AT") else 1,
                smooth={"type": "curvedCW", "roundness": 0.2},
            )

    # Render the pyvis graph as an HTML component
    html = net.generate_html()
    components.html(html, height=700, scrolling=False)

    # ── Legend ────────────────────────────────────────────────────────────────
    st.markdown("**Legend**")
    leg_cols = st.columns(len(NODE_COLORS))
    for col, (ltype, color) in zip(leg_cols, NODE_COLORS.items()):
        col.markdown(
            f'<div style="display:flex;align-items:center;gap:5px;margin-top:4px">'
            f'<div style="width:13px;height:13px;border-radius:50%;'
            f'background:{color};flex-shrink:0"></div>'
            f'<span style="font-size:.78rem">{ltype}</span></div>',
            unsafe_allow_html=True,
        )

    # ── Summary stats ─────────────────────────────────────────────────────────
    st.divider()
    st.markdown("**Graph statistics**")
    stats = graph_store.get_stats()
    sc1, sc2 = st.columns(2)
    with sc1:
        st.write("**Nodes**")
        for k, v in stats.get("nodes", {}).items():
            st.write(f"  {k}: {v}")
    with sc2:
        st.write("**Edges**")
        for k, v in stats.get("edges", {}).items():
            st.write(f"  {k}: {v}")


if __name__ == "__main__":
    main()

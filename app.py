"""
app.py — LLM Hallucination Detector (100% Local, No API)
Run with: streamlit run app.py
"""

import streamlit as st
import plotly.graph_objects as go
from modules.claim_decomposer import decompose_claims
from modules.evidence_retriever import EvidenceRetriever
from modules.nli_engine import NLIEngine
from modules.scorer import compute_score, format_report

st.set_page_config(
    page_title="LLM Hallucination Detector",
    page_icon="🔍",
    layout="wide"
)

st.markdown("""
<style>
    .main-header { font-size: 2rem; font-weight: 700; margin-bottom: 0.2rem; }
    .sub-header  { color: #888; font-size: 0.95rem; margin-bottom: 1.5rem; }

    .verdict-SUPPORTED    { background:#E1F5EE; color:#0F6E56; padding:4px 12px; border-radius:20px; font-size:12px; font-weight:600; }
    .verdict-CONTRADICTED { background:#FCEBEB; color:#A32D2D; padding:4px 12px; border-radius:20px; font-size:12px; font-weight:600; }
    .verdict-UNVERIFIABLE { background:#FAEEDA; color:#854F0B; padding:4px 12px; border-radius:20px; font-size:12px; font-weight:600; }

    .claim-card  { border:1px solid #e8e8e8; border-radius:10px; padding:14px 16px; margin-bottom:12px; background:#fafafa; }
    .evidence-snippet { background:#f0f2f6; border-radius:6px; padding:10px 12px; font-size:12px; color:#555; margin-top:8px; font-family:monospace; line-height:1.5; }
    .tag-local { background:#E6F1FB; color:#185FA5; padding:2px 8px; border-radius:4px; font-size:11px; font-weight:600; }
    .tag-nli   { background:#EEEDFE; color:#3C3489; padding:2px 8px; border-radius:4px; font-size:11px; font-weight:600; }

    div[data-testid="stExpander"] { border:1px solid #e8e8e8; border-radius:8px; }
</style>
""", unsafe_allow_html=True)


# ── Cache heavy models so they load once per session ──────────────────────────

@st.cache_resource(show_spinner="Building knowledge base index (first run only)...")
def load_retriever():
    return EvidenceRetriever()

@st.cache_resource(show_spinner="Loading NLI model (~180MB, cached after first download)...")
def load_nli():
    return NLIEngine()


# ── Helpers ───────────────────────────────────────────────────────────────────

EXAMPLES = {
    "Einstein biography": {
        "q": "Tell me about Albert Einstein",
        "a": ("Albert Einstein was born on March 14, 1879, in Ulm, Germany. "
              "He developed the theory of relativity and won the Nobel Prize in Physics in 1921 "
              "for his discovery of the photoelectric effect. "
              "He emigrated to the United States in 1933 and worked at Princeton University "
              "until his death in 1955. He also invented the atomic bomb.")
    },
    "Apollo 11": {
        "q": "What are some facts about the Apollo 11 moon landing?",
        "a": ("Apollo 11 landed on the moon on July 20, 1969. "
              "Neil Armstrong was the first human to walk on the moon, followed by Buzz Aldrin. "
              "Michael Collins piloted the command module in lunar orbit. "
              "The mission launched from Kennedy Space Center in Florida. "
              "Armstrong's first words were 'That's one small step for a man, one giant leap for mankind.' "
              "The mission lasted 8 days total.")
    },
    "Python language": {
        "q": "Tell me about the Python programming language",
        "a": ("Python was created by Guido van Rossum and first released in 1991. "
              "It was named after the comedy group Monty Python. "
              "Python is an interpreted, high-level programming language known for its readability. "
              "Python 3 was released in 2008 and is not backward compatible with Python 2. "
              "Python is currently the most popular programming language.")
    }
}

VERDICT_ICON = {"SUPPORTED": "✅", "CONTRADICTED": "❌", "UNVERIFIABLE": "⚠️"}
RISK_COLOR   = {"Clean": "#1D9E75", "Low Risk": "#1D9E75",
                "Moderate Risk": "#EF9F27", "High Risk": "#E24B4A"}


def make_gauge(score: int, risk: str) -> go.Figure:
    color = RISK_COLOR.get(risk, "#888")
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        number={"suffix": "%", "font": {"size": 30, "color": color}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#ccc"},
            "bar": {"color": color, "thickness": 0.25},
            "bgcolor": "white",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 20],  "color": "#E1F5EE"},
                {"range": [20, 50], "color": "#FAEEDA"},
                {"range": [50, 100],"color": "#FCEBEB"},
            ],
        },
        title={"text": "Hallucination Score", "font": {"size": 14, "color": "#888"}}
    ))
    fig.update_layout(height=220, margin=dict(l=20, r=20, t=30, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig


def make_bar_chart(supported: int, contradicted: int, unverifiable: int) -> go.Figure:
    fig = go.Figure(go.Bar(
        x=["Supported", "Contradicted", "Unverifiable"],
        y=[supported, contradicted, unverifiable],
        marker_color=["#1D9E75", "#E24B4A", "#EF9F27"],
        text=[supported, contradicted, unverifiable],
        textposition="outside"
    ))
    fig.update_layout(
        height=220, margin=dict(l=10, r=10, t=10, b=30),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        yaxis=dict(showgrid=False, visible=False),
        xaxis=dict(showgrid=False),
        showlegend=False
    )
    return fig


# ── UI ────────────────────────────────────────────────────────────────────────

def main():
    st.markdown('<div class="main-header">🔍 LLM Hallucination Detector</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">'
        '<span class="tag-local">100% Local</span>&nbsp;&nbsp;'
        '<span class="tag-nli">NLI · DeBERTa</span>&nbsp;&nbsp;'
        'No API keys · No internet required after setup'
        '</div>',
        unsafe_allow_html=True
    )

    # ── Examples ──
    st.markdown("**Try an example:**")
    ex_cols = st.columns(len(EXAMPLES))
    for col, (label, data) in zip(ex_cols, EXAMPLES.items()):
        if col.button(label, use_container_width=True):
            st.session_state["q_input"] = data["q"]
            st.session_state["a_input"] = data["a"]

    st.markdown("---")

    # ── Inputs ──
    col1, col2 = st.columns(2)
    with col1:
        question = st.text_area(
            "📝 Question asked",
            value=st.session_state.get("q_input", ""),
            height=130,
            placeholder="e.g. Tell me about Albert Einstein"
        )
    with col2:
        answer = st.text_area(
            "🤖 LLM Answer to fact-check",
            value=st.session_state.get("a_input", ""),
            height=130,
            placeholder="Paste the LLM-generated answer here..."
        )

    run = st.button("🔍 Analyze for Hallucinations", type="primary", use_container_width=True)

    if not run:
        return

    if not question.strip() or not answer.strip():
        st.error("Please enter both a question and an LLM answer.")
        return

    # ── Load models ──
    retriever = load_retriever()
    nli       = load_nli()

    # ── Pipeline ──
    with st.status("Running hallucination detection pipeline...", expanded=True) as status:

        st.write("🔹 Step 1/3 — Decomposing answer into atomic claims...")
        claims = decompose_claims(question, answer)

        if not claims:
            st.error("Could not extract claims. Try a longer or more factual answer.")
            return

        st.write(f"🔹 Step 2/3 — Retrieving evidence for {len(claims)} claims...")
        evidence_map = {}
        for claim in claims:
            evidence_map[claim] = retriever.retrieve(claim)

        st.write("🔹 Step 3/3 — Running NLI verdict engine...")
        results = []
        for claim in claims:
            verdict, confidence, best_ev = nli.verdict(claim, evidence_map[claim])
            results.append({
                "claim": claim,
                "verdict": verdict,
                "confidence": confidence,
                "evidence": best_ev
            })

        status.update(label="Analysis complete!", state="complete", expanded=False)

    scores = compute_score(results)

    # ── Results ──
    st.markdown("---")
    st.subheader("📊 Results")

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Hallucination Score", f"{scores['hallucination_pct']}%")
    m2.metric("Risk Level", scores["risk_level"])
    m3.metric("Claims Analyzed", len(results))
    m4.metric("Contradicted", scores["contradicted"])
    m5.metric("Evidence Coverage", f"{scores['coverage']}%")

    gc1, gc2 = st.columns(2)
    with gc1:
        st.plotly_chart(make_gauge(scores["hallucination_pct"], scores["risk_level"]),
                        use_container_width=True)
    with gc2:
        st.plotly_chart(make_bar_chart(scores["supported"], scores["contradicted"], scores["unverifiable"]),
                        use_container_width=True)

    # ── Claim breakdown ──
    st.subheader(f"🔬 Claim-by-Claim Breakdown ({len(results)} claims)")

    for i, r in enumerate(results, 1):
        icon    = VERDICT_ICON[r["verdict"]]
        css_cls = f"verdict-{r['verdict']}"
        conf_pct = int(r["confidence"] * 100)

        with st.container():
            st.markdown(f"""
            <div class="claim-card">
                <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:12px">
                    <div style="flex:1">
                        <strong>{i}. {r['claim']}</strong>
                        <div class="evidence-snippet">
                            📎 <em>Evidence:</em> {r['evidence'][:350]}{'...' if len(r['evidence'])>350 else ''}
                            <br><small style="color:#999">Confidence: {conf_pct}%</small>
                        </div>
                    </div>
                    <div style="text-align:center;min-width:100px">
                        <div style="font-size:1.6rem">{icon}</div>
                        <span class="{css_cls}">{r['verdict']}</span>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

    # ── Export ──
    st.markdown("---")
    report_txt = format_report(results, scores)
    st.download_button(
        label="📥 Download Full Report (.txt)",
        data=report_txt,
        file_name="hallucination_report.txt",
        mime="text/plain",
        use_container_width=True
    )


if __name__ == "__main__":
    main()

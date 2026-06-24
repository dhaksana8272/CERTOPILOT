"""
CertPilot AI — Streamlit Dashboard
====================================
Full multi-agent enterprise certification intelligence platform.
Run: streamlit run streamlit_app.py
"""
import sys
import os

# Make the app package importable from project root
sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd

from app.agents.orchestrator import CertPilotOrchestrator
from app.rag.vector_store import build_knowledge_base, get_kb_status
from app.rag.semantic_engine import (
    get_employees, get_certifications, compute_readiness_score,
    compute_workload_risk, compute_team_summary, compute_skill_gap, get_career_path
)
from app.llm_connector import check_ollama_status

# ------------------------------------------------------------------ #
# Page config
# ------------------------------------------------------------------ #
st.set_page_config(
    page_title="CertPilot AI",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown("""
<style>
    .main { background: #0f1117; }
    .stApp { background: linear-gradient(135deg, #0f1117 0%, #1a1f2e 100%); }
    .metric-card {
        background: linear-gradient(135deg, #1e2433 0%, #252b3b 100%);
        border: 1px solid #2d3748;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        margin: 8px 0;
    }
    .metric-value { font-size: 2rem; font-weight: 700; color: #60a5fa; }
    .metric-label { font-size: 0.85rem; color: #94a3b8; margin-top: 4px; }
    .agent-card {
        background: #1e2433;
        border: 1px solid #2d3748;
        border-left: 4px solid #3b82f6;
        border-radius: 8px;
        padding: 16px;
        margin: 8px 0;
    }
    .risk-high { border-left-color: #ef4444 !important; }
    .risk-moderate { border-left-color: #f59e0b !important; }
    .risk-low { border-left-color: #10b981 !important; }
    .step-box {
        background: #252b3b;
        border-radius: 8px;
        padding: 12px;
        margin: 6px 0;
        font-size: 0.9rem;
    }
    .tag {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 20px;
        font-size: 0.75rem;
        margin: 2px;
    }
    .tag-blue { background: #1e40af; color: #93c5fd; }
    .tag-green { background: #065f46; color: #6ee7b7; }
    .tag-red { background: #7f1d1d; color: #fca5a5; }
    .tag-yellow { background: #78350f; color: #fcd34d; }
    h1, h2, h3 { color: #f1f5f9 !important; }
    .stSelectbox label, .stSlider label { color: #94a3b8 !important; }
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------ #
# Init
# ------------------------------------------------------------------ #
@st.cache_resource
def init_system():
    orchestrator = CertPilotOrchestrator()
    try:
        build_knowledge_base()
    except Exception:
        pass
    return orchestrator


orchestrator = init_system()

# ------------------------------------------------------------------ #
# Sidebar
# ------------------------------------------------------------------ #
with st.sidebar:
    st.markdown("## 🎯 CertPilot AI")
    st.markdown("*Enterprise Certification Intelligence*")
    st.divider()

    # System status
    ollama = check_ollama_status()
    kb = get_kb_status()

    if ollama["running"]:
        st.success(f"🟢 LLM: Ollama ({', '.join(ollama['models'][:2]) or 'running'})")
    else:
        st.warning("🟡 LLM: Fallback mode (Ollama offline)")
        st.caption("Run `ollama serve` to enable full LLM responses")

    st.info(f"📚 KB: {kb.get('chunk_count', 0)} chunks indexed")
    if st.button("🔄 Rebuild KB", use_container_width=True):
        with st.spinner("Rebuilding knowledge base..."):
            build_knowledge_base(force_rebuild=True)
        st.success("Rebuilt!")

    st.divider()

    page = st.radio(
        "Navigate",
        [
            "🏠 Dashboard",
            "🗺️ Learning Path",
            "📅 Study Plan",
            "🔔 Engagement",
            "📝 Assessment",
            "📊 Manager Insights",
            "🚀 Career Growth",
            "⚡ Full Workflow",
        ],
        label_visibility="collapsed",
    )

    st.divider()
    st.caption("All data is synthetic — demo only")
    st.caption("⚙️ Multi-agent: Planner → Executor → Critic")

# ------------------------------------------------------------------ #
# Employee / Team pickers (shared)
# ------------------------------------------------------------------ #
employees = get_employees()
emp_options = {f"{e['name']} ({e['employee_id']})": e["employee_id"] for e in employees}
teams = sorted({e["team"] for e in employees})

# ================================================================== #
# PAGE: DASHBOARD
# ================================================================== #
if page == "🏠 Dashboard":
    st.title("🎯 CertPilot AI Dashboard")
    st.caption("Enterprise Certification Intelligence Platform — Microsoft Agent Challenge")

    # Summary metrics
    col1, col2, col3, col4 = st.columns(4)

    all_readiness = [compute_readiness_score(e["employee_id"]) for e in employees]
    all_workload = [compute_workload_risk(e["employee_id"]) for e in employees]

    avg_score = round(sum(r["readiness_score"] for r in all_readiness) / len(all_readiness), 1)
    high_ready = sum(1 for r in all_readiness if r["readiness_level"] == "High")
    high_risk = sum(1 for w in all_workload if w["workload_risk"] == "High")

    with col1:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{len(employees)}</div><div class="metric-label">Enrolled Employees</div></div>', unsafe_allow_html=True)
    with col2:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{avg_score}</div><div class="metric-label">Avg Readiness Score</div></div>', unsafe_allow_html=True)
    with col3:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{high_ready}</div><div class="metric-label">Exam-Ready</div></div>', unsafe_allow_html=True)
    with col4:
        st.markdown(f'<div class="metric-card"><div class="metric-value" style="color:#ef4444">{high_risk}</div><div class="metric-label">High Workload Risk</div></div>', unsafe_allow_html=True)

    st.divider()

    col_l, col_r = st.columns(2)

    with col_l:
        st.subheader("📊 Team Readiness by Employee")
        df = pd.DataFrame([
            {
                "Employee": e["name"],
                "Role": e["role"],
                "Target": e.get("target_certification", "N/A"),
                "Readiness": compute_readiness_score(e["employee_id"])["readiness_score"],
                "Level": compute_readiness_score(e["employee_id"])["readiness_level"],
                "Workload Risk": compute_workload_risk(e["employee_id"])["workload_risk"],
            }
            for e in employees
        ])
        colors = {"High": "#10b981", "Moderate": "#f59e0b", "Low": "#ef4444"}
        fig = px.bar(
            df, x="Employee", y="Readiness", color="Level",
            color_discrete_map=colors,
            title="Readiness Scores",
        )
        fig.update_layout(
            plot_bgcolor="#1e2433", paper_bgcolor="#1e2433",
            font_color="#94a3b8", title_font_color="#f1f5f9",
            showlegend=True,
        )
        fig.add_hline(y=70, line_dash="dash", line_color="#60a5fa", annotation_text="Exam-ready threshold (70)")
        st.plotly_chart(fig, use_container_width=True)

    with col_r:
        st.subheader("⚡ Workload Risk Distribution")
        risk_counts = df["Workload Risk"].value_counts().reset_index()
        risk_counts.columns = ["Risk", "Count"]
        fig2 = px.pie(
            risk_counts, names="Risk", values="Count",
            color="Risk",
            color_discrete_map={"High": "#ef4444", "Moderate": "#f59e0b", "Low": "#10b981"},
        )
        fig2.update_layout(paper_bgcolor="#1e2433", font_color="#94a3b8")
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("👥 Employee Overview")
    st.dataframe(
        df.style.applymap(
            lambda v: "color: #ef4444" if v == "High" else ("color: #f59e0b" if v == "Moderate" else "color: #10b981"),
            subset=["Level", "Workload Risk"]
        ),
        use_container_width=True,
    )

    # Architecture diagram
    st.divider()
    st.subheader("🏗️ Multi-Agent Architecture")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        **Foundry IQ Equivalent**
        📚 ChromaDB + Sentence Transformers
        - Knowledge base retrieval
        - Grounded citations
        - Semantic search
        """)
    with col2:
        st.markdown("""
        **Work IQ Equivalent**
        ⚡ Workload Context Engine
        - Meeting load analysis
        - Focus time patterns
        - Burnout risk detection
        """)
    with col3:
        st.markdown("""
        **Fabric IQ Equivalent**
        🧠 Semantic Data Engine
        - Skill gap modelling
        - Readiness scoring
        - Career path graphs
        """)

# ================================================================== #
# PAGE: LEARNING PATH
# ================================================================== #
elif page == "🗺️ Learning Path":
    st.title("🗺️ Learning Path Curator")
    st.caption("Agent: Foundry IQ grounded curriculum recommendations")

    col1, col2 = st.columns([1, 2])
    with col1:
        selected_emp = st.selectbox("Select Employee", list(emp_options.keys()))
        emp_id = emp_options[selected_emp]
        emp_data = next(e for e in employees if e["employee_id"] == emp_id)

        certs = get_certifications()["certifications"]
        cert_names = [f"{c['id']} — {c['name']}" for c in certs]
        selected_cert_str = st.selectbox(
            "Target Certification",
            cert_names,
            index=next((i for i, c in enumerate(certs) if c["id"] == emp_data.get("target_certification")), 0)
        )
        selected_cert = selected_cert_str.split(" — ")[0]

        if st.button("🎯 Curate Learning Path", use_container_width=True, type="primary"):
            with st.spinner("Curator agent running... (Planner → Executor → Critic)"):
                result = orchestrator.get_learning_path(emp_id, selected_cert)
            st.session_state["learning_result"] = result

    with col2:
        # Skill gap display
        gap = compute_skill_gap(emp_id)
        st.subheader(f"📋 Profile: {emp_data['name']}")
        c1, c2 = st.columns(2)
        with c1:
            st.metric("Role", emp_data["role"])
            st.metric("Experience", f"{emp_data['experience_years']} yrs")
        with c2:
            st.metric("Current Cert", emp_data.get("current_certification") or "None")
            st.metric("Skill Gap", f"{gap['gap_count']} skills")

        if gap["skill_gap"]:
            st.markdown("**Skills to acquire:**")
            for s in gap["skill_gap"]:
                st.markdown(f'<span class="tag tag-red">⚠️ {s}</span>', unsafe_allow_html=True)
        if gap["owned_skills"]:
            st.markdown("**Skills owned:**")
            for s in gap["owned_skills"]:
                st.markdown(f'<span class="tag tag-green">✅ {s}</span>', unsafe_allow_html=True)

    if "learning_result" in st.session_state:
        result = st.session_state["learning_result"]
        st.divider()
        st.subheader("🤖 Agent Output")

        # Show reasoning trace
        with st.expander("🧠 Reasoning Trace (Planner → Executor → Critic)", expanded=False):
            for step in result.steps:
                color = {"Planner": "#3b82f6", "Executor": "#8b5cf6", "Critic": "#f59e0b"}.get(step.role, "#94a3b8")
                st.markdown(f'<div class="step-box"><b style="color:{color}">[{step.role}]</b><br>{step.thought}</div>', unsafe_allow_html=True)

        st.markdown(result.final_output)

# ================================================================== #
# PAGE: STUDY PLAN
# ================================================================== #
elif page == "📅 Study Plan":
    st.title("📅 Study Plan Generator")
    st.caption("Agent: Capacity-aware scheduling (Fabric IQ + Work IQ)")

    col1, col2 = st.columns([1, 2])
    with col1:
        selected_emp = st.selectbox("Select Employee", list(emp_options.keys()))
        emp_id = emp_options[selected_emp]

        if st.button("📅 Generate Study Plan", use_container_width=True, type="primary"):
            with st.spinner("Planner agent running..."):
                result = orchestrator.get_study_plan(emp_id)
            st.session_state["plan_result"] = result

    with col2:
        wl = compute_workload_risk(emp_id)
        readiness = compute_readiness_score(emp_id)

        st.subheader("⚡ Workload Context (Work IQ)")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("Meeting hrs/week", wl["meeting_hours_per_week"])
            st.metric("Focus hrs/week", wl["focus_hours_per_week"])
        with c2:
            st.metric("Available study", f"{wl['available_study_hours_per_week']} h/wk")
            st.metric("Pref. slot", wl["preferred_slot"])
        with c3:
            risk_color = {"High": "🔴", "Moderate": "🟡", "Low": "🟢"}.get(wl["workload_risk"], "⚪")
            st.metric("Workload risk", f"{risk_color} {wl['workload_risk']}")
            st.metric("Readiness", f"{readiness['readiness_score']}/100")

        # Gauge chart
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=readiness["readiness_score"],
            title={"text": "Readiness Score", "font": {"color": "#f1f5f9"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#94a3b8"},
                "bar": {"color": "#3b82f6"},
                "steps": [
                    {"range": [0, 55], "color": "#7f1d1d"},
                    {"range": [55, 70], "color": "#78350f"},
                    {"range": [70, 100], "color": "#065f46"},
                ],
                "threshold": {"line": {"color": "#f1f5f9", "width": 2}, "value": 70},
            },
        ))
        fig.update_layout(paper_bgcolor="#1e2433", font_color="#94a3b8", height=250)
        st.plotly_chart(fig, use_container_width=True)

    if "plan_result" in st.session_state:
        result = st.session_state["plan_result"]
        st.divider()
        st.subheader("🤖 Study Plan")
        with st.expander("🧠 Reasoning Trace", expanded=False):
            for step in result.steps:
                color = {"Planner": "#3b82f6", "Executor": "#8b5cf6", "Critic": "#f59e0b"}.get(step.role, "#94a3b8")
                st.markdown(f'<div class="step-box"><b style="color:{color}">[{step.role}]</b><br>{step.thought}</div>', unsafe_allow_html=True)
        st.markdown(result.final_output)

# ================================================================== #
# PAGE: ENGAGEMENT
# ================================================================== #
elif page == "🔔 Engagement":
    st.title("🔔 Engagement Agent")
    st.caption("Agent: Work-aware nudges and reminders (Work IQ)")

    selected_emp = st.selectbox("Select Employee", list(emp_options.keys()))
    emp_id = emp_options[selected_emp]

    if st.button("🔔 Generate Engagement Plan", use_container_width=True, type="primary"):
        with st.spinner("Engagement agent running..."):
            result = orchestrator.get_engagement_plan(emp_id)
        st.session_state["engagement_result"] = result

    wl = compute_workload_risk(emp_id)
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("On-call", "Yes ⚠️" if wl["on_call"] else "No ✅")
    with col2:
        st.metric("Sprint active", "Yes ⚠️" if wl["sprint_active"] else "No ✅")
    with col3:
        st.metric("Burnout risk", wl["burnout_risk"])

    if "engagement_result" in st.session_state:
        result = st.session_state["engagement_result"]
        st.divider()
        with st.expander("🧠 Reasoning Trace", expanded=False):
            for step in result.steps:
                color = {"Planner": "#3b82f6", "Executor": "#8b5cf6", "Critic": "#f59e0b"}.get(step.role, "#94a3b8")
                st.markdown(f'<div class="step-box"><b style="color:{color}">[{step.role}]</b><br>{step.thought}</div>', unsafe_allow_html=True)
        st.markdown(result.final_output)

# ================================================================== #
# PAGE: ASSESSMENT
# ================================================================== #
elif page == "📝 Assessment":
    st.title("📝 Assessment Agent")
    st.caption("Agent: Grounded practice questions with citations (Foundry IQ)")

    col1, col2 = st.columns([1, 3])
    with col1:
        selected_emp = st.selectbox("Select Employee", list(emp_options.keys()))
        emp_id = emp_options[selected_emp]
        num_q = st.slider("Number of questions", 3, 10, 5)

        if st.button("📝 Run Assessment", use_container_width=True, type="primary"):
            with st.spinner("Assessment agent generating grounded questions..."):
                result = orchestrator.get_assessment(emp_id, num_q)
            st.session_state["assessment_result"] = result

    with col2:
        readiness = compute_readiness_score(emp_id)
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("Practice Score", f"{readiness['practice_score']}%")
        with c2:
            st.metric("Hours Studied", f"{readiness['hours_studied']} / {readiness['recommended_hours']}")
        with c3:
            level = readiness["readiness_level"]
            color_map = {"High": "normal", "Moderate": "off", "Low": "inverse"}
            st.metric("Readiness", level, delta=readiness["recommendation"][:40])

    if "assessment_result" in st.session_state:
        result = st.session_state["assessment_result"]
        st.divider()

        # Readiness gate banner
        lvl = result.metadata.get("readiness_level", "Low")
        if lvl == "High":
            st.success(f"✅ READINESS GATE: PASSED — {result.metadata.get('recommendation', '')}")
        elif lvl == "Moderate":
            st.warning(f"⚠️ READINESS GATE: MODERATE — {result.metadata.get('recommendation', '')}")
        else:
            st.error(f"❌ READINESS GATE: NOT READY — {result.metadata.get('recommendation', '')}")

        with st.expander("🧠 Reasoning Trace", expanded=False):
            for step in result.steps:
                color = {"Planner": "#3b82f6", "Executor": "#8b5cf6", "Critic": "#f59e0b"}.get(step.role, "#94a3b8")
                st.markdown(f'<div class="step-box"><b style="color:{color}">[{step.role}]</b><br>{step.thought}</div>', unsafe_allow_html=True)

        st.markdown(result.final_output)

# ================================================================== #
# PAGE: MANAGER INSIGHTS
# ================================================================== #
elif page == "📊 Manager Insights":
    st.title("📊 Manager Insights Agent")
    st.caption("Agent: Team-level visibility without exposing individual PII (Work IQ + Fabric IQ)")

    col1, col2 = st.columns([1, 3])
    with col1:
        team_id = st.selectbox("Select Team", teams)

        if st.button("📊 Generate Insights", use_container_width=True, type="primary"):
            with st.spinner("Manager agent analysing team..."):
                result = orchestrator.get_manager_insights(team_id)
            st.session_state["manager_result"] = result
            st.session_state["manager_team"] = team_id

    with col2:
        summary = compute_team_summary(team_id)
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("Team size", summary["employee_count"])
        with c2:
            st.metric("Avg readiness", summary["average_readiness_score"])
        with c3:
            st.metric("Pass rate", f"{summary['pass_rate_percent']}%")
        with c4:
            risk = summary["risk_level"]
            st.metric("Team risk", f"{'🔴' if risk == 'High' else '🟢'} {risk}")

        # Individual readiness chart (by ID not name — privacy)
        if summary["individual_readiness"]:
            df_r = pd.DataFrame(summary["individual_readiness"])
            fig = px.bar(
                df_r, x="employee_id", y="readiness_score",
                color="readiness_level",
                color_discrete_map={"High": "#10b981", "Moderate": "#f59e0b", "Low": "#ef4444"},
                title="Individual Readiness (by ID — privacy-safe)",
            )
            fig.update_layout(paper_bgcolor="#1e2433", plot_bgcolor="#1e2433", font_color="#94a3b8")
            fig.add_hline(y=70, line_dash="dash", line_color="#60a5fa")
            st.plotly_chart(fig, use_container_width=True)

    if "manager_result" in st.session_state:
        result = st.session_state["manager_result"]
        st.divider()
        with st.expander("🧠 Reasoning Trace", expanded=False):
            for step in result.steps:
                color = {"Planner": "#3b82f6", "Executor": "#8b5cf6", "Critic": "#f59e0b"}.get(step.role, "#94a3b8")
                st.markdown(f'<div class="step-box"><b style="color:{color}">[{step.role}]</b><br>{step.thought}</div>', unsafe_allow_html=True)
        st.markdown(result.final_output)

# ================================================================== #
# PAGE: CAREER GROWTH
# ================================================================== #
elif page == "🚀 Career Growth":
    st.title("🚀 Career Growth Agent")
    st.caption("Agent: Certification progression and career track visualisation")

    selected_emp = st.selectbox("Select Employee", list(emp_options.keys()))
    emp_id = emp_options[selected_emp]
    emp_data = next(e for e in employees if e["employee_id"] == emp_id)

    if st.button("🚀 Get Career Path", use_container_width=True, type="primary"):
        with st.spinner("Career agent building path..."):
            result = orchestrator.get_career_path(emp_id)
        st.session_state["career_result"] = result

    # Career path visualisation
    career = get_career_path(emp_data["role"], emp_data.get("current_certification"))
    st.subheader(f"📍 {emp_data['role']} Career Track")

    if career["full_path"]:
        cols = st.columns(len(career["full_path"]))
        for i, cert_id in enumerate(career["full_path"]):
            with cols[i]:
                if cert_id in career["completed"]:
                    st.success(f"✅\n**{cert_id}**\nCompleted")
                elif cert_id == career.get("next_step"):
                    st.info(f"🎯\n**{cert_id}**\nNext Target")
                else:
                    st.markdown(f'<div class="metric-card"><div style="font-size:1.5rem">⏳</div><div style="color:#60a5fa;font-weight:700">{cert_id}</div><div class="metric-label">Future</div></div>', unsafe_allow_html=True)

    if "career_result" in st.session_state:
        result = st.session_state["career_result"]
        st.divider()
        with st.expander("🧠 Reasoning Trace", expanded=False):
            for step in result.steps:
                color = {"Planner": "#3b82f6", "Executor": "#8b5cf6", "Critic": "#f59e0b"}.get(step.role, "#94a3b8")
                st.markdown(f'<div class="step-box"><b style="color:{color}">[{step.role}]</b><br>{step.thought}</div>', unsafe_allow_html=True)
        st.markdown(result.final_output)

# ================================================================== #
# PAGE: FULL WORKFLOW
# ================================================================== #
elif page == "⚡ Full Workflow":
    st.title("⚡ Full Multi-Agent Workflow")
    st.caption("End-to-end: Curator → Planner → Engagement → Assessment → Career")

    selected_emp = st.selectbox("Select Employee", list(emp_options.keys()))
    emp_id = emp_options[selected_emp]

    if st.button("⚡ Run Full Workflow", use_container_width=True, type="primary"):
        progress = st.progress(0, "Starting orchestrator...")

        results = {}
        steps_done = 0
        total_steps = 5

        with st.status("Running multi-agent workflow...", expanded=True) as status:
            st.write("🗺️ Step 1/5 — Learning Path Curator...")
            results["learning_path"] = orchestrator.curator.run(emp_id)
            steps_done += 1; progress.progress(steps_done / total_steps)

            st.write("📅 Step 2/5 — Study Planner...")
            results["study_plan"] = orchestrator.planner.run(emp_id)
            steps_done += 1; progress.progress(steps_done / total_steps)

            st.write("🔔 Step 3/5 — Engagement Agent...")
            results["engagement"] = orchestrator.engagement.run(emp_id)
            steps_done += 1; progress.progress(steps_done / total_steps)

            st.write("📝 Step 4/5 — Assessment Agent...")
            results["assessment"] = orchestrator.assessment.run(emp_id, num_questions=3)
            steps_done += 1; progress.progress(steps_done / total_steps)

            st.write("🚀 Step 5/5 — Career Growth Agent...")
            results["career"] = orchestrator.career.run(emp_id)
            steps_done += 1; progress.progress(1.0)

            status.update(label="✅ Workflow complete!", state="complete")

        st.session_state["workflow_results"] = results
        progress.empty()

    if "workflow_results" in st.session_state:
        results = st.session_state["workflow_results"]

        # Workflow outcome banner
        readiness = results["assessment"].metadata.get("readiness_level", "Low")
        if readiness == "High":
            st.success("✅ WORKFLOW OUTCOME: Employee is exam-ready. Recommend booking certification.")
        else:
            st.warning("🔄 WORKFLOW OUTCOME: Loop back to study phase. More preparation needed.")

        st.divider()

        # All agent outputs in tabs
        tabs = st.tabs(["🗺️ Path", "📅 Plan", "🔔 Engage", "📝 Assess", "🚀 Career"])
        agent_keys = ["learning_path", "study_plan", "engagement", "assessment", "career"]
        for tab, key in zip(tabs, agent_keys):
            with tab:
                result = results[key]
                st.caption(f"**Agent:** {result.agent_name} | **Success:** {result.success}")
                with st.expander("🧠 Reasoning Trace", expanded=False):
                    for step in result.steps:
                        color = {"Planner": "#3b82f6", "Executor": "#8b5cf6", "Critic": "#f59e0b"}.get(step.role, "#94a3b8")
                        st.markdown(f'<div class="step-box"><b style="color:{color}">[{step.role}]</b><br>{step.thought}</div>', unsafe_allow_html=True)
                st.markdown(result.final_output)
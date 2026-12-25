import json
import os

import httpx
import pandas as pd
import plotly.express as px
import streamlit as st

CONTROL_PLANE_URL = os.getenv("CONTROL_PLANE_URL", "http://localhost:8001").rstrip("/")
GATEWAY_URL = os.getenv("GATEWAY_URL", "http://localhost:8000").rstrip("/")

# ClickHouse palette tokens from awesome-design-md.
CANVAS = "#0a0a0a"
CARD = "#1a1a1a"
HAIRLINE = "#2a2a2a"
YELLOW = "#faff69"
INK = "#ffffff"
MUTED = "#888888"
SUCCESS = "#22c55e"
ERROR = "#ef4444"

st.set_page_config(page_title="Tomato AI Platform", layout="wide")

st.markdown(
    f"""
    <style>
      .stApp {{
        background-color: {CANVAS};
        color: {INK};
      }}
      [data-testid="stMetric"] {{
        background-color: {CARD};
        border: 1px solid {HAIRLINE};
        border-radius: 6px;
        padding: 14px 16px;
      }}
      [data-testid="stMetricValue"] {{
        color: {YELLOW};
        font-variant-numeric: tabular-nums;
      }}
      [data-testid="stMetricLabel"] {{
        color: {MUTED};
      }}
      button[kind="primary"] {{
        background-color: {YELLOW};
        color: {CANVAS};
        border: 1px solid {YELLOW};
        font-weight: 600;
      }}
      button[kind="primary"]:hover {{
        background-color: #e6eb52;
        border-color: #e6eb52;
      }}
    </style>
    """,
    unsafe_allow_html=True,
)


def api_get(path: str, base_url: str = CONTROL_PLANE_URL, params: dict | None = None):
    resp = httpx.get(f"{base_url}{path}", params=params, timeout=10.0)
    resp.raise_for_status()
    return resp.json()


def api_post(path: str, payload: dict | None = None):
    resp = httpx.post(f"{CONTROL_PLANE_URL}{path}", json=payload, timeout=15.0)
    resp.raise_for_status()
    return resp.json()


def api_patch(path: str, payload: dict):
    resp = httpx.patch(f"{CONTROL_PLANE_URL}{path}", json=payload, timeout=10.0)
    resp.raise_for_status()
    return resp.json()


st.title("Tomato AI Platform")
st.caption("Internal LLM gateway control plane, observability, and prompt evals.")

page = st.sidebar.radio("Navigation", ["Overview", "Teams and keys", "Prompts and evals"])

if page == "Overview":
    try:
        metrics = api_get("/api/metrics")
        traces = api_get("/api/traces", params={"limit": 100})
    except Exception as exc:
        st.error(f"Could not reach control plane at {CONTROL_PLANE_URL}: {exc}")
    else:
        cols = st.columns(6)
        cols[0].metric("Requests", metrics["total_requests"])
        cols[1].metric("p50 latency", f"{metrics['p50_latency_ms']:.1f} ms")
        cols[2].metric("p95 latency", f"{metrics['p95_latency_ms']:.1f} ms")
        cols[3].metric("Error rate", f"{metrics['error_rate'] * 100:.1f}%")
        cols[4].metric("Cache hit rate", f"{metrics['cache_hit_rate'] * 100:.1f}%")
        cols[5].metric("Total spend", f"INR {metrics['total_spend_inr']:.4f}")

        if not traces:
            st.info("No traces recorded yet. Start workers/trace_worker.py and send a request through the gateway.")
        else:
            left, right = st.columns([6, 4])
            df_traces = pd.DataFrame(traces)

            with left:
                st.subheader("Latency distribution (ms)")
                fig_lat = px.histogram(
                    df_traces,
                    x="latency_ms",
                    nbins=20,
                    color_discrete_sequence=[YELLOW],
                )
                fig_lat.update_layout(
                    paper_bgcolor=CANVAS,
                    plot_bgcolor=CARD,
                    font_color=INK,
                    margin=dict(l=16, r=16, t=16, b=16),
                )
                st.plotly_chart(fig_lat, use_container_width=True)

            with right:
                st.subheader("Spend and tokens by team")
                spend_rows = metrics.get("spend_by_team", [])
                if spend_rows:
                    df_spend = pd.DataFrame(spend_rows)
                    fig_spend = px.bar(
                        df_spend,
                        x="team",
                        y="tokens",
                        color_discrete_sequence=[SUCCESS],
                    )
                    fig_spend.update_layout(
                        paper_bgcolor=CANVAS,
                        plot_bgcolor=CARD,
                        font_color=INK,
                        margin=dict(l=16, r=16, t=16, b=16),
                    )
                    st.plotly_chart(fig_spend, use_container_width=True)
                else:
                    st.info("No team usage data yet.")

            st.subheader("Recent traces")
            display_cols = [
                "created_at",
                "team_id",
                "route_policy",
                "provider",
                "model",
                "prompt_tokens",
                "completion_tokens",
                "cost_inr",
                "latency_ms",
                "status_code",
                "cache_hit",
                "fallback_used",
                "pii_redacted_count",
                "error_type",
            ]
            st.dataframe(df_traces[[c for c in display_cols if c in df_traces.columns]], use_container_width=True)

elif page == "Teams and keys":
    try:
        teams = api_get("/api/teams")
    except Exception as exc:
        st.error(f"Could not load teams: {exc}")
        teams = []

    if teams:
        st.subheader("Registered teams")
        st.dataframe(pd.DataFrame(teams), use_container_width=True)
    else:
        st.info("No teams yet. Create one below.")

    st.subheader("Create team and API key")
    with st.form("create_team_form"):
        c1, c2, c3, c4 = st.columns(4)
        team_name = c1.text_input("Team name", placeholder="refunds-team")
        policy = c2.selectbox("Routing policy", ["cheapest", "fastest", "best quality"])
        rpm = c3.number_input("RPM limit", min_value=1, max_value=10000, value=60)
        budget = c4.number_input("Budget (INR)", min_value=0.0, value=500.0)
        blocked_raw = st.text_input("Blocked topics (comma-separated)", placeholder="competitor pricing")
        submitted = st.form_submit_button("Create team", type="primary")
        if submitted:
            blocked_topics = [t.strip() for t in blocked_raw.split(",") if t.strip()]
            try:
                created = api_post(
                    "/api/teams",
                    {
                        "name": team_name or None,
                        "routing_policy": policy,
                        "rpm": int(rpm),
                        "budget_inr": float(budget),
                        "blocked_topics": blocked_topics,
                    },
                )
                st.success(f"Created team '{created['name']}'. Copy API key now:")
                st.code(created["api_key"])
            except Exception as exc:
                st.error(f"Failed to create team: {exc}")

    if teams:
        st.subheader("Update team policy or limits")
        team_lookup = {f"{t['name']} ({t['id'][:8]})": t for t in teams}
        selected_label = st.selectbox("Select team", list(team_lookup.keys()))
        selected_team = team_lookup[selected_label]
        with st.form("update_team_form"):
            u1, u2, u3 = st.columns(3)
            new_policy = u1.selectbox(
                "Policy",
                ["cheapest", "fastest", "best quality"],
                index=["cheapest", "fastest", "best quality"].index(selected_team["routing_policy"])
                if selected_team["routing_policy"] in ["cheapest", "fastest", "best quality"]
                else 0,
            )
            new_rpm = u2.number_input("New RPM", min_value=1, max_value=10000, value=int(selected_team["rpm_limit"]))
            new_budget = u3.number_input("New Budget (INR)", min_value=0.0, value=float(selected_team["budget_inr"]))
            if st.form_submit_button("Save team changes"):
                try:
                    api_patch(
                        f"/api/teams/{selected_team['id']}",
                        {"routing_policy": new_policy, "rpm_limit": int(new_rpm), "budget_inr": float(new_budget)},
                    )
                    st.success("Team updated.")
                except Exception as exc:
                    st.error(f"Update failed: {exc}")

elif page == "Prompts and evals":
    try:
        prompts = api_get("/api/prompts")
        datasets = api_get("/api/evals/datasets")
        runs = api_get("/api/evals/runs")
    except Exception as exc:
        st.error(f"Could not load prompts and evals: {exc}")
        prompts, datasets, runs = [], [], []

    st.subheader("Prompt registry")
    with st.form("create_prompt_form"):
        p_name = st.text_input("Prompt name", placeholder="refund-classifier")
        p_template = st.text_area(
            "Template (use {{variable}} placeholders)",
            placeholder="Classify the refund request for order {{order_id}}: {{reason}}. Reply with approved or denied.",
        )
        p_activate = st.checkbox("Promote immediately", value=False)
        if st.form_submit_button("Save new version", type="primary"):
            try:
                created = api_post(
                    "/api/prompts",
                    {"name": p_name.strip(), "template": p_template, "activate": p_activate},
                )
                st.success(f"Saved {created['name']} v{created['version']}.")
            except Exception as exc:
                st.error(f"Failed to save prompt: {exc}")

    if prompts:
        st.dataframe(pd.DataFrame(prompts), use_container_width=True)
        c1, c2, c3 = st.columns([2, 1, 1])
        names = sorted({p["name"] for p in prompts})
        prom_name = c1.selectbox("Prompt to promote", names)
        versions = [p["version"] for p in prompts if p["name"] == prom_name]
        prom_ver = c2.selectbox("Version", versions)
        if c3.button("Promote version"):
            try:
                api_post(f"/api/prompts/{prom_name}/promote/{prom_ver}")
                st.success(f"Promoted {prom_name} to v{prom_ver} (zero deploy).")
            except Exception as exc:
                st.error(f"Promote failed: {exc}")
    else:
        st.info("No prompts saved yet.")

    st.subheader("Eval datasets and runs")
    with st.form("create_dataset_form"):
        d_name = st.text_input("Dataset name", placeholder="refund-smoke")
        d_cases = st.text_area(
            "Cases (JSON list of {variables, expected})",
            value=json.dumps(
                [
                    {"variables": {"order_id": "ORD-101", "reason": "wrong item delivered"}, "expected": "approved"},
                    {"variables": {"order_id": "ORD-102", "reason": "changed my mind after 40 days"}, "expected": "denied"},
                ],
                indent=2,
            ),
            height=140,
        )
        if st.form_submit_button("Create dataset"):
            try:
                parsed = json.loads(d_cases)
                ds = api_post("/api/evals/datasets", {"name": d_name.strip(), "cases": parsed})
                st.success(f"Created dataset '{ds['name']}' ({ds['cases']} cases).")
            except Exception as exc:
                st.error(f"Failed to create dataset: {exc}")

    if datasets and prompts:
        with st.form("create_eval_run_form"):
            r1, r2 = st.columns(2)
            ds_map = {d["name"]: d["id"] for d in datasets}
            ds_choice = r1.selectbox("Dataset", list(ds_map.keys()))
            pr_choice = r2.selectbox("Prompt", sorted({p["name"] for p in prompts}))
            avail_versions = sorted(p["version"] for p in prompts if p["name"] == pr_choice)
            sel_versions = st.multiselect("Prompt versions to compare", avail_versions, default=avail_versions[:2])
            models_raw = st.text_input("Models (comma-separated)", value="auto")
            if st.form_submit_button("Queue eval run", type="primary"):
                models = [m.strip() for m in models_raw.split(",") if m.strip()]
                try:
                    run = api_post(
                        "/api/evals/runs",
                        {
                            "dataset_id": ds_map[ds_choice],
                            "prompt_name": pr_choice,
                            "prompt_versions": sel_versions,
                            "models": models,
                        },
                    )
                    st.success(f"Queued eval run {run['id']}. Start workers/eval_runner.py to execute it.")
                except Exception as exc:
                    st.error(f"Failed to queue eval run: {exc}")

    if runs:
        for run in runs[:5]:
            st.write(f"**Run `{run['id'][:8]}`** | Prompt: `{run['prompt_name']}` | Status: `{run['status']}`")
            if run["results"]:
                df_res = pd.DataFrame(run["results"])
                st.dataframe(df_res, use_container_width=True)
    else:
        st.info("No eval runs yet.")

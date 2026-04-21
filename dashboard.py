"""
Al-Ikhsan Demand Forecasting Dashboard
Stakeholder-facing Streamlit app — run with:
    streamlit run dashboard.py
"""
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent
OUTPUT = ROOT / "output"

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Al-Ikhsan Demand Forecast",
    page_icon="👟",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Brand colours ─────────────────────────────────────────────────────────────
PRIMARY   = "#003087"   # Al-Ikhsan navy
ACCENT    = "#E31837"   # Al-Ikhsan red
TIER_COLOURS = {"Tier 1": "#2ca02c", "Tier 2": "#1f77b4", "Tier 3": "#ff7f0e"}
RISK_COLOURS = {"GREEN": "#28a745", "AMBER": "#ffc107", "RED": "#dc3545"}
PATTERN_COLOURS = {
    "Smooth":       "#2ca02c",
    "Erratic":      "#1f77b4",
    "Intermittent": "#ff7f0e",
    "Lumpy":        "#d62728",
}

# ── Data loading ──────────────────────────────────────────────────────────────
@st.cache_data
def load_all():
    forecast   = pd.read_csv(OUTPUT / "predicted_demand_holdout.csv", parse_dates=["Week Start"])
    order_rec  = pd.read_csv(OUTPUT / "order_recommendations.csv")
    order_cat  = pd.read_csv(OUTPUT / "order_report_category.csv", parse_dates=["week_start"])
    order_brand = pd.read_csv(OUTPUT / "order_report_category_brand.csv", parse_dates=["week_start"])
    order_outlet = pd.read_csv(OUTPUT / "order_report_with_moh.csv")
    # Column name contains commas so pandas may split it — match flexibly
    rename_map = {}
    for col in order_outlet.columns:
        if col.startswith("forecast_month"):
            rename_map[col] = "forecast_month"
        elif col == "predicted Value":
            rename_map[col] = "predicted_qty"
    order_outlet = order_outlet.rename(columns=rename_map)
    # Drop any stray split fragment columns (e.g. "DEC 2025 & Jan 2026)")
    order_outlet = order_outlet.loc[:, ~order_outlet.columns.str.match(r"^[A-Z]{3} \d{4}")]
    month_map = {1: "Nov 2025", 2: "Dec 2025", 3: "Jan 2026"}
    order_outlet["forecast_month_label"] = order_outlet["forecast_month"].map(month_map).fillna(order_outlet["forecast_month"].astype(str))
    order_cat_outlet = pd.read_csv(OUTPUT / "order_report_category_outlet.csv")
    feat_rank  = pd.read_csv(OUTPUT / "feature_ranking_full.csv")
    ext_rank   = pd.read_csv(OUTPUT / "external_feature_ranking.csv")
    rec_feat   = pd.read_csv(OUTPUT / "recommended_features.csv")
    patterns   = pd.read_csv(OUTPUT / "demand_pattern_classification.csv")
    leakage    = pd.read_csv(OUTPUT / "leakage_audit.csv")
    return forecast, order_rec, order_cat, order_brand, order_outlet, order_cat_outlet, feat_rank, ext_rank, rec_feat, patterns, leakage

forecast, order_rec, order_cat, order_brand, order_outlet, order_cat_outlet, feat_rank, ext_rank, rec_feat, patterns, leakage = load_all()


@st.cache_data
def load_agent_outputs():
    """Load agent pipeline CSVs saved from the notebook.

    Expected files in output/agent_pipeline/:
      - validated_df.csv   (Agent B output)
      - explained_df.csv   (Agent C output)
      - order_df.csv       (Agent D output)
    """
    agent_dir = OUTPUT / "agent_pipeline"
    result = {}
    for name, fname in [
        ("validated", "validated_df.csv"),
        ("explained", "explained_df.csv"),
        ("order", "order_df.csv"),
    ]:
        path = agent_dir / fname
        if path.exists():
            result[name] = pd.read_csv(path)
        else:
            result[name] = None
    return result["validated"], result["explained"], result["order"]

# ── Sidebar navigation ────────────────────────────────────────────────────────
PAGES = [
    "📈  Demand Forecast",
    "📦  Order Recommendations",
    "🏆  Feature Intelligence",
    "🔍  Demand Patterns",
    "🔒  Leakage Audit",
    "🤖  Agent Pipeline",
]

with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/8/8a/Al-Ikhsan_Sports_logo.svg/320px-Al-Ikhsan_Sports_logo.svg.png",
             use_container_width=True)
    st.markdown("---")
    page = st.radio("Navigation", PAGES, label_visibility="collapsed")
    st.markdown("---")
    st.caption("Al-Ikhsan Demand Forecasting POC · 2025")

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — DEMAND FORECAST
# ═══════════════════════════════════════════════════════════════════════════════
if page == PAGES[0]:
    st.title("📈 Demand Forecast vs Actual")
    st.markdown("Holdout-period comparison of model predictions against real sales.")

    # ── Filters ───────────────────────────────────────────────────────────────
    col_f1, col_f2, col_f3 = st.columns([2, 2, 1])
    with col_f1:
        cats = ["All"] + sorted(forecast["Category"].unique().tolist())
        sel_cat = st.selectbox("Category", cats)
    with col_f2:
        outlet_pool = forecast["Outlet"].unique().tolist()
        if sel_cat != "All":
            outlet_pool = forecast.loc[forecast["Category"] == sel_cat, "Outlet"].unique().tolist()
        outlets = ["All (aggregated)"] + sorted(outlet_pool)
        sel_outlet = st.selectbox("Outlet", outlets)
    with col_f3:
        agg_by = st.selectbox("Aggregate by", ["Week", "Month"])

    # ── Filter & aggregate ────────────────────────────────────────────────────
    df = forecast.copy()
    if sel_cat != "All":
        df = df[df["Category"] == sel_cat]
    if sel_outlet != "All (aggregated)":
        df = df[df["Outlet"] == sel_outlet]

    if agg_by == "Month":
        df["period"] = df["Week Start"].dt.to_period("M").dt.to_timestamp()
    else:
        df["period"] = df["Week Start"]

    df_agg = (
        df.groupby("period")[["actual_qty", "predicted_qty", "predicted_order_qty"]]
        .sum()
        .reset_index()
    )

    # ── KPI metrics ───────────────────────────────────────────────────────────
    total_actual    = df["actual_qty"].sum()
    total_predicted = df["predicted_qty"].sum()
    wmape = (
        (df["actual_qty"] - df["predicted_qty"]).abs().sum()
        / df["actual_qty"].replace(0, float("nan")).sum()
        * 100
    )
    bias = (df["predicted_qty"].sum() - df["actual_qty"].sum()) / df["actual_qty"].replace(0, float("nan")).sum() * 100

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Actual Qty",    f"{total_actual:,.0f}")
    m2.metric("Total Predicted Qty", f"{total_predicted:,.0f}")
    m3.metric("WMAPE",  f"{wmape:.1f}%",  delta=f"{wmape - 15:.1f}pp vs 15% target", delta_color="inverse")
    m4.metric("Forecast Bias", f"{bias:+.1f}%", delta_color="inverse")

    # ── Line chart ────────────────────────────────────────────────────────────
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df_agg["period"], y=df_agg["actual_qty"],
        name="Actual",    mode="lines+markers",
        line=dict(color=ACCENT, width=2), marker=dict(size=5),
    ))
    fig.add_trace(go.Scatter(
        x=df_agg["period"], y=df_agg["predicted_qty"],
        name="Predicted", mode="lines+markers",
        line=dict(color=PRIMARY, width=2, dash="dash"), marker=dict(size=5),
    ))
    fig.add_trace(go.Bar(
        x=df_agg["period"], y=df_agg["predicted_order_qty"],
        name="Suggested Order Qty",
        marker_color="rgba(0,48,135,0.15)", yaxis="y2",
    ))
    fig.update_layout(
        yaxis=dict(title="Sales Qty"),
        yaxis2=dict(title="Order Qty", overlaying="y", side="right", showgrid=False),
        legend=dict(orientation="h", y=1.08),
        hovermode="x unified",
        height=420,
        margin=dict(t=20, b=40),
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── Raw data table ────────────────────────────────────────────────────────
    with st.expander("Show raw data"):
        st.dataframe(df_agg.rename(columns={"period": "Period"}).style.format({
            "actual_qty":           "{:,.0f}",
            "predicted_qty":        "{:,.1f}",
            "predicted_order_qty":  "{:,.0f}",
        }), use_container_width=True)

    # ── Error distribution ────────────────────────────────────────────────────
    st.subheader("Error Distribution by Category")
    cat_wmape = (
        forecast.groupby("Category")
        .apply(lambda g: (g["actual_qty"] - g["predicted_qty"]).abs().sum()
               / g["actual_qty"].replace(0, float("nan")).sum() * 100, include_groups=False)
        .reset_index(name="WMAPE (%)")
        .sort_values("WMAPE (%)")
    )
    fig2 = px.bar(
        cat_wmape, x="Category", y="WMAPE (%)",
        color="WMAPE (%)", color_continuous_scale="RdYlGn_r",
        text_auto=".1f", height=320,
    )
    fig2.add_hline(y=15, line_dash="dash", line_color="gray",
                   annotation_text="15% target", annotation_position="top right")
    fig2.update_layout(margin=dict(t=20, b=40), coloraxis_showscale=False)
    st.plotly_chart(fig2, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — ORDER RECOMMENDATIONS
# ═══════════════════════════════════════════════════════════════════════════════
elif page == PAGES[1]:
    st.title("📦 Order Recommendations")

    tab1, tab2, tab3, tab4, tab5 = st.tabs(["Monthly Summary", "Weekly by Category", "Weekly by Category × Brand", "MOH by Outlet", "Order by Category × Outlet"])

    # ── Monthly summary ───────────────────────────────────────────────────────
    with tab1:
        sel_cat2 = st.selectbox("Category", ["All"] + sorted(order_rec["Category"].unique().tolist()))
        df_or = order_rec if sel_cat2 == "All" else order_rec[order_rec["Category"] == sel_cat2]

        # KPI row
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Forecasted Demand", f"{df_or['monthly_demand'].sum():,.0f}")
        c2.metric("Total Actual Sales",      f"{df_or['actual_qty'].sum():,.0f}")
        c3.metric("Avg On-Hand Stock",       f"{df_or['on_hand_qty'].mean():,.0f}")
        c4.metric("Total Enhanced Order",    f"{df_or['enhanced_order_qty'].sum():,.0f}")

        # Grouped bar
        fig3 = px.bar(
            df_or, x="year_month", y=["monthly_demand","actual_qty","enhanced_order_qty"],
            barmode="group", color_discrete_sequence=[PRIMARY, ACCENT, "#17becf"],
            labels={"value": "Qty", "year_month": "Month", "variable": "Metric"},
            height=350,
            facet_col="Category" if sel_cat2 == "All" else None,
        )
        fig3.update_layout(legend_title_text="", margin=dict(t=20, b=40))
        st.plotly_chart(fig3, use_container_width=True)

        st.dataframe(
            df_or.style.format({c: "{:,.0f}" for c in df_or.select_dtypes("number").columns}),
            use_container_width=True,
        )

    # ── Weekly by category ────────────────────────────────────────────────────
    with tab2:
        cats_wk = sorted(order_cat["Category"].unique().tolist())
        sel_cat_wk = st.selectbox("Category ", cats_wk, key="wk_cat")
        df_wk = order_cat[order_cat["Category"] == sel_cat_wk]

        fig4 = go.Figure()
        fig4.add_trace(go.Scatter(x=df_wk["week_start"], y=df_wk["predicted_qty"],
                                  name="Predicted Demand", line=dict(color=PRIMARY, width=2)))
        fig4.add_trace(go.Bar(x=df_wk["week_start"], y=df_wk["order_qty"],
                              name="Order Qty", marker_color=ACCENT, opacity=0.6))
        fig4.add_trace(go.Scatter(x=df_wk["week_start"], y=df_wk["on_hand_qty"],
                                  name="On-Hand Stock", line=dict(color="#2ca02c", dash="dot", width=1.5)))
        fig4.update_layout(
            yaxis_title="Qty", hovermode="x unified", height=380,
            legend=dict(orientation="h", y=1.08), margin=dict(t=20, b=40),
        )
        st.plotly_chart(fig4, use_container_width=True)
        st.dataframe(
            df_wk.style.format({c: "{:,.0f}" for c in df_wk.select_dtypes("number").columns}),
            use_container_width=True,
        )

    # ── Weekly by category × brand ────────────────────────────────────────────
    with tab3:
        cats_br = sorted(order_brand["Category"].unique().tolist())
        sel_cat_br = st.selectbox("Category  ", cats_br, key="br_cat")
        df_br = order_brand[order_brand["Category"] == sel_cat_br]

        brands = sorted(df_br["Brand"].unique().tolist())
        sel_brands = st.multiselect("Brand(s)", brands, default=brands[:5] if len(brands) > 5 else brands)
        df_br = df_br[df_br["Brand"].isin(sel_brands)] if sel_brands else df_br

        fig5 = px.bar(
            df_br, x="week_start", y="order_qty", color="Brand",
            labels={"week_start": "Week", "order_qty": "Suggested Order Qty"},
            height=380, barmode="stack",
        )
        fig5.update_layout(legend=dict(orientation="h", y=1.08), margin=dict(t=20, b=40))
        st.plotly_chart(fig5, use_container_width=True)
        st.dataframe(
            df_br.style.format({c: "{:,.0f}" for c in df_br.select_dtypes("number").columns}),
            use_container_width=True,
        )

    # ── MOH by outlet ───────────────────────────────────────────────────────
    with tab4:
        cats_out = ["All"] + sorted(order_outlet["Category"].dropna().unique().tolist())
        outlets_out = ["All"] + sorted(order_outlet["Outlet"].dropna().unique().tolist())
        months_out = ["All"] + sorted(order_outlet["forecast_month_label"].dropna().unique().tolist())

        col_out1, col_out2, col_out3 = st.columns(3)
        with col_out1:
            sel_cat_out = st.selectbox("Category   ", cats_out, key="out_cat")
        with col_out2:
            outlet_pool = outlets_out
            if sel_cat_out != "All":
                outlet_pool = ["All"] + sorted(
                    order_outlet.loc[order_outlet["Category"] == sel_cat_out, "Outlet"].dropna().unique().tolist()
                )
            sel_outlet_out = st.selectbox("Outlet", outlet_pool, key="out_outlet")
        with col_out3:
            sel_month_out = st.selectbox("Forecast Month", months_out, key="out_month")

        df_out = order_outlet.copy()
        if sel_cat_out != "All":
            df_out = df_out[df_out["Category"] == sel_cat_out]
        if sel_outlet_out != "All":
            df_out = df_out[df_out["Outlet"] == sel_outlet_out]
        if sel_month_out != "All":
            df_out = df_out[df_out["forecast_month_label"] == sel_month_out]

        df_out = df_out.copy()
        df_out["reorder_flag"] = df_out["order_qty"].gt(0).map({True: "Raise Order", False: "No Order"})

        c_out1, c_out2, c_out3, c_out4 = st.columns(4)
        c_out1.metric("Rows", f"{len(df_out):,}")
        c_out2.metric("Predicted Demand", f"{df_out['predicted_qty'].sum():,.0f}")
        c_out3.metric("Average MOH", f"{df_out['MOH'].mean():.1f}" if len(df_out) else "0.0")
        c_out4.metric("Rows Needing Order", f"{df_out['order_qty'].gt(0).sum():,}")

        fig_out = px.bar(
            df_out.sort_values("order_qty", ascending=False).head(20),
            x="Outlet",
            y="order_qty",
            color="reorder_flag",
            text_auto=True,
            hover_data=["Category", "forecast_month_label", "predicted_qty", "on_hand_qty", "incoming_qty", "MOH"],
            color_discrete_map={"Raise Order": ACCENT, "No Order": "#9aa5b1"},
            labels={"order_qty": "Suggested Order Qty", "forecast_month_label": "Forecast Month"},
            title="Top Outlet Rows by Suggested Order Qty",
            height=360,
        )
        fig_out.update_layout(margin=dict(t=50, b=40), legend_title_text="")
        st.plotly_chart(fig_out, use_container_width=True)

        st.dataframe(
            df_out[[
                "Category", "Outlet", "forecast_month_label", "predicted_qty",
                "on_hand_qty", "incoming_qty", "net_demand", "MOH", "order_qty", "reorder_flag"
            ]].rename(columns={"forecast_month_label": "Forecast Month", "reorder_flag": "Action"}).style.format({
                "predicted_qty": "{:,.0f}",
                "on_hand_qty": "{:,.0f}",
                "incoming_qty": "{:,.0f}",
                "net_demand": "{:,.1f}",
                "MOH": "{:,.2f}",
                "order_qty": "{:,.0f}",
            }),
            use_container_width=True,
            height=min(650, 40 + len(df_out) * 35),
        )

    # ── Order by Category × Outlet (weekly) ─────────────────────────────────
    with tab5:
        col_co1, col_co2 = st.columns(2)
        with col_co1:
            cats_co = ["All"] + sorted(order_cat_outlet["Category"].dropna().unique().tolist())
            sel_cat_co = st.selectbox("Category    ", cats_co, key="co_cat")
        with col_co2:
            outlet_pool_co = ["All"] + sorted(order_cat_outlet["Outlet"].dropna().unique().tolist())
            if sel_cat_co != "All":
                outlet_pool_co = ["All"] + sorted(
                    order_cat_outlet.loc[order_cat_outlet["Category"] == sel_cat_co, "Outlet"]
                    .dropna().unique().tolist()
                )
            sel_outlet_co = st.selectbox("Outlet ", outlet_pool_co, key="co_outlet")

        df_co = order_cat_outlet.copy()
        if sel_cat_co != "All":
            df_co = df_co[df_co["Category"] == sel_cat_co]
        if sel_outlet_co != "All":
            df_co = df_co[df_co["Outlet"] == sel_outlet_co]

        df_co["reorder_flag"] = df_co["order_qty"].gt(0).map({True: "Raise Order", False: "No Order"})

        co1, co2, co3, co4 = st.columns(4)
        co1.metric("Total Rows",            f"{len(df_co):,}")
        co2.metric("Total Predicted Qty",   f"{df_co['predicted_qty'].sum():,.0f}")
        co3.metric("Total Net Demand",      f"{df_co['net_demand'].sum():,.0f}")
        co4.metric("Total Order Qty",       f"{df_co['order_qty'].sum():,.0f}")

        # Stacked bar: order_qty by Outlet, coloured by Category
        fig_co = px.bar(
            df_co[df_co["order_qty"] > 0].sort_values("order_qty", ascending=False),
            x="Outlet", y="order_qty", color="Category",
            text_auto=True, barmode="stack",
            hover_data=["predicted_qty", "on_hand_qty", "incoming_qty", "net_demand"],
            labels={"order_qty": "Suggested Order Qty"},
            title="Suggested Order Qty by Outlet (rows with order > 0)",
            height=380,
        )
        fig_co.update_layout(legend=dict(orientation="h", y=1.08), margin=dict(t=50, b=40))
        st.plotly_chart(fig_co, use_container_width=True)

        st.dataframe(
            df_co.style.format({
                "predicted_qty": "{:,.0f}",
                "on_hand_qty":   "{:,.0f}",
                "incoming_qty":  "{:,.0f}",
                "net_demand":    "{:,.1f}",
                "order_qty":     "{:,.0f}",
            }),
            use_container_width=True,
            height=min(650, 40 + len(df_co) * 35),
        )


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — FEATURE INTELLIGENCE
# ═══════════════════════════════════════════════════════════════════════════════
elif page == PAGES[2]:
    st.title("🏆 Feature Intelligence")

    tab_int, tab_ext, tab_rec = st.tabs(["Internal Features", "External / Calendar", "Recommended Set"])

    # ── Internal features ─────────────────────────────────────────────────────
    with tab_int:
        st.markdown("Four-method importance ranking across all engineered features.")

        top_n = st.slider("Show top N features", 10, len(feat_rank), 20)
        methods = ["pearson_abs_r", "mutual_info", "tree_importance", "perm_importance"]
        methods_existing = [m for m in methods if m in feat_rank.columns]

        df_top = feat_rank.nsmallest(top_n, "rank_pearson") if "rank_pearson" in feat_rank.columns else feat_rank.head(top_n)
        df_top = df_top.copy()

        fig6 = go.Figure()
        colours = [PRIMARY, ACCENT, "#2ca02c", "#ff7f0e"]
        for col, colour in zip(methods_existing, colours):
            label = col.replace("_abs_r","").replace("_importance","").replace("_"," ").title()
            fig6.add_trace(go.Bar(
                y=df_top["feature"], x=df_top[col],
                name=label, orientation="h", marker_color=colour, opacity=0.8,
            ))
        fig6.update_layout(
            barmode="group", height=max(350, top_n * 26),
            yaxis=dict(autorange="reversed"),
            xaxis_title="Score", legend=dict(orientation="h", y=1.02),
            margin=dict(t=20, b=40, l=200),
        )
        st.plotly_chart(fig6, use_container_width=True)

        with st.expander("Full feature ranking table"):
            show_cols = ["feature"] + methods_existing + [c for c in ["tier", "consensus_rank", "avg_pctile"] if c in feat_rank.columns]
            st.dataframe(feat_rank[show_cols], use_container_width=True)

    # ── External features ─────────────────────────────────────────────────────
    with tab_ext:
        st.markdown("External / calendar features ranked by the same four methods.")

        if "family" in ext_rank.columns:
            families = ["All"] + sorted(ext_rank["family"].dropna().unique().tolist())
            sel_fam = st.selectbox("Feature Family", families)
            df_ext = ext_rank if sel_fam == "All" else ext_rank[ext_rank["family"] == sel_fam]
        else:
            df_ext = ext_rank

        ext_methods = [m for m in ["pearson_abs_r","mutual_info","tree_importance","perm_importance"] if m in df_ext.columns]
        fig7 = px.bar(
            df_ext.sort_values("avg_pctile", ascending=False).head(20),
            y="feature", x=ext_methods,
            orientation="h", barmode="group",
            color_discrete_sequence=[PRIMARY, ACCENT, "#2ca02c", "#ff7f0e"],
            labels={"value": "Score", "variable": "Method"},
            height=500,
        )
        fig7.update_layout(yaxis=dict(autorange="reversed"), margin=dict(t=20, b=40, l=200))
        st.plotly_chart(fig7, use_container_width=True)

        with st.expander("Full external feature table"):
            st.dataframe(df_ext, use_container_width=True)

    # ── Recommended set ───────────────────────────────────────────────────────
    with tab_rec:
        st.markdown("Consensus-recommended features after cross-method voting.")

        for tier in ["Tier 1", "Tier 2", "Tier 3"]:
            subset = rec_feat[rec_feat["tier"] == tier] if "tier" in rec_feat.columns else pd.DataFrame()
            if subset.empty:
                continue
            colour = TIER_COLOURS.get(tier, PRIMARY)
            st.markdown(f"#### :{colour.lstrip('#')}[{tier}]  —  {len(subset)} features")
            fig8 = px.bar(
                subset.sort_values("avg_pctile", ascending=False),
                x="feature", y="avg_pctile",
                color_discrete_sequence=[colour],
                labels={"avg_pctile": "Avg Percentile Score", "feature": "Feature"},
                height=280,
                text_auto=".2f",
            )
            fig8.update_layout(margin=dict(t=10, b=40))
            st.plotly_chart(fig8, use_container_width=True)

        with st.expander("Full recommended features table"):
            st.dataframe(rec_feat, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — DEMAND PATTERNS
# ═══════════════════════════════════════════════════════════════════════════════
elif page == PAGES[3]:
    st.title("🔍 Demand Patterns")
    st.markdown(
        "SKU-level demand classification using ADI/CV² framework  "
        "(Smooth · Erratic · Intermittent · Lumpy)."
    )

    # ── Filters ───────────────────────────────────────────────────────────────
    col_p1, col_p2, col_p3 = st.columns(3)
    with col_p1:
        divs = ["All"] + sorted(patterns["Division"].dropna().unique().tolist()) if "Division" in patterns.columns else ["All"]
        sel_div = st.selectbox("Division", divs)
    with col_p2:
        genders = ["All"] + sorted(patterns["Gender"].dropna().unique().tolist())
        sel_gender = st.selectbox("Gender", genders)
    with col_p3:
        pbands = ["All"] + sorted(patterns["price_band"].dropna().unique().tolist())
        sel_pband = st.selectbox("Price Band", pbands)

    df_pat = patterns.copy()
    if sel_div    != "All" and "Division" in df_pat.columns: df_pat = df_pat[df_pat["Division"]    == sel_div]
    if sel_gender != "All":  df_pat = df_pat[df_pat["Gender"]     == sel_gender]
    if sel_pband  != "All":  df_pat = df_pat[df_pat["price_band"] == sel_pband]

    # ── KPI row ────────────────────────────────────────────────────────────────
    pat_counts = df_pat["pattern"].value_counts()
    total_skus = len(df_pat)
    pct_smooth = pat_counts.get("Smooth", 0) / total_skus * 100

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total SKUs", f"{total_skus:,}")
    k2.metric("Smooth",       f"{pat_counts.get('Smooth',0):,}",       f"{pat_counts.get('Smooth',0)/total_skus*100:.0f}%")
    k3.metric("Erratic",      f"{pat_counts.get('Erratic',0):,}",      f"{pat_counts.get('Erratic',0)/total_skus*100:.0f}%")
    k4.metric("Intermittent", f"{pat_counts.get('Intermittent',0):,}", f"{pat_counts.get('Intermittent',0)/total_skus*100:.0f}%")
    k5.metric("Lumpy",        f"{pat_counts.get('Lumpy',0):,}",        f"{pat_counts.get('Lumpy',0)/total_skus*100:.0f}%")

    # ── Charts ─────────────────────────────────────────────────────────────────
    col_l, col_r = st.columns(2)

    with col_l:
        st.subheader("Pattern Mix")
        pie_df = pat_counts.reset_index()
        pie_df.columns = ["pattern", "count"]
        fig_pie = px.pie(
            pie_df, names="pattern", values="count",
            color="pattern",
            color_discrete_map=PATTERN_COLOURS,
            hole=0.4, height=350,
        )
        fig_pie.update_traces(textposition="outside", textinfo="percent+label")
        fig_pie.update_layout(showlegend=False, margin=dict(t=20, b=20))
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_r:
        st.subheader("Pattern by Gender")
        grp = df_pat.groupby(["Gender", "pattern"]).size().reset_index(name="count")
        fig_stack = px.bar(
            grp, x="Gender", y="count", color="pattern",
            color_discrete_map=PATTERN_COLOURS,
            barmode="stack", height=350,
            labels={"count": "SKU Count"},
        )
        fig_stack.update_layout(legend_title_text="Pattern", margin=dict(t=20, b=40))
        st.plotly_chart(fig_stack, use_container_width=True)

    # ── ADI vs CV² scatter ─────────────────────────────────────────────────────
    st.subheader("ADI vs CV² Classification Space")
    fig_sc = px.scatter(
        df_pat, x="ADI", y="CV2",
        color="pattern", color_discrete_map=PATTERN_COLOURS,
        hover_data=["Subcate", "Gender", "price_band"],
        opacity=0.7, height=420,
        labels={"ADI": "Average Demand Interval (ADI)", "CV2": "Coefficient of Variation² (CV²)"},
    )
    # Quadrant lines
    fig_sc.add_vline(x=1.32, line_dash="dash", line_color="gray", annotation_text="ADI = 1.32")
    fig_sc.add_hline(y=0.49, line_dash="dash", line_color="gray", annotation_text="CV² = 0.49")
    fig_sc.update_layout(margin=dict(t=20, b=40))
    st.plotly_chart(fig_sc, use_container_width=True)

    # ── Price band breakdown ────────────────────────────────────────────────────
    st.subheader("Pattern by Price Band")
    grp2 = df_pat.groupby(["price_band", "pattern"]).size().reset_index(name="count")
    fig_pb = px.bar(
        grp2, x="price_band", y="count", color="pattern",
        color_discrete_map=PATTERN_COLOURS,
        barmode="stack", height=320,
        labels={"count": "SKU Count", "price_band": "Price Band"},
    )
    fig_pb.update_layout(legend_title_text="Pattern", margin=dict(t=20, b=40))
    st.plotly_chart(fig_pb, use_container_width=True)

    with st.expander("Full classification table"):
        st.dataframe(df_pat, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 5 — LEAKAGE AUDIT
# ═══════════════════════════════════════════════════════════════════════════════
elif page == PAGES[4]:
    st.title("🔒 Feature Leakage Audit")
    st.markdown(
        "Every engineered feature reviewed for data leakage risk. "
        "All features marked GREEN are safe for production use."
    )

    # ── Summary badges ────────────────────────────────────────────────────────
    risk_counts = leakage["risk"].value_counts()
    b1, b2, b3 = st.columns(3)
    b1.metric("🟢 GREEN (No Leakage)", risk_counts.get("GREEN", 0))
    b2.metric("🟡 AMBER (Review)",     risk_counts.get("AMBER", 0))
    b3.metric("🔴 RED (Leakage Risk)", risk_counts.get("RED",   0))

    # ── Filter ────────────────────────────────────────────────────────────────
    risk_filter = st.multiselect(
        "Filter by risk level",
        ["GREEN", "AMBER", "RED"],
        default=["GREEN", "AMBER", "RED"],
    )
    df_lk = leakage[leakage["risk"].isin(risk_filter)] if risk_filter else leakage

    # ── Styled table ──────────────────────────────────────────────────────────
    def _colour_risk(val):
        c = RISK_COLOURS.get(val, "black")
        return f"color: {c}; font-weight: bold"

    styled = df_lk.style.applymap(_colour_risk, subset=["risk"])
    st.dataframe(styled, use_container_width=True, height=min(600, 40 + len(df_lk) * 36))

    # ── Donut chart ───────────────────────────────────────────────────────────
    rc = leakage["risk"].value_counts().reset_index()
    rc.columns = ["risk", "count"]
    fig_lk = px.pie(
        rc, names="risk", values="count",
        color="risk",
        color_discrete_map={"GREEN": "#28a745", "AMBER": "#ffc107", "RED": "#dc3545"},
        hole=0.5, height=320,
    )
    fig_lk.update_layout(margin=dict(t=20, b=20))
    st.plotly_chart(fig_lk, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 6 — AGENT PIPELINE
# ═══════════════════════════════════════════════════════════════════════════════
elif page == PAGES[5]:
    st.title("🤖 Agent Pipeline — Forecast Analysis")
    st.markdown(
        "Multi-agent analysis: **Agent B** validates forecasts · "
        "**Agent C** explains SHAP drivers · **Agent D** recommends orders."
    )

    validated_df, explained_df, order_df = load_agent_outputs()

    # ── No data guard ─────────────────────────────────────────────────────────
    if validated_df is None and explained_df is None and order_df is None:
        st.warning(
            "No agent pipeline outputs found.  "
            "Run the notebook and save the dataframes first:",
            icon="⚠️",
        )
        st.code(
            """import os
os.makedirs('output/agent_pipeline', exist_ok=True)
validated_df.to_csv('output/agent_pipeline/validated_df.csv', index=False)
explained_df.to_csv('output/agent_pipeline/explained_df.csv', index=False)
order_df.to_csv('output/agent_pipeline/order_df.csv', index=False)""",
            language="python",
        )
        st.stop()

    tab_b, tab_c, tab_d = st.tabs(
        ["🛡️ Agent B — Validator", "💬 Agent C — Explainer", "📋 Agent D — Order Recommender"]
    )

    # ── AGENT B ───────────────────────────────────────────────────────────────
    with tab_b:
        if validated_df is None:
            st.info("validated_df.csv not found in output/agent_pipeline/.")
        else:
            st.subheader("Forecast Validation Results")

            # KPI row
            status_col = "validation_status" if "validation_status" in validated_df.columns else "status"
            counts = validated_df[status_col].value_counts() if status_col in validated_df.columns else pd.Series(dtype=int)
            kb1, kb2, kb3, kb4 = st.columns(4)
            kb1.metric("Total Rows", f"{len(validated_df):,}")
            kb2.metric("✅ Approved", f"{counts.get('approved', 0):,}")
            kb3.metric("⚠️ Flagged",  f"{counts.get('flagged', 0):,}")
            kb4.metric("❌ Rejected", f"{counts.get('rejected', 0):,}")

            # Status breakdown chart
            if status_col in validated_df.columns:
                status_df = counts.reset_index()
                status_df.columns = ["Status", "Count"]
                colour_map = {"approved": "#28a745", "flagged": "#ffc107", "rejected": "#dc3545"}
                fig_b1 = px.pie(
                    status_df, names="Status", values="Count",
                    color="Status", color_discrete_map=colour_map,
                    hole=0.5, height=280,
                )
                fig_b1.update_traces(textinfo="label+percent", textposition="outside")
                fig_b1.update_layout(showlegend=False, margin=dict(t=10, b=10))

                col_pie, col_bar = st.columns([1, 2])
                with col_pie:
                    st.plotly_chart(fig_b1, use_container_width=True)

                with col_bar:
                    # Forecasted qty by status
                    qty_col = next((c for c in ["forecasted_qty", "predicted_qty", "forecasted_value"] if c in validated_df.columns), None)
                    group_col = next((c for c in ["category", "outlet_id"] if c in validated_df.columns), None)
                    if qty_col and group_col:
                        grp_b = validated_df.groupby([group_col, status_col])[qty_col].sum().reset_index()
                        fig_b2 = px.bar(
                            grp_b, x=group_col, y=qty_col, color=status_col,
                            color_discrete_map=colour_map,
                            barmode="stack",
                            labels={qty_col: "Forecasted Qty", group_col: group_col.replace("_", " ").title()},
                            height=280,
                        )
                        fig_b2.update_layout(legend_title_text="Status", margin=dict(t=10, b=40))
                        st.plotly_chart(fig_b2, use_container_width=True)

            # Filtered detail table
            st.markdown("**Detail table**")
            status_filter = st.multiselect(
                "Filter by status",
                ["approved", "flagged", "rejected"],
                default=["flagged", "rejected"],
                key="b_status_filter",
            )
            df_b_show = validated_df[validated_df[status_col].isin(status_filter)] if status_filter else validated_df

            def _style_status(val):
                return {
                    "approved": "color: #28a745; font-weight:bold",
                    "flagged":  "color: #e6a817; font-weight:bold",
                    "rejected": "color: #dc3545; font-weight:bold",
                }.get(str(val), "")

            st.dataframe(
                df_b_show.style.applymap(_style_status, subset=[status_col]),
                use_container_width=True,
                height=min(500, 40 + len(df_b_show) * 35),
            )

    # ── AGENT C ───────────────────────────────────────────────────────────────
    with tab_c:
        if explained_df is None:
            st.info("explained_df.csv not found in output/agent_pipeline/.")
        else:
            st.subheader("SHAP Narratives")

            # Filters
            group_col_c = next((c for c in ["category", "outlet_id"] if c in explained_df.columns), None)
            week_col_c  = next((c for c in ["forecast_week", "week"] if c in explained_df.columns), None)

            fc1, fc2 = st.columns([2, 2])
            with fc1:
                if group_col_c:
                    groups = sorted(explained_df[group_col_c].dropna().unique().tolist())
                    sel_groups = st.multiselect(
                        group_col_c.replace("_", " ").title(),
                        groups,
                        default=groups[:min(5, len(groups))],
                        key="c_group_filter",
                    )
                    df_c = explained_df[explained_df[group_col_c].isin(sel_groups)] if sel_groups else explained_df
                else:
                    df_c = explained_df
            with fc2:
                if week_col_c:
                    weeks = sorted(explained_df[week_col_c].dropna().unique().tolist())
                    sel_weeks = st.multiselect(
                        "Forecast Week",
                        weeks,
                        default=weeks,
                        key="c_week_filter",
                    )
                    if sel_weeks:
                        df_c = df_c[df_c[week_col_c].isin(sel_weeks)]

            # Narrative cards
            status_col_c = "validation_status" if "validation_status" in df_c.columns else None
            qty_col_c = next((c for c in ["forecasted_qty", "predicted_qty"] if c in df_c.columns), None)
            status_icon = {"approved": "✅", "flagged": "⚠️", "rejected": "❌"}
            status_bg   = {"approved": "#d4edda", "flagged": "#fff3cd", "rejected": "#f8d7da"}
            status_border = {"approved": "#28a745", "flagged": "#ffc107", "rejected": "#dc3545"}

            for _, row in df_c.iterrows():
                label     = str(row.get(group_col_c, "")) if group_col_c else ""
                week_val  = str(row.get(week_col_c, "")) if week_col_c else ""
                status    = str(row.get(status_col_c, "approved")) if status_col_c else "approved"
                qty       = f"{row[qty_col_c]:,.0f} units" if qty_col_c else ""
                narrative = str(row.get("narrative", ""))
                flag_note = str(row.get("flag_commentary", "")) if row.get("flag_commentary") else ""

                bg    = status_bg.get(status, "#f8f9fa")
                bdr   = status_border.get(status, "#dee2e6")
                icon  = status_icon.get(status, "")

                week_badge = (
                    f'<span style="background:#e8ecf7;color:#003087;font-size:0.78rem;'
                    f'font-weight:600;padding:2px 8px;border-radius:12px;margin-left:8px;">'
                    f'📅 {week_val}</span>'
                ) if week_val else ""

                card_html = f"""
<div style="background:{bg};border-left:5px solid {bdr};border-radius:8px;
             padding:14px 18px;margin-bottom:12px;">
  <div style="display:flex;justify-content:space-between;align-items:center;">
    <span style="font-size:1.05rem;font-weight:700;color:#1a1a2e;">{icon} {label}{week_badge}</span>
    <span style="font-size:0.85rem;color:#555;">{qty}</span>
  </div>
  <p style="margin:8px 0 4px;color:#333;line-height:1.5;">{narrative}</p>
  {'<p style="margin:4px 0 0;font-size:0.82rem;color:#8B0000;">⚑ ' + flag_note + '</p>' if flag_note else ''}
</div>"""
                st.markdown(card_html, unsafe_allow_html=True)

            st.markdown("---")
            with st.expander("Raw explained_df table"):
                st.dataframe(df_c, use_container_width=True)

    # ── AGENT D ───────────────────────────────────────────────────────────────
    with tab_d:
        if order_df is None:
            st.info("order_df.csv not found in output/agent_pipeline/.")
        else:
            st.subheader("Monthly Order Recommendations")

            # KPI row
            flag_col = "order_flag" if "order_flag" in order_df.columns else None
            urgency_col = "urgency" if "urgency" in order_df.columns else None
            order_qty_col = "order_qty" if "order_qty" in order_df.columns else None
            moh_col = "MOH" if "MOH" in order_df.columns else None

            kd1, kd2, kd3, kd4 = st.columns(4)
            kd1.metric("Total Rows", f"{len(order_df):,}")
            if flag_col:
                kd2.metric("🔴 Need Order", f"{(order_df[flag_col] == '🔴 ORDER').sum():,}")
                kd3.metric("✅ OK / Over",  f"{(order_df[flag_col] != '🔴 ORDER').sum():,}")
            if order_qty_col:
                kd4.metric("Total Units to Order", f"{order_df[order_qty_col].sum():,.0f}")

            # MOH gauge chart + urgency breakdown
            col_d1, col_d2 = st.columns(2)

            with col_d1:
                if urgency_col:
                    urg_counts = order_df[urgency_col].value_counts().reset_index()
                    urg_counts.columns = ["Urgency", "Count"]
                    urg_colour = {
                        "critical":  "#dc3545",
                        "high":      "#fd7e14",
                        "medium":    "#ffc107",
                        "low":       "#20c997",
                        "healthy":   "#28a745",
                        "overstock": "#6f42c1",
                    }
                    fig_d1 = px.bar(
                        urg_counts, x="Urgency", y="Count",
                        color="Urgency", color_discrete_map=urg_colour,
                        text_auto=True, height=300,
                        title="Rows by Urgency",
                    )
                    fig_d1.update_layout(
                        showlegend=False, margin=dict(t=40, b=40),
                        xaxis_title="", yaxis_title="Category × Month Rows",
                    )
                    st.plotly_chart(fig_d1, use_container_width=True)

            with col_d2:
                if moh_col and "category" in order_df.columns:
                    fig_d2 = px.bar(
                        order_df.sort_values(moh_col),
                        x="category", y=moh_col,
                        color=moh_col,
                        color_continuous_scale="RdYlGn",
                        text_auto=".1f",
                        height=300,
                        title="Months-on-Hand (MOH) by Category",
                    )
                    fig_d2.add_hline(y=6, line_dash="dash", line_color="navy",
                                     annotation_text="Target MOH = 6")
                    fig_d2.update_layout(
                        coloraxis_showscale=False,
                        margin=dict(t=40, b=40),
                        xaxis_title="", yaxis_title="MOH",
                    )
                    st.plotly_chart(fig_d2, use_container_width=True)

            # Order recommendation cards
            st.markdown("### Order Cards")
            cat_filter_d = st.multiselect(
                "Filter category",
                sorted(order_df["category"].dropna().unique().tolist()) if "category" in order_df.columns else [],
                key="d_cat_filter",
            )
            df_d = order_df[order_df["category"].isin(cat_filter_d)] if cat_filter_d else order_df

            urg_icon = {
                "critical":  "🔴", "high": "🟠", "medium": "🟡",
                "low": "🟢",  "healthy": "✅", "overstock": "⚠️",
            }
            urg_bg = {
                "critical":  "#f8d7da", "high": "#fde5cc", "medium": "#fff3cd",
                "low":       "#d4edda", "healthy": "#d4edda", "overstock": "#e2d9f3",
            }
            urg_border = {
                "critical":  "#dc3545", "high": "#fd7e14", "medium": "#ffc107",
                "low":       "#20c997", "healthy": "#28a745", "overstock": "#6f42c1",
            }

            cols_per_row = 2
            rows_iter = [df_d.iloc[i:i+cols_per_row] for i in range(0, len(df_d), cols_per_row)]

            for chunk in rows_iter:
                cols = st.columns(cols_per_row)
                for col_widget, (_, row) in zip(cols, chunk.iterrows()):
                    urg = str(row.get("urgency", "low"))
                    cat = str(row.get("category", ""))
                    month = str(row.get("order_month", ""))
                    pred = row.get("predicted_qty", 0)
                    on_hand = row.get("on_hand_qty", 0)
                    incoming = row.get("incoming_qty", 0)
                    moh = row.get("MOH", 0.0)
                    o_qty = row.get("order_qty", 0)
                    timing = row.get("timing", "")
                    reasoning = str(row.get("reasoning", "") or row.get("llm_reasoning", "") or "")
                    split = row.get("split_order", False)
                    split_detail = str(row.get("split_details", "") or "")

                    bg  = urg_bg.get(urg, "#f8f9fa")
                    bdr = urg_border.get(urg, "#dee2e6")
                    ico = urg_icon.get(urg, "")

                    split_html = (
                        f'<p style="margin:4px 0 0;font-size:0.8rem;color:#6f42c1;">✂️ {split_detail}</p>'
                        if split else ""
                    )
                    reasoning_html = (
                        f'<p style="margin:6px 0 0;font-size:0.83rem;color:#444;font-style:italic;">{reasoning}</p>'
                        if reasoning else ""
                    )

                    card = f"""
<div style="background:{bg};border-left:5px solid {bdr};border-radius:8px;
             padding:14px 16px;margin-bottom:10px;height:100%;">
  <div style="font-size:1rem;font-weight:700;margin-bottom:6px;">
    {ico} {cat} &nbsp;<span style="font-weight:400;font-size:0.87rem;color:#555;">| {month}</span>
  </div>
  <table style="width:100%;font-size:0.85rem;border-collapse:collapse;">
    <tr>
      <td style="padding:2px 6px 2px 0;color:#666;">Forecast</td>
      <td style="padding:2px 0;font-weight:600;">{pred:,.0f} units</td>
      <td style="padding:2px 6px 2px 12px;color:#666;">On-Hand</td>
      <td style="padding:2px 0;font-weight:600;">{on_hand:,.0f}</td>
    </tr>
    <tr>
      <td style="padding:2px 6px 2px 0;color:#666;">MOH</td>
      <td style="padding:2px 0;font-weight:600;">{moh:.1f}</td>
      <td style="padding:2px 6px 2px 12px;color:#666;">Incoming</td>
      <td style="padding:2px 0;font-weight:600;">{incoming:,.0f}</td>
    </tr>
    <tr>
      <td style="padding:4px 6px 2px 0;color:#333;font-weight:700;">Order Qty</td>
      <td style="padding:4px 0;font-size:1.05rem;font-weight:800;color:{bdr};">{o_qty:,}</td>
      <td style="padding:4px 6px 2px 12px;color:#666;">Timing</td>
      <td style="padding:4px 0;font-weight:600;">{timing}</td>
    </tr>
  </table>
  {split_html}
  {reasoning_html}
</div>"""
                    with col_widget:
                        st.markdown(card, unsafe_allow_html=True)

            st.markdown("---")
            with st.expander("Raw order_df table"):
                display_cols = [c for c in [
                    "category", "order_month", "predicted_qty", "on_hand_qty",
                    "incoming_qty", "gti_qty", "net_demand", "MOH",
                    "order_qty", "order_flag", "urgency", "timing",
                    "split_order", "validation_status",
                ] if c in order_df.columns]
                num_cols = order_df[display_cols].select_dtypes("number").columns.tolist()
                fmt = {c: "{:,.1f}" if c == "MOH" else "{:,.0f}" for c in num_cols}
                st.dataframe(
                    order_df[display_cols].style.format(fmt),
                    use_container_width=True,
                )

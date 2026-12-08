"""Streamlit dashboard for e-commerce return-risk management."""

import pickle
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.data import generate_orders, save_orders
from src.eda import build_eda_charts
from src.modeling import MODEL_PATH, train_and_evaluate
from src.risk import score_orders, suggest_action


ROOT_DIR = Path(__file__).resolve().parent
DATA_PATH = ROOT_DIR / "data" / "orders.csv"
PAGE_NAMES = [
    "Overview",
    "Risk Alerts",
    "Insights",
    "Predict a New Order",
]

CUSTOM_STYLES = """
<style>
:root {
    --ink: #172b3b;
    --muted: #6a7c8d;
    --brand: #16756e;
    --brand-dark: #0e5854;
    --line: #e3ebef;
    --surface: #ffffff;
    --canvas: #f4f7f8;
}

.stApp {
    background:
        radial-gradient(ellipse at 82% 0%, rgba(35, 138, 125, 0.075), transparent 34rem),
        var(--canvas);
    color: var(--ink);
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stMain"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background: rgba(255, 255, 255, 0.96);
    border-right: 1px solid var(--line);
}

[data-testid="stSidebar"] > div:first-child {
    background: transparent;
}

.sidebar-brand {
    align-items: center;
    border-bottom: 1px solid var(--line);
    display: flex;
    gap: 0.75rem;
    margin: 0.1rem 0 1.1rem;
    padding: 0.25rem 0 1rem;
}

.sidebar-brand-mark {
    align-items: center;
    background: linear-gradient(145deg, #16756e, #12485a);
    border-radius: 0.75rem;
    box-shadow: 0 5px 12px rgba(20, 108, 104, 0.18);
    color: #ffffff;
    display: flex;
    font-size: 0.78rem;
    font-weight: 800;
    height: 2.45rem;
    justify-content: center;
    letter-spacing: 0.04em;
    width: 2.45rem;
}

.sidebar-brand-title {
    color: var(--ink);
    font-size: 0.9rem;
    font-weight: 750;
}

.sidebar-brand-subtitle {
    color: var(--muted);
    font-size: 0.7rem;
    margin-top: 0.15rem;
}

[data-testid="stSidebar"] h2 {
    color: var(--ink);
    font-size: 1rem;
}

[data-testid="stSidebar"] [role="radiogroup"] {
    gap: 0.3rem;
}

[data-testid="stSidebar"] [role="radiogroup"] label {
    border-radius: 0.65rem;
    padding: 0.35rem 0.6rem;
}

[data-testid="stSidebar"] [role="radiogroup"] input {
    accent-color: var(--brand);
}

[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
    background: #e6f3f1;
    color: var(--brand-dark);
    font-weight: 650;
}

.stMainBlockContainer {
    padding-left: 2rem;
    padding-right: 2rem;
    padding-top: 1.25rem;
}

.hero {
    align-items: stretch;
    background:
        radial-gradient(circle at 88% 10%, rgba(115, 224, 193, 0.23), transparent 12rem),
        linear-gradient(118deg, #123b4c 0%, #145c61 52%, #16796f 100%);
    border-radius: 1.15rem;
    color: #ffffff;
    display: flex;
    justify-content: space-between;
    margin: 0 0 1.75rem;
    min-height: 170px;
    overflow: hidden;
    padding: 1.75rem 2rem;
    position: relative;
}

.stMainBlockContainer .stElementContainer:has(.hero),
.stMainBlockContainer .stElementContainer:has(.kpi-grid) {
    align-self: stretch;
    width: 100%;
}

.hero > div:first-child {
    flex: 1 1 auto;
    min-width: 0;
    position: relative;
    z-index: 1;
}

.hero .eyebrow {
    color: #b7e9dc;
    font-size: 0.72rem;
    font-weight: 750;
    letter-spacing: 0.15em;
    text-transform: uppercase;
}

.hero h1 {
    color: #ffffff;
    font-size: clamp(1.85rem, 3vw, 2.6rem);
    letter-spacing: -0.045em;
    line-height: 1.12;
    margin: 0.55rem 0;
}

.hero p {
    color: #e0eff0;
    font-size: 0.98rem;
    margin: 0;
}

.hero-summary {
    align-self: center;
    background: rgba(7, 42, 52, 0.28);
    border: 1px solid rgba(221, 255, 244, 0.2);
    border-radius: 1rem;
    color: #ffffff;
    min-width: 185px;
    padding: 1rem 1.15rem;
    position: relative;
    z-index: 1;
}

.hero-summary-label {
    color: #c4e6df;
    font-size: 0.69rem;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
}

.hero-summary-value {
    font-size: 1.65rem;
    font-weight: 800;
    letter-spacing: -0.035em;
    line-height: 1.25;
    margin-top: 0.3rem;
}

.hero-summary-note {
    color: #e0eff0;
    font-size: 0.78rem;
    margin-top: 0.2rem;
}

.section-heading {
    align-items: center;
    display: flex;
    gap: 0.85rem;
    margin: 0.2rem 0 1rem;
}

.section-mark {
    background: #e2f1ee;
    border: 1px solid #d5e9e4;
    border-radius: 0.7rem;
    flex: 0 0 auto;
    height: 0.7rem;
    width: 0.7rem;
}

.section-heading h2 {
    color: var(--ink);
    font-size: 1.3rem;
    font-weight: 750;
    letter-spacing: -0.025em;
    line-height: 1.2;
    margin: 0;
}

.section-heading p {
    color: var(--muted);
    font-size: 0.86rem;
    margin: 0.2rem 0 0;
}

.kpi-grid {
    display: grid;
    gap: 0.9rem;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    margin: 0.75rem 0 0.7rem;
}

.kpi-card {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 0.95rem;
    box-shadow: 0 8px 24px rgba(23, 42, 58, 0.045);
    min-width: 0;
    overflow: hidden;
    padding: 1.05rem 1.15rem;
    position: relative;
    transition: box-shadow 160ms ease, transform 160ms ease;
}

.kpi-card:hover {
    box-shadow: 0 12px 28px rgba(23, 42, 58, 0.09);
    transform: translateY(-2px);
}

.kpi-card::before {
    background: linear-gradient(180deg, #218a7b, #b5ddd3);
    content: "";
    inset: 0 auto 0 0;
    position: absolute;
    width: 3px;
}

.kpi-label {
    color: var(--muted);
    font-size: 0.8rem;
    font-weight: 650;
}

.kpi-value {
    color: var(--ink);
    font-size: clamp(1.35rem, 2vw, 1.85rem);
    font-weight: 800;
    letter-spacing: -0.045em;
    margin-top: 0.42rem;
    overflow-wrap: anywhere;
}

.kpi-card.risk::before {
    background: linear-gradient(180deg, #cf5947, #f1c0a9);
}

.kpi-card.risk .kpi-value {
    color: #b94f40;
}

.insight-note {
    background: #edf5f4;
    border: 1px solid #dcebe8;
    border-radius: 0.7rem;
    color: #365a5c;
    font-size: 0.85rem;
    line-height: 1.5;
    margin: 0.35rem 0 1rem;
    padding: 0.7rem 0.9rem;
}

.stMainBlockContainer h2 {
    color: var(--ink);
    font-size: 1.45rem;
    letter-spacing: -0.02em;
}

[data-testid="stPlotlyChart"],
[data-testid="stDataFrame"],
[data-testid="stForm"] {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 0.9rem;
    box-shadow: 0 5px 18px rgba(23, 42, 58, 0.035);
    padding: 0.35rem;
}

[data-testid="stPlotlyChart"] {
    overflow: hidden;
}

[data-testid="stButton"] button,
[data-testid="stFormSubmitButton"] button,
[data-testid="stDownloadButton"] button {
    border-radius: 0.65rem;
    font-weight: 650;
    min-height: 2.6rem;
    transition: transform 140ms ease, box-shadow 140ms ease;
}

[data-testid="stButton"] button:hover,
[data-testid="stFormSubmitButton"] button:hover,
[data-testid="stDownloadButton"] button:hover {
    box-shadow: 0 5px 14px rgba(20, 108, 104, 0.16);
    transform: translateY(-1px);
}

[data-testid="stFormSubmitButton"] button,
[data-testid="stDownloadButton"] button {
    background: var(--brand);
    border-color: var(--brand);
    color: #ffffff;
}

[data-testid="stFormSubmitButton"] button:hover,
[data-testid="stDownloadButton"] button:hover {
    background: var(--brand-dark);
    border-color: var(--brand-dark);
    color: #ffffff;
}

[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input,
[data-testid="stSelectbox"] [role="combobox"] {
    border-radius: 0.65rem;
}

@media (max-width: 1000px) {
    .kpi-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }

    .hero {
        gap: 1rem;
    }

    .hero-summary {
        min-width: 150px;
    }
}

@media (max-width: 700px) {
    .stMainBlockContainer {
        padding-left: 1rem;
        padding-right: 1rem;
        padding-top: 0.7rem;
    }

    .hero {
        align-items: flex-start;
        flex-direction: column;
        padding: 1.35rem;
    }

    .hero-summary {
        align-self: stretch;
    }
}

@media (max-width: 420px) {
    .kpi-grid {
        grid-template-columns: 1fr;
    }

    .hero h1 {
        font-size: 1.8rem;
    }
}

</style>
"""


PAGE_DESCRIPTIONS = {
    "Overview": "A quick pulse on order volume, returns, and exposure.",
    "Risk Alerts": "Prioritize orders that may need a little extra attention.",
    "Insights": "Explore the order patterns behind return behavior.",
    "Predict a New Order": "Estimate risk from details available before dispatch.",
}


def render_section_heading(title: str) -> None:
    """Render a consistent HTML heading treatment across dashboard pages."""
    st.markdown(
        f"""
        <div class="section-heading">
            <span class="section-mark" aria-hidden="true"></span>
            <div>
                <h2>{title}</h2>
                <p>{PAGE_DESCRIPTIONS[title]}</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data
def load_orders() -> pd.DataFrame:
    """Load the project data, generating it if the CSV is not present."""
    if not DATA_PATH.exists():
        save_orders(generate_orders(), DATA_PATH)
    return pd.read_csv(DATA_PATH, parse_dates=["order_date"])


@st.cache_resource
def load_model_bundle() -> dict[str, object]:
    """Load the saved local model or train it on first dashboard launch."""
    if not MODEL_PATH.exists():
        return train_and_evaluate(load_orders())
    with MODEL_PATH.open("rb") as model_file:
        return pickle.load(model_file)


@st.cache_data
def get_scored_orders(low_threshold: float, high_threshold: float) -> pd.DataFrame:
    """Score and cache all orders for the currently selected risk thresholds."""
    return score_orders(
        load_model_bundle()["model"],
        load_orders(),
        low_threshold=low_threshold,
        high_threshold=high_threshold,
    )


def render_overview(orders: pd.DataFrame, scored: pd.DataFrame) -> None:
    render_section_heading("Overview")
    total_orders = len(orders)
    return_rate = orders["is_returned"].mean() * 100
    high_risk_count = int((scored["risk_band"] == "High").sum())
    estimated_revenue_at_risk = (
        scored["product_price"]
        * scored["quantity"]
        * scored["return_probability"]
    ).sum()

    st.markdown(
        f"""
        <section class="kpi-grid" aria-label="Order risk summary">
            <article class="kpi-card">
                <div class="kpi-label">Total orders</div>
                <div class="kpi-value">{total_orders:,}</div>
            </article>
            <article class="kpi-card">
                <div class="kpi-label">Return rate</div>
                <div class="kpi-value">{return_rate:.1f}%</div>
            </article>
            <article class="kpi-card risk">
                <div class="kpi-label">High-risk orders</div>
                <div class="kpi-value">{high_risk_count:,}</div>
            </article>
            <article class="kpi-card">
                <div class="kpi-label">Estimated value at risk</div>
                <div class="kpi-value">{estimated_revenue_at_risk:,.0f}</div>
            </article>
        </section>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="insight-note">
            Value at risk estimates order price × quantity × predicted return
            probability. Use it to prioritize attention, not as realized loss.
        </div>
        """,
        unsafe_allow_html=True,
    )

    monthly_returns = (
        orders.assign(month=orders["order_date"].dt.to_period("M").dt.to_timestamp())
        .groupby("month", as_index=False)["is_returned"]
        .mean()
    )
    monthly_returns["return_rate_pct"] = monthly_returns["is_returned"] * 100
    figure = px.line(
        monthly_returns,
        x="month",
        y="return_rate_pct",
        markers=True,
        title="Historical return rate over time",
        labels={"month": "Order month", "return_rate_pct": "Returned orders (%)"},
    )
    figure.update_layout(xaxis_title="Order month", yaxis_title="Returned orders (%)")
    figure.update_traces(
        line={"color": "#16756e", "width": 3},
        marker={"color": "#16756e", "size": 8},
        fill="tozeroy",
        fillcolor="rgba(22, 117, 110, 0.10)",
    )
    figure.update_layout(
        template="simple_white",
        font={"family": "Arial, sans-serif", "color": "#526779"},
        title_font={"color": "#172b3b", "size": 17},
        margin={"l": 24, "r": 18, "t": 54, "b": 24},
    )
    st.plotly_chart(figure, width="stretch")
    if not monthly_returns.empty:
        highest_month = monthly_returns.loc[
            monthly_returns["return_rate_pct"].idxmax(), "month"
        ].strftime("%b %Y")
        st.caption(
            f"Business takeaway: {highest_month} has the highest observed monthly "
            "return rate in this synthetic dataset."
        )


def render_risk_alerts(scored: pd.DataFrame) -> None:
    render_section_heading("Risk Alerts")
    filter_columns = st.columns(3)
    category_options = ["All"] + sorted(scored["product_category"].dropna().unique())
    payment_options = ["All"] + sorted(scored["payment_method"].dropna().unique())
    band_options = ["All", "Low", "Medium", "High"]
    selected_category = filter_columns[0].selectbox(
        "Product category", category_options
    )
    selected_payment = filter_columns[1].selectbox(
        "Payment method", payment_options
    )
    selected_band = filter_columns[2].selectbox("Risk band", band_options)

    filtered = scored.copy()
    if selected_category != "All":
        filtered = filtered[filtered["product_category"] == selected_category]
    if selected_payment != "All":
        filtered = filtered[filtered["payment_method"] == selected_payment]
    if selected_band != "All":
        filtered = filtered[filtered["risk_band"] == selected_band]

    filtered = filtered.sort_values("return_probability", ascending=False).copy()
    filtered["suggested_action"] = filtered.apply(
        lambda row: suggest_action(row["risk_band"], row), axis=1
    )
    visible_columns = [
        "order_id",
        "product_category",
        "payment_method",
        "return_probability_pct",
        "risk_band",
        "top_reasons",
        "suggested_action",
    ]
    st.caption(f"{len(filtered):,} orders match the selected filters.")
    st.dataframe(
        filtered[visible_columns],
        width="stretch",
        hide_index=True,
        column_config={
            "return_probability_pct": st.column_config.ProgressColumn(
                "Return probability",
                min_value=0,
                max_value=100,
                format="%.1f%%",
            )
        },
    )
    st.download_button(
        "Download filtered alerts as CSV",
        data=filtered[visible_columns].to_csv(index=False).encode("utf-8"),
        file_name="return_risk_alerts.csv",
        mime="text/csv",
    )


def render_insights(orders: pd.DataFrame) -> None:
    render_section_heading("Insights")
    for title, (figure, insight) in build_eda_charts(orders).items():
        st.plotly_chart(figure, width="stretch")
        st.caption(f"Business takeaway: {insight}")


def render_new_order_form(
    model: object, low_threshold: float, high_threshold: float
) -> None:
    render_section_heading("Predict a New Order")
    with st.form("new_order_form"):
        first_row = st.columns(3)
        category = first_row[0].selectbox(
            "Product category",
            ["Fashion", "Electronics", "Home", "Beauty", "Sports"],
        )
        price = first_row[1].number_input(
            "Product price", min_value=100.0, max_value=25_000.0, value=1_000.0
        )
        discount = first_row[2].number_input(
            "Discount (%)", min_value=0.0, max_value=55.0, value=10.0
        )

        second_row = st.columns(3)
        quantity = second_row[0].number_input(
            "Quantity", min_value=1, max_value=4, value=1
        )
        payment = second_row[1].selectbox(
            "Payment method", ["COD", "UPI", "Card"]
        )
        delivery_days = second_row[2].number_input(
            "Expected delivery days", min_value=1, max_value=12, value=3
        )

        third_row = st.columns(3)
        past_orders = third_row[0].number_input(
            "Customer past orders", min_value=0, max_value=20, value=5
        )
        past_returns = third_row[1].number_input(
            "Customer past returns", min_value=0, max_value=int(past_orders), value=0
        )
        rating = third_row[2].slider(
            "Product rating", min_value=2.5, max_value=5.0, value=4.0, step=0.1
        )

        fourth_row = st.columns(2)
        issue_flag = fourth_row[0].checkbox("Size or variant issue reported")
        city_tier = fourth_row[1].selectbox(
            "City tier", ["Tier 1", "Tier 2", "Tier 3"]
        )
        submitted = st.form_submit_button("Estimate return risk")

    if submitted:
        new_order = pd.DataFrame(
            [
                {
                    "order_id": "NEW-ORDER",
                    "order_date": pd.Timestamp.today().normalize(),
                    "customer_id": "NEW-CUSTOMER",
                    "product_category": category,
                    "product_price": price,
                    "discount_pct": discount,
                    "quantity": quantity,
                    "payment_method": payment,
                    "delivery_days": delivery_days,
                    "customer_past_orders": past_orders,
                    "customer_past_returns": past_returns,
                    "product_rating": rating,
                    "size_or_variant_issue_flag": int(issue_flag),
                    "city_tier": city_tier,
                    "seller_id": "NEW-SELLER",
                }
            ]
        )
        scored_order = score_orders(
            model,
            new_order,
            low_threshold=low_threshold,
            high_threshold=high_threshold,
        ).iloc[0]
        result_columns = st.columns(2)
        result_columns[0].metric(
            "Estimated return probability",
            f"{scored_order['return_probability_pct']:.1f}%",
        )
        result_columns[1].metric("Risk band", scored_order["risk_band"])
        st.write(f"**Top model reasons:** {scored_order['top_reasons']}")
        st.write(
            f"**Suggested action:** "
            f"{suggest_action(scored_order['risk_band'], scored_order)}"
        )


def main() -> None:
    st.set_page_config(
        page_title="Return Risk Management",
        page_icon="📦",
        layout="wide",
    )
    st.markdown(CUSTOM_STYLES, unsafe_allow_html=True)
    st.sidebar.markdown(
        """
        <div class="sidebar-brand">
            <div class="sidebar-brand-mark">RR</div>
            <div>
                <div class="sidebar-brand-title">Return Radar</div>
                <div class="sidebar-brand-subtitle">Order management console</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    page = st.sidebar.radio("Dashboard page", PAGE_NAMES)

    st.sidebar.header("Risk thresholds")
    low_percent = st.sidebar.slider(
        "Low-risk upper bound (%)",
        min_value=0,
        max_value=59,
        value=30,
    )
    high_percent = st.sidebar.slider(
        "High risk above (%)",
        min_value=low_percent + 1,
        max_value=100,
        value=max(60, low_percent + 1),
    )
    st.sidebar.caption(
        "Below the low bound = Low; between bounds (inclusive) = Medium; "
        "above the high bound = High."
    )

    orders = load_orders()
    bundle = load_model_bundle()
    scored = get_scored_orders(low_percent / 100, high_percent / 100)
    high_risk_count = int((scored["risk_band"] == "High").sum())

    st.markdown(
        f"""
        <header class="hero">
            <div>
                <div class="eyebrow">E-commerce · Returns dashboard</div>
                <h1>Return risk, made actionable.</h1>
                <p>Spot at-risk orders and help teams prevent avoidable returns.</p>
            </div>
            <div class="hero-summary">
                <div class="hero-summary-label">High-risk orders</div>
                <div class="hero-summary-value">{high_risk_count:,}</div>
                <div class="hero-summary-note">of {len(orders):,} orders to review</div>
            </div>
        </header>
        """,
        unsafe_allow_html=True,
    )

    if page == "Overview":
        render_overview(orders, scored)
    elif page == "Risk Alerts":
        render_risk_alerts(scored)
    elif page == "Insights":
        render_insights(orders)
    else:
        render_new_order_form(
            bundle["model"], low_percent / 100, high_percent / 100
        )


if __name__ == "__main__":
    main()

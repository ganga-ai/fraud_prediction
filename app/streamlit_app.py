import sys
from datetime import datetime, timedelta
from pathlib import Path

import json
import numpy as np
import plotly.graph_objects as go
from sklearn.metrics import precision_recall_curve

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import streamlit as st
from src.predict import load_assets, score_transaction

st.set_page_config(page_title="Fraud Detection", layout="wide")

TYPES = ["Card Purchase", "e-Transfer", "Withdrawal", "Bill Payment", "Deposit"]


@st.cache_resource
def get_assets():
    return load_assets()


bundle, txns, vendors = get_assets()
countries = ["Canada"] + sorted(c for c in txns["transaction_country"].unique() if c != "Canada")

page = st.sidebar.radio("Page", ["Score a transaction", "Model performance",
                                 "Fraud overview", "Feature importance", "About"])


def score_page():
    st.title("Score a transaction")
    cid = st.selectbox("Customer", sorted(txns["customer_id"].unique()))
    hist = txns[txns["customer_id"] == cid].sort_values("txn_ts")
    last = hist.iloc[-1]
    avg_amt = hist["amount"].abs().mean()

    # customer summary
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Transactions", len(hist))
    c2.metric("Avg amount", f"${avg_amt:,.0f}")
    c3.metric("Usual country", hist["transaction_country"].mode()[0])
    c4.metric("Last transaction", str(last["txn_ts"])[:16])
    with st.expander("Last 5 transactions"):
        st.dataframe(hist.tail(5)[["txn_ts", "transaction_category_name", "amount",
                                   "transaction_country", "vendor_category"]],
                     hide_index=True)

    # widget keys are per customer, so defaults reset when the customer changes
    k = lambda n: f"{n}_{cid}"
    default_ts = (last["txn_ts"] + timedelta(minutes=30)).replace(second=0, microsecond=0)

    def fill(kind):
        ts = last["txn_ts"] + (timedelta(days=1) if kind == "typical" else timedelta(minutes=10))
        st.session_state[k("type")] = "Card Purchase" if kind == "typical" else "e-Transfer"
        st.session_state[k("amt")] = float(round(avg_amt * (0.5 if kind == "typical" else 15)))
        st.session_state[k("ctry")] = "Canada" if kind == "typical" else "Nigeria"
        st.session_state[k("date")] = ts.date()
        st.session_state[k("time")] = ts.time().replace(second=0, microsecond=0)

    b1, b2, _ = st.columns([1, 1, 3])
    b1.button("Typical purchase", on_click=fill, args=("typical",))
    b2.button("Suspicious (large, foreign, minutes later)", on_click=fill, args=("suspicious",))

    txn_type = st.selectbox("Transaction type", TYPES, key=k("type"))
    amount = st.number_input("Amount ($)", min_value=0.01, value=50.0, step=10.0, key=k("amt"))
    country = st.selectbox("Country", countries, key=k("ctry"))

    vendor_id = card_id = None
    if txn_type == "Card Purchase":
        vendor_id = st.selectbox(
            "Vendor", vendors.index,
            format_func=lambda v: f"{vendors.loc[v, 'vendor_name']} ({vendors.loc[v, 'vendor_category']}, "
                                  f"{vendors.loc[v, 'vendor_city']})")
        cards = hist["card_id"].dropna()
        card_id = cards.iloc[-1] if len(cards) else None

    d_col, t_col = st.columns(2)
    d = d_col.date_input("Date", value=default_ts.date(), key=k("date"))
    t = t_col.time_input("Time", value=default_ts.time(), step=60, key=k("time"))

    if st.button("Score transaction", type="primary"):
        signed = amount if txn_type == "Deposit" else -amount
        try:
            res = score_transaction(cid, {
                "txn_ts": datetime.combine(d, t), "amount": signed,
                "transaction_category_name": txn_type, "transaction_country": country,
                "vendor_id": vendor_id, "card_id": card_id,
            }, txns, vendors, bundle)
        except ValueError as e:
            st.error(str(e))
            return

        if res["is_fraud"]:
            st.error(f"FRAUD ALERT. Fraud score {res['probability']:.1%}")
            st.caption(f"Alert cutoff: {res['threshold']:.1%}. Scores are model ratings, not calibrated probabilities.")
        else:
            st.success(f"Looks legitimate. Fraud score {res['probability']:.1%}")
        st.caption(f"Alert threshold: {res['threshold']:.1%}")
        if res["reasons"]:
            st.write("**Risk signals:**")
            for r in res["reasons"]:
                st.write(f"- {r}")

@st.cache_data
def load_perf():
    summary = json.load(open("artifacts/summary.json"))
    scores = {"Validation": pd.read_csv("artifacts/scores_val.csv"),
              "Test": pd.read_csv("artifacts/scores_test.csv")}
    return summary, scores


def model_page():
    st.title("Model performance")
    summary, scores = load_perf()

    c1, c2 = st.columns(2)
    c1.metric("Validation PR-AUC", f"{summary['val_pr_auc']:.3f}")
    c2.metric("Test PR-AUC", f"{summary['test_pr_auc']:.3f}")

    split = st.radio("Dataset", ["Test", "Validation"], horizontal=True)
    s = scores[split]
    thr = st.slider("Alert cutoff", 0.05, 0.99, float(summary["threshold"]), 0.01)

    pred = s["p"] >= thr
    tp = int((pred & (s["y"] == 1)).sum())
    fp = int((pred & (s["y"] == 0)).sum())
    fn = int((~pred & (s["y"] == 1)).sum())
    tn = int((~pred & (s["y"] == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    m1, m2, m3 = st.columns(3)
    m1.metric("Precision (alerts that are real)", f"{precision:.0%}")
    m2.metric("Recall (fraud caught)", f"{recall:.0%}")
    m3.metric("Alerts raised", tp + fp)

    left, right = st.columns(2)
    cm = pd.DataFrame([[tn, fp], [fn, tp]],
                      index=["Actually legit", "Actually fraud"],
                      columns=["Predicted legit", "Predicted fraud"])
    left.subheader("Confusion matrix")
    left.dataframe(cm)

    prec, rec, _ = precision_recall_curve(s["y"], s["p"])
    step = max(1, len(prec) // 500)
    fig = go.Figure()
    fig.add_scatter(x=rec[::step], y=prec[::step], mode="lines", name="PR curve")
    fig.add_scatter(x=[recall], y=[precision], mode="markers", name="Current cutoff",
                    marker=dict(size=12, color="red"))
    fig.update_layout(xaxis_title="Recall", yaxis_title="Precision",
                      height=350, margin=dict(t=10))
    right.subheader("Precision-recall curve")
    right.plotly_chart(fig, use_container_width=True)

    st.caption("Cutoff was chosen on validation for 70% precision. "
               "Test is the honest final result. Scores are model ratings, not calibrated probabilities.")
def overview_page():
    st.title("Fraud overview")
    eda = pd.read_csv("artifacts/eda_rates.csv")
    feat = st.selectbox("Break down by", eda["feature"].unique(),
                        format_func=lambda f: f.replace("_", " ").title())
    d = eda[eda["feature"] == feat].copy()
    d = d[d["count"] >= 100]  # hide tiny groups, rates are noisy
    d = d.sort_values("fraud_rate", ascending=False)
    fig = go.Figure(go.Bar(x=d["value"], y=d["fraud_rate"] * 100))
    fig.add_hline(y=1.0, line_dash="dash", annotation_text="1% baseline")
    fig.update_layout(yaxis_title="Fraud rate (%)", height=400, margin=dict(t=10))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Train set only. Groups with fewer than 100 transactions are hidden.")


def importance_page():
    st.title("Feature importance")
    imp = pd.read_csv("artifacts/importance.csv", index_col=0)["importance"].sort_values()
    fig = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h"))
    fig.update_layout(xaxis_title="PR-AUC drop when feature is shuffled", height=500, margin=dict(t=10))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Permutation importance on validation. Correlated features share credit, so read the ranking, not the exact values.")

if page == "Score a transaction":
    score_page()
elif page == "Model performance":
    model_page()
elif page == "Fraud overview":
    overview_page()
elif page == "Feature importance":
    importance_page()
else:
    st.title("About")
    st.markdown("""
Fraud detection on a synthetic Canadian banking dataset (150,000 transactions, about 1% fraud).
Gradient boosting with behavioral features (amount vs. customer average, velocity, new country/vendor,
distance from home), time-based split, evaluated on PR-AUC.

**Limitations:** synthetic data, few fraud cases in test (187), and an assumed 70% precision target.
Attributes like immigration status need a fairness review before any real use.

[GitHub repo](https://github.com/ganga-ai/fraud_prediction)
""")
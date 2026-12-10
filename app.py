import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(page_title="Loan Default Risk", page_icon="💳")
st.title("💳 Loan Default Risk Predictor")
st.write("Enter a borrower's details to estimate their default risk and see the main reasons.")

cat_cols = ["person_home_ownership", "loan_intent", "loan_grade", "cb_person_default_on_file"]
labels = {
    "person_age": "Age", "person_income": "Annual income",
    "person_home_ownership": "Home ownership", "person_emp_length": "Years employed",
    "loan_intent": "Loan purpose", "loan_grade": "Loan grade", "loan_amnt": "Loan amount",
    "loan_int_rate": "Interest rate (%)", "loan_percent_income": "Loan as share of income",
    "cb_person_default_on_file": "Previous default", "cb_person_cred_hist_length": "Credit history (years)",
}

@st.cache_resource
def load():
    import shap
    saved = joblib.load(Path(__file__).parent / "loan_model.pkl")
    model = saved["model"]
    explainer = shap.TreeExplainer(model.named_steps["model"])
    return model, saved["threshold"], explainer

try:
    with st.spinner("Loading the model (the first time can take up to a minute)..."):
        model, threshold, explainer = load()
except Exception as e:
    st.error("Could not load the model. Details below:")
    st.exception(e)
    st.stop()

prep = model.named_steps["prep"]
col1, col2 = st.columns(2)
with col1:
    age = st.number_input("Age", 18, 100, 30)
    income = st.number_input("Annual income", 1000, 2_000_000, 50_000, step=1000)
    home = st.selectbox("Home ownership", ["RENT", "OWN", "MORTGAGE", "OTHER"])
    emp_length = st.number_input("Years employed", 0, 60, 3)
    cred_hist = st.number_input("Credit history (years)", 0, 60, 4)
with col2:
    amount = st.number_input("Loan amount", 500, 100_000, 10_000, step=500)
    intent = st.selectbox("Loan purpose", ["EDUCATION", "MEDICAL", "VENTURE", "PERSONAL",
                                           "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"])
    grade = st.selectbox("Loan grade (A = safest)", list("ABCDEFG"))
    rate = st.number_input("Interest rate (%)", 5.0, 25.0, 11.0, step=0.1)
    prev_default = st.selectbox("Previous default on file?", ["N", "Y"])

if st.button("Predict risk", type="primary"):
    row = pd.DataFrame([{
        "person_age": age, "person_income": income, "person_home_ownership": home,
        "person_emp_length": emp_length, "loan_intent": intent, "loan_grade": grade,
        "loan_amnt": amount, "loan_int_rate": rate,
        "loan_percent_income": round(amount / income, 2),
        "cb_person_default_on_file": prev_default, "cb_person_cred_hist_length": cred_hist,
    }])

    proba = model.predict_proba(row)[0, 1]
    st.metric("Default risk", f"{proba:.0%}")
    if proba >= threshold:
        st.error("⚠️ High risk: this borrower is likely to default.")
    else:
        st.success("✅ Low risk: this borrower is likely to repay.")
    st.caption(f"Decision threshold: {threshold:.2f}, tuned for at least 75% precision on defaults.")

    row_t = prep.transform(row)
    if hasattr(row_t, "toarray"):
        row_t = row_t.toarray()
    names = prep.get_feature_names_out()
    sv = explainer(pd.DataFrame(row_t, columns=names))

    contrib = {}
    for name, value in zip(names, sv.values[0]):
        base = name.split("__", 1)[1]
        original = next((c for c in cat_cols if base.startswith(c + "_")), base)
        contrib[original] = contrib.get(original, 0) + value

    st.subheader("Top reasons")
    top = sorted(contrib.items(), key=lambda x: abs(x[1]), reverse=True)[:5]
    for feat, value in top:
        arrow = "⬆️ raises risk" if value > 0 else "⬇️ lowers risk"
        st.write(f"**{labels[feat]}** = {row[feat][0]} → {arrow} ({value:+.2f})")
import streamlit as st 
import numpy as np 
import pandas as pd 
from pred import predict

st.set_page_config(page_title="Fraud Detection", layout="wide")
st.title("Transaction Fraud Detector")

STATS = {
    "step": {"min": 1.0, "max": 743.0},
    "amount": {"min": 0.0, "max": 92445520.0},
    "oldbalanceOrg": {"min": 0.0, "max": 59585040.0},
    "newbalanceOrig": {"min": 0.0, "max": 49585040.0},
    "oldbalanceDest": {"min": 0.0, "max": 356015900.0},
    "newbalanceDest": {"min": 0.0, "max": 356179300.0}
}
TYPE_OPTIONS = ['PAYMENT', 'TRANSFER', 'CASH_OUT', 'DEBIT', 'CASH_IN']

with st.form("transaction_form"):
    col1, col2 = st.columns(2)
    
    with col1:
        step = st.number_input("Step", min_value=int(STATS["step"]["min"]), max_value=int(STATS["step"]["max"]),
                               help=f"Typically {STATS['step']['min']}-{STATS['step']['max']}", value=1)
        typ = st.selectbox("Type", TYPE_OPTIONS)
        amount = st.number_input("Amount", min_value=float(STATS["amount"]["min"]), 
                                 help=f"Typically {STATS['amount']['min']:.0f}-{STATS['amount']['max']:.0f}", value=1000.0)
        nameOrig = st.text_input("Sender (nameOrig)")
    
    with col2:
        oldbalanceOrg = st.number_input("Old Balance Org", min_value=float(STATS["oldbalanceOrg"]["min"]),
                                        help=f"Typically {STATS['oldbalanceOrg']['min']:.0f}-{STATS['oldbalanceOrg']['max']:.0f}", value=10000.0)
        newbalanceOrig = st.number_input("New Balance Orig", min_value=float(STATS["newbalanceOrig"]["min"]),
                                         help=f"Typically {STATS['newbalanceOrig']['min']:.0f}-{STATS['newbalanceOrig']['max']:.0f}", value=9000.0)
        nameDest = st.text_input("Receiver (nameDest)")
        oldbalanceDest = st.number_input("Old Balance Dest", min_value=float(STATS["oldbalanceDest"]["min"]),
                                         help=f"Typically {STATS['oldbalanceDest']['min']:.0f}-{STATS['oldbalanceDest']['max']:.0f}", value=50000.0)
        newbalanceDest = st.number_input("New Balance Dest", min_value=float(STATS["newbalanceDest"]["min"]),
                                         help=f"Typically {STATS['newbalanceDest']['min']:.0f}-{STATS['newbalanceDest']['max']:.0f}", value=50000.0)
    
    submit = st.form_submit_button("Analyze Fraud Risk", use_container_width=True)

if submit:
    df_input = pd.DataFrame({
        "step": [step],
        "type": [typ],
        "amount": [amount],
        "nameOrig": [nameOrig],
        "oldbalanceOrg": [oldbalanceOrg],
        "newbalanceOrig": [newbalanceOrig],
        "nameDest": [nameDest],
        "oldbalanceDest": [oldbalanceDest],
        "newbalanceDest": [newbalanceDest]
    })
    
    df_result = predict(df_input)
    final_prob = df_result["final_prob"].iloc[0]

    if final_prob > 0.95:
        remark, color = "HIGHLY RISKY", "red"
    elif final_prob >= 0.9:
        remark, color = "RISKY", "#FFA500"
    else:
        remark, color = "SAFE", "#00FF00"

    col1, col2, col3 = st.columns([2, 1, 2])
    with col1:
        st.metric("Fraud Probability", f"{final_prob:.2%}", delta=None)
    with col2:
        st.markdown(f"<h2 style='color:{color};'>{remark}</h2>", unsafe_allow_html=True)
    with col3:
        st.dataframe(df_result, use_container_width=True)
        
    st.success("Prediction complete & stored in database!")
        
    

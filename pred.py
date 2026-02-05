import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import RobustScaler

from typing import List, Dict, Any
from sklearn.preprocessing import LabelEncoder
loaded_iso_model = joblib.load('iso_mod1.pkl')
loaded_xgb_model=joblib.load('xgb_mod1.pkl')
scaler = joblib.load("robust_scaler.pkl")


def simple_imputer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    
    for col in df.columns:
        if df[col].dtype in ['int64', 'float64', 'int32', 'float32']:
            df[col] = df[col].fillna(df[col].median())
        else:
            df[col] = df[col].fillna(df[col].mode().iloc[0] if not df[col].mode().empty else 'missing')
    
    return df

def scale_features(df: pd.DataFrame) -> pd.DataFrame:
    exclude_cols = ['isFraud', 'nameOrig', 'nameDest','type']
    include_cols=['step', 'amount', 'oldbalanceOrg' ,'newbalanceOrig' ,'oldbalanceDest','newbalanceDest']
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    feature_cols = [col for col in numeric_cols if col not in exclude_cols]
    df_scaled = df.copy()
    df_scaled[include_cols] = scaler.transform(df[include_cols])
    
    return df_scaled

def encode_transaction_type(df: pd.DataFrame) -> pd.DataFrame:
        TYPE_MAP = {
        "PAYMENT": 0,
        "TRANSFER": 1,
        "CASH_OUT": 2,
        "DEBIT": 3,
        "CASH_IN": 4
    }     
        df['type'] = df['type'].map(TYPE_MAP)
        return df 


def processing(df_out):
     df_out=simple_imputer(df_out)
     df_out['receiver_amount_ratio'] = df_out['amount'] / (df_out['oldbalanceDest'] + 1e-6)
     df_out['receiver_balance_gain'] = df_out['newbalanceDest'] - df_out['oldbalanceDest'] #to be
     df_out['sender_balance_loss'] = df_out['oldbalanceOrg'] - df_out['newbalanceOrig']
     df_out['sender_amount_ratio'] = df_out['amount'] / (df_out['oldbalanceOrg'] + 1e-6)
     df_out['orig_balance_consistent'] = (abs(df_out['oldbalanceOrg'] + df_out['amount'] - df_out['newbalanceOrig']) < 1e-6).astype(int)
    #  df_out['high_amount_flag'] = (df_out['amount'] > df_out['amount'].quantile(0.95)).astype(int)
     HIGH_AMOUNT_THRESHOLD = 200000  # set from your training data
     df_out['high_amount_flag'] = (df_out['amount'] > HIGH_AMOUNT_THRESHOLD).astype(int)
     df_out['zero_balance_sender'] = (df_out['oldbalanceOrg'] == 0).astype(int)
     df_out['zero_balance_receiver'] = (df_out['oldbalanceDest'] == 0).astype(int)
     df_out['hour'] = df_out['step'] % 24
     df_out['night_transaction'] = ((df_out['hour'] >= 22) | (df_out['hour'] <= 6)).astype(int)
     df_out['balance_change_ratio'] = df_out['receiver_balance_gain'] / (df_out['amount'] + 1e-6)
     df_out=scale_features(df_out)
     df_out=encode_transaction_type(df_out)
     df_out.drop(['newbalanceOrig','newbalanceDest'],axis=1,inplace=True)
     exclude_cols = ['isFraud', 'nameOrig', 'nameDest', 'isFlaggedFraud','type']
     feature_cols = [col for col in df_out.columns if col not in exclude_cols and col != 'iso_anomaly_score']
     full_data = df_out[feature_cols].values
     iso_scores = loaded_iso_model.decision_function(full_data)
     df_out['iso_anomaly_score'] = iso_scores
     return df_out

def predict(df_input: pd.DataFrame) -> pd.DataFrame:
    df_processed = processing(df_input)

    model_features = loaded_xgb_model.get_booster().feature_names
    X = df_processed[model_features]

    df_input = df_input.copy()
    df_input['final_prob'] = loaded_xgb_model.predict_proba(X)[:, 1]

    return df_input

if __name__ == "__main__":
    print("Running pred.py in standalone mode...\n")

    df_test = pd.DataFrame({
        "step": [22],
        "type": ["CASH"],
        "amount": [1000000],
        "nameOrig": ["C12345"],
        "oldbalanceOrg": [9000000000],
        "newbalanceOrig": [999999999],
        "nameDest": ["M67890"],
        "oldbalanceDest": [55555555],
        "newbalanceDest": [5454545400000]
    })

    result = predict(df_test)
    print("Prediction result:\n")
    print(result[['final_prob']])
      


        



    
  
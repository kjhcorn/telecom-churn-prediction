"""06. 모델 성능 재현 점검

노트북 04와 별도로, 원본 데이터만으로 기준 모델 성능을 다시 확인합니다.
- 로지스틱 회귀와 Gradient Boosting의 ROC-AUC 비교
- 이탈 확률 상위 10% 고객의 실제 이탈률 (타깃팅 효과)

실행: python 06_model_check.py
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
y = (df["Churn"] == "Yes").astype(int)
X = pd.get_dummies(df.drop(columns=["customerID", "Churn"]), drop_first=True).astype(float)

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

scaler = StandardScaler().fit(X_tr)
lr = LogisticRegression(max_iter=2000).fit(scaler.transform(X_tr), y_tr)
p_lr = lr.predict_proba(scaler.transform(X_te))[:, 1]

gb = GradientBoostingClassifier(random_state=42).fit(X_tr, y_tr)
p_gb = gb.predict_proba(X_te)[:, 1]

print(f"로지스틱 회귀 ROC-AUC:      {roc_auc_score(y_te, p_lr):.4f}")
print(f"Gradient Boosting ROC-AUC: {roc_auc_score(y_te, p_gb):.4f}")

top = np.argsort(-p_gb)[: len(p_gb) // 10]
print(f"이탈 확률 상위 10% 실제 이탈률: {y_te.values[top].mean():.1%} (전체 {y_te.mean():.1%})")

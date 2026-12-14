"""07. 같은 조건 모델 비교와 A/B 표본 크기 재계산

04 노트북(Random Forest·XGBoost)과 06 스크립트(로지스틱·Gradient Boosting)는
전처리와 학습/평가 분할이 달라 ROC-AUC를 그대로 비교할 수 없었습니다.
여기서는 네 모델을 같은 전처리, 같은 5-fold 교차검증으로 다시 비교하고,
README의 A/B 테스트 표본 크기도 다시 계산합니다.

실행: python 07_fair_comparison.py
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize
from xgboost import XGBClassifier

SEED = 42
df = pd.read_csv("data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
y = (df["Churn"] == "Yes").astype(int).values
X = pd.get_dummies(df.drop(columns=["customerID", "Churn"]), drop_first=True).astype(float)

models = {
    "로지스틱 회귀": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=SEED, n_jobs=-1),
    "XGBoost": XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                             colsample_bytree=0.8, random_state=SEED, eval_metric="logloss"),
    "Gradient Boosting": GradientBoostingClassifier(random_state=SEED),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
rows = []
for name, model in models.items():
    fold_auc = []
    oof = np.zeros(len(y))
    for tr, te in cv.split(X, y):
        model.fit(X.iloc[tr], y[tr])
        p = model.predict_proba(X.iloc[te])[:, 1]
        oof[te] = p
        fold_auc.append(roc_auc_score(y[te], p))
    top = np.argsort(-oof)[: len(oof) // 10]
    rows.append({
        "모델": name,
        "ROC-AUC 평균": np.mean(fold_auc),
        "표준편차": np.std(fold_auc),
        "상위 10% 실제 이탈률": y[top].mean(),
    })

result = pd.DataFrame(rows).sort_values("ROC-AUC 평균", ascending=False)
pd.set_option("display.float_format", "{:.3f}".format)
print("5-fold 교차검증 (같은 전처리, 같은 분할)")
print(result.to_string(index=False))
print(f"전체 이탈률: {y.mean():.3f}")
result.to_csv("data/processed/model_comparison_cv.csv", index=False)

# A/B 테스트 표본 크기: 월 단위 계약 이탈률 기준, 양측 검정
base = (df.loc[df["Contract"] == "Month-to-month", "Churn"] == "Yes").mean()
n_month = int((df["Contract"] == "Month-to-month").sum())
print(f"\n월 단위 계약 고객 {n_month:,}명, 이탈률 {base:.3f}")
for drop in (0.05, 0.03):
    es = proportion_effectsize(base, base - drop)
    n = NormalIndPower().solve_power(es, alpha=0.05, power=0.8, alternative="two-sided")
    print(f"{drop*100:.0f}%p 감소 검출: 군당 {np.ceil(n):,.0f}명, 두 군 합계 {2*np.ceil(n):,.0f}명")

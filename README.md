# 통신사 고객 이탈 분석과 리텐션 투자 우선순위

이탈은 **가입 첫 6개월**, **월 단위 계약** 고객에게 몰려 있습니다. 월 단위 계약, 가입 1년 이내, 기술지원 미이용이 겹치는 고객 1,363명은 61.0%가 이탈했습니다. 리텐션 예산은 이탈률이 높은 두 세그먼트에 집중할 때만 수익이 납니다.

- 데이터: [Telco Customer Churn (Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn), 고객 7,043명, 21개 변수
- 도구: Python, pandas, scipy, scikit-learn, XGBoost, matplotlib

## 문제

전체 고객의 26.5%(1,869명)가 이탈했고, 이들의 월 요금은 전체 월 매출의 30.5%를 차지합니다. 모든 고객에게 같은 혜택을 줄 수는 없으므로, 누구를 먼저 붙잡아야 하는지 찾는 것이 목표입니다.

## 핵심 발견

![가입 기간별 이탈률](outputs/portfolio_charts/01_tenure_churn.png)

![요인별 이탈률](outputs/portfolio_charts/03_churn_drivers.png)

- 월 단위 계약 이탈률 42.7%는 2년 약정(2.8%)의 15배입니다.
- 기술지원 미이용 41.6% vs 이용 15.2%, 온라인 보안 미이용 41.8% vs 이용 14.6%입니다.
- 이탈 고객의 평균 월 요금은 $74.44로 비이탈 고객($61.27)보다 21.5% 높습니다.

## 예측 모델

| 모델 | ROC-AUC | 출처 |
| --- | --- | --- |
| Random Forest | 0.836 | `04_modeling.ipynb` |
| XGBoost | 0.821 | `04_modeling.ipynb` |
| 로지스틱 회귀 | 0.842 | `06_model_check.py` (원-핫 인코딩 전체 변수) |
| Gradient Boosting | 0.842 | `06_model_check.py` |

단순한 로지스틱 회귀가 트리 모델과 같은 성능을 내므로, 요인별 영향을 설명하기 쉬운 로지스틱 회귀를 기본 모델로 둡니다. 이탈 확률 상위 10% 고객의 실제 이탈률은 77.1%로 전체 평균의 2.9배입니다.

## 세그먼트별 리텐션 ROI

![세그먼트별 ROI](outputs/portfolio_charts/06_segment_roi.png)

K-Means로 고객을 4개 세그먼트로 나누고, 세그먼트마다 맞는 전략의 ROI를 시뮬레이션했습니다(`05_strategy_simulation.ipynb`).

| 시나리오 | 투자액 | 예상 매출 보존 | ROI | 방지 이탈 |
| --- | --- | --- | --- | --- |
| 4개 세그먼트 모두 | $99,273 | $611,823 | 516% | 222명 |
| 고위험 2개 세그먼트만 | $60,568 | $584,228 | 865% | 210명 |

이탈률이 낮은 Stable Mid-tier(7.4%)와 Loyal Champions(8.8%)는 ROI가 마이너스입니다. 전략별 이탈 감소 효과(5~25%)와 고객 생애 36개월은 가정값이므로, ROI는 투자 우선순위를 정하는 용도로만 씁니다.

## 제안: A/B 테스트로 검증한 뒤 확대

1. 월 단위 계약 고객 3,875명 중 위험 점수 상위 고객에게 1년 약정 전환 할인과 초기 3개월 기술지원 무료를 제안합니다.
2. 이탈률 42.7%를 5%p 낮추는 효과를 확인하려면 군당 755명이 필요합니다(유의수준 5%, 검정력 80%). 3%p는 군당 2,112명이 필요해 이 고객층으로는 부족합니다.
3. 이탈률 차이와 오퍼 비용을 뺀 고객당 유지 매출을 함께 보고, 효과가 확인된 세그먼트부터 확대합니다.

## 구성

```
01_data_exploration.ipynb      데이터 탐색
02_hypothesis_testing.ipynb    계약·요금·부가서비스 가설 검정 (카이제곱, t-검정)
03_segmentation.ipynb          K-Means 고객 세분화
04_modeling.ipynb              Random Forest / XGBoost 이탈 예측
05_strategy_simulation.ipynb   세그먼트별 전략 ROI 시뮬레이션
06_model_check.py              기준 모델 성능 재현 점검
data/raw/                      원본 데이터
data/processed/                단계별 결과 CSV
outputs/figures/               노트북 차트
outputs/portfolio_charts/      포트폴리오용 요약 차트
```

## 실행

```bash
pip install -r requirements.txt
jupyter notebook   # 01 → 05 순서로 실행
python 06_model_check.py
```

## 수정 이력

- 2026-11-29: `05_strategy_simulation.ipynb`에서 전략을 군집 번호가 아니라 군집 이름으로 연결하도록 수정했습니다. K-Means 군집 번호는 실행마다 순서가 바뀔 수 있어, 이전 결과에서는 이탈률 7.4%인 세그먼트에 신규 고위험 고객용 전략이 붙어 있었습니다. 수정 후 전체 ROI가 389%에서 516%로 바뀌었습니다.

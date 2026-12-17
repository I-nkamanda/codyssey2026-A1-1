# A1-1 쇼핑몰 거래 분석과 RFM 고객 분류

거래 541,909행과 상품 카탈로그 1,200행으로 진행한 분석이다. [실행 결과를 포함한 노트북](notebooks/analysis_report.ipynb)에서 원본 탐색, 결측 대치, IQR, 이미지 특징, 상관관계, 시각화 6종과 RFM 세분화를 확인할 수 있다.

## 데이터

- [UCI Online Retail](https://archive.ics.uci.edu/dataset/352/online%2Bretail) (CC BY 4.0). 온라인 소매점의 주문 행 541,909건이며 마지막 거래일은 2011년 12월 9일이다. 양수 구매 530,104행을 가격·수량·월별 매출 분석에 사용했다.
- [Fashion Product Images Small](https://huggingface.co/datasets/ashraq/fashion-product-images-small)의 첫 Parquet 조각에서 순서대로 1,200개 상품을 사용했다. 이름·범주·이미지는 해당 카탈로그 내 상품 ID로 연결된다. 거래 원본과 카탈로그가 같은 상품 집합이 아니므로 이미지 특징을 UCI 거래에 연결하지 않았다.

거래 내에서 동일 상품 ID의 최빈 상품명으로 결측 1,342건을 대치했다. 남은 결측 이름과 고객 ID는 그대로 두었다. 단가 IQR 플래그 37,999행(양수 구매의 7.2%)은 비교 시각화에만 사용했다. RFM은 고객이 식별된 양수 구매를 집계하며 주문 행이 아닌 주문서 ID를 센다. 이 매출은 반품과 취소를 차감한 순매출과 다르다.

## 재현 방법

저장소 최상위 폴더에서 실행한다. 검증 환경은 Python 3.12, NumPy 2.3.5, pandas 2.2.3, Matplotlib 3.11.2였다. Excel·Parquet 변환 의존성은 데이터 준비 단계에서만 사용한다. 원본 데이터는 Git에 포함하지 않는다.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-data.txt
mkdir -p data
curl -fL 'https://archive.ics.uci.edu/static/public/352/online+retail.zip' -o data/retail.zip
curl -fL 'https://huggingface.co/datasets/ashraq/fashion-product-images-small/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet' -o data/catalog.parquet
python prepare_data.py data/retail.zip data/catalog.parquet
jupyter execute --inplace notebooks/analysis_report.ipynb
```

재실행하면 `outputs/eda.png`와 `outputs/segments.csv`가 생성된다. 준비한 CSV를 쓰는 경우 거래 파일은 `data/transactions.csv`, 이미지 상대 경로를 포함한 상품 파일은 `data/catalog.csv`에 둔다.

## 구매 분석 결과와 제안

RFM 고객은 총 4,338명이다. 각 제안의 기대 효과는 검증할 가설이다.

| 근거 | 실행과 기대 효과 | 검증 방법 |
|---|---|---|
| VIP 911명이 식별 고객의 21.0%, 양수 구매금액의 63.8%를 차지했다. 주문 횟수 중앙값은 8회다. | VIP 일부에게 재입고 알림과 상품 우선 접근을 제공해 반복 구매를 유도한다. | 무작위 대조군과 60일 순마진·재구매율을 비교해 효과를 검증한다. |
| 이탈 위험 고객은 1,727명(39.8%)이고 마지막 구매 이후 기간 중앙값은 179일이다. | 연락에 동의한 이탈 위험 고객 일부에 재방문 메시지를 보내 재활성화를 시험한다. | 수신 동의 정보와 이탈 사유가 필요하다. 무작위 대조군으로 가격·계절성의 영향을 줄인다. |
| 최근 1회 구매 고객은 236명(5.4%)이며 마지막 구매 경과일 중앙값은 19일이다. | 첫 주문 이후 관련 상품을 안내해 두 번째 주문까지의 시간을 줄이는지 본다. | 가입일과 관측 이전 주문 이력을 확인한다. 30일 내 두 번째 주문 비율을 대조군과 비교한다. |

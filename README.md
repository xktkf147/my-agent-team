# 음식점 리뷰 분석 에이전트 팀

리뷰를 넣으면 조장 AI가 불만 주제로 나누고, 일꾼 AI들이 동시에 분석해 **먼저 고칠 것 순위표**를 만듭니다.

## 실행하기
- 코랩: `run_colab.ipynb` 를 열고 위에서부터 실행
- 내 컴퓨터:

```
pip install -r requirements.txt
python app.py        # 데모 화면 (키는 화면에 입력)
python compare.py    # 비교 (키를 물어보면 입력)
python tests/test_offline.py   # 키 없이 하는 구조 시험
```

## 파일
| 파일 | 하는 일 |
|---|---|
| `data/inputs.json` | 시험용 리뷰 (지어낸 글)와 사람이 나눈 주제 |
| `common.py` | 모델, 도구, 횟수 제한, 검사, 순위 계산 |
| `graph.py` | 기획, 일꾼, 점검, 종합 노드 |
| `baseline.py` | 혼자 하는 AI |
| `compare.py` | 비교와 지표 계산 |
| `app.py` | 데모 화면 |
| `output/` | 실행 결과와 화면 캡처 |

API 키는 어떤 파일에도 적지 않습니다.

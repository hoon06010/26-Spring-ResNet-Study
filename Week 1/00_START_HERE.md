# Week 1 — 시작 전 1장

> 이 문서는 Week 1의 입구입니다. Week 1 자료 전체를 읽는 순서가 아니라, "무엇을 먼저, 어디까지"만 정합니다. 아래 4개만 하면 Week 1의 목표를 달성한 것입니다.

## 1. 2시간 코스

| 순서 | 자료 | 볼 범위 | 시간 | 다 보면 할 수 있는 것 |
| --- | --- | --- | --- | --- |
| 1 | [선수자료](resnet_prerequisites.md) | Chapter 1 전체, Chapter 2의 1~2, Chapter 3의 1·2·6·7, Chapter 5의 3~6 | 30~40분 (아는 부분은 건너뜀) | MLP/행렬 표현, GD/SGD, 활성화·역전파·BN, convolution/padding/stride를 설명할 수 있다 |
| 2 | [논문 가이드(허브)](resnet_paper_guide.md) | "Week 1만 볼 때" 표의 R01~R05, R08, R10, R11 | 40~50분 | degradation이 overfitting이 아닌 이유, F(x)=H(x)−x, Option A/B/C, ResNet-34 결과를 설명할 수 있다 |
| 3 | [치트시트](A.ing_resnet_cheat_sheet.md) | §0, §1, §2만 (논문과 번갈아) | 20분 | 각 개념을 수식과 코드 좌표로 다시 확인한다 |
| 4 | [퀴즈](resnet_questions.md) | Q1~Q3만 | 20분 | 답을 말로/글로 설명한다. 막히면 모범답안 A1~A3를 본다 |

모범답안은 Q1~Q3를 스스로 답한 뒤에 여세요. 먼저 보면 퀴즈가 아니게 됩니다.

## 2. 파일 역할

| 파일 | 성격 | Week 1 | Week 2/3 |
| --- | --- | --- | --- |
| `00_START_HERE.md` | 시작 지도 | 이것부터 | 필요할 때 다시 |
| `resnet_paper_guide.md` | 논문 좌표 지도 | R01~R05, R08, R10, R11 | 나머지 R |
| `A.ing_resnet_cheat_sheet.md` | 개념 사전 | §0~§2 | §3~§6 |
| `resnet_prerequisites.md` | 배경 지식 | 필요한 절만 | 필요할 때 다시 |
| `resnet_questions.md` | 퀴즈 | Q1~Q3 | Q4~Q5는 Week2 미리보기 |
| `resnet_questions_sample_answer.md` | 정답 확인 | A1~A3 | A4~A5 |

허브는 17개 R 전체를 담고 있지만, Week 1에서 17개를 다 읽는 문서가 아닙니다. 지도일 뿐입니다. 치트시트도 §0~§6 전체를 읽는 문서가 아니라 필요한 절을 찾는 사전입니다.

## 3. 왜 이 순서인가

배경 → 논문 → 개념 사전 → 퀴즈 순서입니다. 논문은 수식과 용어가 많아 배경 없이 읽으면 막히기 쉽고, 치트시트는 논문과 병행할 때 이해를 돕고, 퀴즈는 이해했는지 확인하는 용도입니다.

논문을 먼저 읽고 싶으면 치트시트 §0~§2를 10분 정도 훑고 논문으로 가도 됩니다. 다만 Q1~Q3는 논문과 치트시트를 모두 본 뒤에 푸세요.

## 4. 지금은 읽지 말 것 (Week 2/3)

- 허브 R06/R07/R12~R17: Week 2 구현과 Week 3 튜닝에서 다시 나옵니다.
- 치트시트 §3(bottleneck), §4(stage/downsampling), §5(CIFAR 6n+2/small stem), §6(GAP): Week 2/3 내용입니다.
- Q4/Q5: bottleneck과 6n+2는 Week 2 미리보기입니다. Week 1 퀴즈가 아닙니다.
- Week 2 쿡북/빈칸 노트북, Week 3 리그전: 후속 단계입니다.

지금 읽으면 진도만 느려지고, 뒤에서 다시 만나야 하는 내용입니다.

## 5. 자주 막히는 지점

- 논문 수식이 안 읽힘: 치트시트 §0~§2의 비유부터 다시 보고, 같은 부분을 논문에서 재확인.
- 역전파/경사하강이 기억 안 남: 선수자료 Chapter 2의 1~2, Chapter 3의 2.
- CNN/convolution이 기억 안 남: 선수자료 Chapter 5의 3~6.
- "왜 F(x)=H(x)−x인가": Q2/A2.
- "Option C를 왜 버렸나": Q3/A3.
- 노트북 체크 셀이 빨간불: Week 1이 아니라 Week 2/쿡북의 문제입니다. [쿡북](../Week%202/resnet_cookbook.md)의 에러 디버깅 표 [C6]를 보세요.

## 6. Week 1 완료 기준

- Q1~Q3의 답을 스스로 설명할 수 있다.
- R01~R05, R08, R10, R11의 논문 위치를 짚을 수 있다.
- Q4/Q5는 Week 2 시작 전에 봅니다. Week 1에서 못 풀어도 진도 문제가 아닙니다.

## 7. 링크

- [선수자료](resnet_prerequisites.md)
- [논문 가이드(허브)](resnet_paper_guide.md)
- [치트시트](A.ing_resnet_cheat_sheet.md)
- [퀴즈](resnet_questions.md)
- [모범답안](resnet_questions_sample_answer.md)
- [README로 돌아가기](../README.md)

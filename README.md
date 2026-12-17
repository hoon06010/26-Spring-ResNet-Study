[![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC_BY--NC_4.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc/4.0/)

# A.ing ResNet Study

> ResNet을 “가져다 쓰는 도구”가 아니라, 내부 구조를 이해하고 내 데이터에 맞게 고칠 수 있는 모델로 배우는 주니어 트랙입니다.

## 이 레포는 무엇인가요?

A.ing 주니어 트랙의 ResNet 세션입니다. 단순히 ResNet 모델을 호출해서 쓰는 것이 아니라, 왜 이런 구조를 만들었는지, 어떤 원리로 깊이를 늘려가며 학습하는지, 그리고 자신의 데이터에 맞게 어떻게 수정·개선할 수 있는지를 목표로 합니다.

- **대상:** 파이썬 기초와 약간의 ML 배경이 있는 입문자, 또는 교재/커리큘럼으로 쓰려는 운영진
- **기간:** 준비(0주) + 1~4주
- **방식:** 논문 개념을 읽고 → 직접 코드로 채우고 → 리그전에서 실험해 보는 학습
- **이 레포가 아닌 것:** 프로덕션용 라이브러리나 대회용 최적 모델 모음이 아닙니다. 학습과 이해를 위한 교육용 자료입니다.

## 참여 조건

### 필수

- 기초 파이썬 프로그래밍 능력
- 로컬 Jupyter Notebook 또는 Python 스크립트 실행 환경을 설정할 수 있는 능력
- 팀 프로젝트에 적극적으로 참여하고 지속할 수 있는 의지

### 권장

- 머신러닝/딥러닝 기본 개념에 대한 이해
- PyTorch 또는 TensorFlow와 같은 딥러닝 프레임워크 경험
- CNN 아키텍처에 대한 기본적인 이해
- 선형대수에 대한 기본 이해 (행렬 연산, 벡터 공간 등)

### 기대 결과

- ResNet의 아키텍처와 핵심 아이디어에 대한 깊은 이해
- 논문의 수식을 직접 코드로 구현할 수 있는 능력
- 자신의 데이터에 맞게 모델을 수정하고 개선할 수 있는 능력
- 팀 프로젝트를 통해 협업 능력과 문제 해결 능력 향상

## 처음 시작하는 순서

1. 이 README와 `rules.md`를 읽어 참여 규칙과 분위기를 파악합니다.
2. [`Week 1/Week1_ResNet_Study.md`](Week%201/Week1_ResNet_Study.md)의 **이 파일의 구성**부터 봅니다. 무엇을 먼저, 어디까지 볼지 안내되어 있습니다.
3. `Week1_Quiz.md`의 Q1~Q3를 풀고, 다 푼 뒤에 `Week1_Answer.md`로 확인합니다. Q4/Q5는 Week2 미리보기입니다.
4. `Week 2/resnet_cookbook.md`를 읽고, 빈칸 노트북의 N-1~N-30을 직접 채웁니다.
5. 빈칸을 다 채운 뒤에 정답 노트북을 엽니다. 쿡북에는 정답 코드가 없고 API 사용법만 있습니다.
6. Week3 리그전 노트북에서 실험하고, Week4에는 기록과 로그를 정리해 발표합니다.

> 노트북은 실행 환경이나 데이터 경로에 따라 설정이 필요할 수 있습니다. 에러가 나면 [Week2 쿡북의 디버깅 표](Week%202/resnet_cookbook.md#부록-에러-메시지별-디버깅-표)를 먼저 보세요.

## 용어 미니 사전

| 용어 | 쉬운 설명 |
| --- | --- |
| ResNet | 잔차 학습(residual learning)을 쓰는 CNN입니다. 입력을 건너뛰는 지름길(shortcut)으로 더 깊은 망도 학습하기 쉽게 만듭니다. |
| CNN | 이미지처럼 공간 구조가 있는 데이터에서 국소 패턴을 찾는 신경망입니다. |
| 잔차 학습 | 정답 자체를 새로 만들기보다, 입력과의 차이(변화분)를 학습합니다. |
| shortcut / skip connection | 블록을 지나가지 않고 입력을 옆으로 보내는 길입니다. |
| PyTorch | 딥러닝 모델을 만들고 학습하는 데 많이 쓰는 프레임워크입니다. |
| 노트북 | 코드와 설명, 결과를 한 문서에 같이 두는 실행 문서입니다. |
| 하이퍼파라미터 | 학습 전에 사람이 정하는 설정입니다. 학습률, 배치 크기, 에폭 수 등이 있습니다. |
| CIFAR-10 | 10개 종류의 이미지를 분류하는 작은 이미지 데이터셋입니다. |
| stage | 같은 해상도와 채널 구간에서 블록을 묶는 단위입니다. |
| GAP | 특징 맵의 공간 전체를 평균해 채널당 하나의 값으로 요약합니다. |

## 자료가 서로 연결되는 방식

Week1 자료 3종(통합 개념/퀴즈/모범답안)은 각자 영어 논문만 참조하기 때문에, 논문을 못 읽으면 전부 파편이 됩니다. 그래서 **통합 개념 문서** [`Week 1/Week1_ResNet_Study.md`](Week%201/Week1_ResNet_Study.md)를 하나 두고 배경·논문 좌표·치트시트를 그쪽에 담았습니다. 입구는 같은 문서의 [이 글의 구성](Week%201/Week1_ResNet_Study.md#이-파일의-구성)입니다. 이 문서가 무엇을 먼저, 어디까지 볼지 정합니다.

```text
            [통합] Week1_ResNet_Study.md
                     R01 ~ R17
        ┌────────┬───────┴────────┬────────┐
     치트시트     쿡북          노트북      퀴즈/정답
      [CS§n]     [Cn-m]         [N-k]    [Qn]/[An]
```

허브의 각 R 항목은 자기를 참조하는 자료 좌표를 전부 나열하고, 각 자료는 자기 절이 어느 R인지 밝힙니다 (양방향).

| 표기 | 가리키는 것 |
| --- | --- |
| `[R05]` | 허브의 R 항목 |
| `[CS§n]` | 치트시트 n번 절 |
| `[Cn-m]` | 쿡북 n절 m번 항목 |
| `[N-k]` | 빈칸 노트북 k번 빈칸 |
| `[Qn]` / `[An]` | 퀴즈 문항 / 모범답안 |

대괄호 한 겹이라 링크가 아니라 **좌표**입니다. 막히면 그 좌표를 따라가면 됩니다.

## 주차별 계획

| 주차 | 단계 | 자료 | 세부 사항 |
| --- | --- | --- | --- |
| 0 | 준비 | [Week1_ResNet_Study.md](Week%201/Week1_ResNet_Study.md#part1) | Part 1의 배경 지식 점검 |
| 1 | 스터디 | [Week1_ResNet_Study.md](Week%201/Week1_ResNet_Study.md#part2), [Week1_Quiz.md](Week%201/Week1_Quiz.md), [Week1_Answer.md](Week%201/Week1_Answer.md) | Study Part 2의 R01~R05·R08·R10·R11과 Part 3의 §0~§2를 읽고, Quiz Q1~Q3로 확인. Q4/Q5는 Week2 미리보기 |
| 2 | 구현 | [쿡북](Week%202/resnet_cookbook.md), [빈칸 노트북](Week%202/Aing_resnet_from_scratch_blank.ipynb) | 쿡북 가이드를 따라 빈칸 N-1~N-30을 직접 코딩 |
| 3 | 실험 | [리그전 노트북](Week%203/Aing_league_ResNet_CIFAR10.ipynb) | 하이퍼파라미터 튜닝 및 리그전 |
| 4 | 정리 | 실험 데이터 기록, 허브 R14·R02·R10 | 1등 팀의 전략 발표 및 로그 분석 |

Week 4는 별도 폴더가 아니라, Week3 실험 기록과 로그를 정리하고 1등 팀의 전략을 발표하는 단계입니다.

## 폴더 구조

```text
26-Spring-ResNet-Study/
├─ README.md
├─ rules.md                                   # 출석·결석·공결 규칙
├─ Week 1
│    ├─ Week1_ResNet_Study.md               # 배경 + 논문 가이드 + 치트시트
│    ├─ Week1_Quiz.md                       # 퀴즈 Q1~Q5 (Q4/Q5는 Week2 미리보기)
│    └─ Week1_Answer.md                     # 모범답안 A1~A5 (A4/A5는 Week2 미리보기)
├─ Week 2
│    ├─ resnet_cookbook.md                    # 설명과 API 사용법 + 에러 디버깅 표
│    ├─ Aing_resnet_from_scratch_blank.ipynb  # 빈칸 N-1~N-30
│    └─ Aing_resnet_from_scratch_answer.ipynb # 정답 + Bottleneck 참고 구현
└─ Week 3
     └─ Aing_league_ResNet_CIFAR10.ipynb      # 튜닝 리그전 (FIXED/TUNE 구분)
```

빈칸 노트북은 **먼저 스스로 채운 뒤에** 정답 노트북을 여세요. 쿡북에는 정답 코드가 없고 API 사용법만 있습니다.

## 논문

- [Deep Residual Learning for Image Recognition (arXiv:1512.03385)](https://arxiv.org/abs/1512.03385)

## 규칙과 연락

출석·결석·공결 규칙은 [`rules.md`](rules.md)를 보세요.

| 이름 | 이메일 |
|------|--------|
| 문예훈 (자료 제작 총괄) | hoobhoob04@gachon.ac.kr |
| 정진용 | wlsdyd5373@gachon.ac.kr |
| 전지우 | jiwoo424@gachon.ac.kr |

질문이나 도움이 필요하면 언제든 연락 주세요. 한 학기 동안 함께 열심히 공부해봅시다.

---

Copyright © 2026 A.ing. Licensed under CC BY-NC 4.0.

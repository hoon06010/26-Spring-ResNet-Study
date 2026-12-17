# ResNet: 깊게 쌓았는데 왜 훈련 오차부터 커질까?

> BatchNorm과 ReLU를 쓰고도 56층이 20층보다 훈련 오차가 컸습니다. 과적합도, 기울기 소실도 아니었습니다. 깊은 모델은 얕은 모델을 흉내 낼 수 있다는 생각에서 출발해, Skip-Connection이 왜 답인지, 그리고 왜 더 좋아지는지까지 따라가 봅니다.

> 이 글은 Week1의 본문입니다. 뒤의 "참고 1~3"은 배경·논문 좌표·치트시트이고, 퀴즈와 정답은 별도 파일입니다.

## 1. 증상은 훈련 오차부터였다

20층 CNN과 56층 CNN을 같은 조건에서 학습하면 보통은 깊은 쪽이 더 잘 맞히길 기대합니다. 그런데 이 문제에서는 56층의 훈련 오차가 더 컸습니다. 테스트 오차도 더 컸고요.

과적합이라면 훈련 데이터는 깊은 쪽이 더 잘 맞히고 테스트에서만 못해야 합니다. 그런데 훈련 데이터부터 못 맞혔으니 과적합이 아닙니다. 기울기 소실로 보기에도 이상합니다. ResNet 저자들은 그래디언트 크기를 확인했고, 충분히 컸다고 보고했습니다. 기울기 소실이었다면 앞쪽 층이 거의 학습되지 않아 오차 곡선 자체가 다르게 나타났을 겁니다.

즉, "깊다"는 것 자체가 문제를 만든 게 아니라, 지금의 학습 방식이 깊은 망에서 좋은 해를 잘 못 찾는다는 뜻입니다.

> 이 글은 논문의 §1, §3.1, §4.1을 따라갑니다. 자세한 좌표와 원문 인용은 뒤의 참고 자료에서 확인하세요.

## 2. 깊은 모델은 얕은 모델을 흉내 낼 수 있어야 한다

Kaiming He의 질문은 이랬습니다. 56층짜리 모델로 20층짜리를 똑같이 나타낼 수 있을까?

방법은 간단합니다. 20개 층은 20층 모델과 똑같이 만들고, 나머지 36개 층은 들어온 값을 그대로 내보내게 하면 됩니다. 이렇게 입력이 곧 출력인 상태를 identity mapping이라고 합니다.

만약 56층이 20층만큼은 표현할 수 있다면, 훈련 오차가 20층보다 더 클 이유가 없습니다. 실제로는 더 컸습니다. 이는 모델이 identity mapping을 학습으로 잘 못 만든다는 증거입니다. "그대로 넘기기"라는 쉬워 보이는 일을 최적화기가 찾아내지 못한 것입니다.

그렇다면 해결 방향은 분명합니다. identity mapping을 학습으로 찾도록 두지 말고, 구조적으로 쉽게 만들어 주면 됩니다.

## 3. Skip-Connection: 더하는 것 하나

블록에 입력이 x로 들어가고, 안의 두 층을 통과해 F(x)가 나온다고 합시다. 기존 구조는 F(x)를 출력으로 냅니다. Skip-Connection은 여기에 길을 하나 더 냅니다. 입력 x를 그대로 블록 옆으로 건너보내 F(x)에 더합니다. 출력은 x + F(x)입니다.

이 길을 논문에서는 shortcut connection이라고 부르고, 뒤로는 Skip-Connection이라고 부릅니다. 연산은 사실상 덧셈 하나입니다. 그런데 이 덧셈 하나가 identity mapping의 난이도를 바꿉니다.

## 4. 왜 쉬운가: identity는 1, 잔차는 0

블록 안에 층이 두 개 있고, 편향을 잠시 생략하며, 입력이 모두 양수라고 가정해 봅시다. F(x) = ReLU(xW1)W2 같은 모양입니다.

- Skip-Connection이 없으면 출력이 F(x)이므로, F(x)=x가 되려면 W1, W2가 항등행렬에 가까워야 합니다. 대각선은 1, 나머지는 0인 매우 특수한 행렬입니다.
- Skip-Connection이 있으면 출력이 x+F(x)이므로, F(x)=0이면 됩니다. W1, W2가 0이면 됩니다.

가중치는 보통 0 근처 작은 값에서 시작합니다. 0.01에서 출발해 1로 가는 것보다, 0.01에서 출발해 0으로 가는 쪽이 출발점에 답이 있습니다. 숫자 하나로 봐도, 입력 3에 가중치 0.02를 주면 직접 만드는 쪽은 0.06, 더해 주는 쪽은 3.06입니다. 목표 3에 이미 거의 붙어 있습니다.

음수가 섞이면 차이는 더 벌어집니다. Skip-Connection이 없는 쪽은 ReLU가 음수를 0으로 바꿔 버려, 입력을 그대로 내보내기가 더 어려워집니다.

## 5. 적어도 얕은 모델만큼은 된다

블록마다 identity mapping을 쉽게 만들 수 있으면, 56층은 남는 36개 층을 identity로 두고 20층만큼은 그대로 흉내 낼 수 있습니다. 그래서 "깊어져도 얕은 모델보다 나빠지지 않는다"는 최소 보장은 생깁니다.

실제 실험은 그보다 좋았습니다. 깊어질수록 훈련 오차와 테스트 오차가 모두 줄었습니다. 여기서 "왜 더 좋아지는가"가 남습니다. 최소 보장은 "나빠지지 않는다"까지이지, "더 좋아진다"는 아직 설명하지 못합니다.

## 6. 귀띔: 조금씩만 바꿔 나가라

잘 학습된 깊은 신경망을 상상해 봅시다. 첫 층에서 확 커졌다가 다음 층에서 확 작아지기보다, 입력에서부터 차근차근 조금씩 바뀌어 출력에 다다르는 것이 자연스럽습니다.

Skip-Connection이 있는 블록은 입력과 비슷한 출력을 쉽게 만듭니다. 그래서 이 구조는 AI에게 "블록 하나에서 다 하려고 하지 말고, 조금씩만 바꿔 나가"라고 귀띔하는 것과 비슷합니다. Convolution이 "사진에는 위치별 패턴이 있다"는 사전 정보를 주는 것과 같은 종류의 귀띔입니다.

논문에도 통하게 느껴지는 실험이 있습니다. 각 층 출력의 표준편차를 재 보니, plain 모델은 깊어질수록 흔들림이 커졌고 ResNet은 깊어질수록 오히려 작아지는 경향을 보였습니다. 값을 크게 흔들지 않는 모델이 좋은 모델이었다는 해석입니다. 다만 이 실험이 "귀띔" 가설을 직접 증명한 것은 아닙니다. 그건 해석의 몫입니다.

## 네 줄 요약

- 기울기 소실을 해결한 뒤에도 깊은 모델의 훈련 오차가 컸고, 이는 identity mapping을 학습으로 못 만든다는 신호였습니다.
- Skip-Connection은 입력 x를 블록 출력에 그대로 더해 x+F(x)를 만듭니다.
- 가중치가 0 근처에서 시작하므로, F(x)=0만 만들면 되는 쪽이 F(x)=x를 만드는 쪽보다 훨씬 가깝습니다.
- Skip-Connection은 블록마다 조금씩만 바꾸라는 귀띔처럼 작동해, 깊어져도 안정적인 학습을 돕습니다.

## 다음 글

다음 글에서는 ResNet이라는 이름의 뜻인 Residual Learning과, 깊은 ResNet에서 쓰는 Bottleneck 구조를 봅니다.

---

## 이 파일의 구성

| 순서 | 볼 것 | 범위 | 시간 |
| --- | --- | --- | --- |
| 1 | 이 글 | 증상의 정의부터 Skip-Connection의 이유까지 | 10~15분 |
| 2 | [참고 1. 배경 지식](#part1) | Chapter 1 전체, Ch2의 1~2, Ch3의 1·2·6·7, Ch5의 3~6 | 20~30분 (아는 부분은 건너뜀) |
| 3 | [참고 2. 논문 가이드](#part2) | R01~R05, R08, R10, R11 | 40~50분 |
| 4 | [참고 3. 치트시트](#part3) | §0, §1, §2만 | 20분 |
| 5 | [Week1_Quiz.md](Week1_Quiz.md) | Q1~Q3만 | 20분 |
| 6 | [Week1_Answer.md](Week1_Answer.md) | A1~A3 (푼 뒤 확인) | - |

Q4/Q5와 A4/A5는 bottleneck/6n+2라서 Week2 미리보기입니다. Week1에서는 Q1~Q3만 끝내세요.

- R01~R05/R08/R10/R11이 Week1 핵심이고, R06/R07/R12~R17은 Week2/3에서 다시 씁니다.
- 정답은 `Week1_Answer.md`에 있습니다. 퀴즈를 풀기 전에 열지 마세요.
- Week2 쿡북/빈칸 노트북, Week3 리그전은 후속 단계입니다.

<a id="part1"></a>
## 참고 1. 배경 지식

### 1.1 선수자료

Week1에 필요한 배경만 모았습니다. Chapter 4(평가/과적합/증강/드롭아웃), Chapter 5의 7~8, Chapter 2의 3~5(운동량/RMSProp/Adam)는 Week2 이후나 필요할 때 보세요.

## Chapter 1. 신경망의 뼈대와 수학적 표현

### 1. 인공신경망 (Artificial Neural Network)

왜 만들었을까? 우리가 풀고자 하는 현실의 문제(예: 사진을 보고 고양이인지 맞추기)는 명확한 수학 공식(규칙)으로 정의하기 불가능합니다. 그래서 데이터(입력)와 정답(출력) 사이의 엄청나게 복잡한 관계를함수을 컴퓨터가 스스로 만들어내게 하기 위해 고안된 구조입니다.

### 2. Weight(가중치)와 Bias(편향)

직선의 방정식 $y = ax + b$를 생각해 봅시다.

Weight ($w$): 입력값이 결과에 미치는 '영향력(기울기)'입니다. "고양이 귀 모양은 고양이를 판별하는 데 아주 중요한 단서니까 가중치를 높게 주자"와 같은 역할을 합니다.

Bias ($b$): 뉴런이 얼마나 쉽게 활성화될지를 결정하는 '기준점(절편)'입니다. 데이터가 0일 때도 기본적으로 가져가야 할 상향선/하향선을 조절하여 함수를 평행이동 시킵니다.

### 3. MLP (Multi-Layer Perceptron)

층이 하나뿐인 단층 퍼셉트론은 오직 '직선 하나'만 그을 수 있습니다. 만약 아래 사진처럼 데이터가 교차로 얽혀 있는 상황(XOR 문제)이라면 어떨까요? 세상의 어떤 완벽한 직선 하나를 가져와도 XOR 그래프 문제를 해결할 수 없습니다. 이것이 단층 신경망의 치명적인 한계입니다.

하지만 층을 여러 겹(Multi-Layer) 쌓게 되면, 여러 개의 직선을 조합해 공간을 접고 구부려서 복잡한 곡선이나 닫힌 도형 같은 정교한 경계선을 만들어 낼 수 있습니다. 이래서 '깊은(Deep)' 신경망이 필요합니다.

### 4. MLP를 행렬(Matrix)과 벡터(Vector)로 표현하는 이유

입력 데이터가 1000개, 노드가 1000개라면 $y = wx + b$ 식을 100만 번 계산해야 합니다. 이를 코드로 for문을 돌리면 너무 느립니다. 하지만 입력들을 모아 행렬 $X$, 가중치들을 모아 행렬 $W$로 묶어 $Y = XW + B$라는 '단 하나의 행렬 곱셈 식'으로 만들면, GPU의 수많은 코어가 이 연산을 동시에 병렬로 처리할 수 있어 연산 속도가 기하급수적으로 빨라집니다.

## Chapter 2. 최적화(Optimization)

### 1. 경사 하강법 (Gradient Descent)

현대의 신경망은 수백만, 수십억 개의 방대한 Weight를 가집니다. 이렇게 변수가 많은 복잡한 방정식의 최적해(오차 Loss가 0가 가깝게 하는 완벽한 가중치 조합)를 수식으로 한 번에 딱 계산해서 알아내는 것은 수학적으로 절대 불가능합니다.

그래서 일단 모든 가중치를 무작위로 초기화해서 임의의 출발점에 섭니다. 그 다음 현재 위치에서 Loss 함수를 '미분'합니다. 미분하여 구한 Gradient는 수학적으로 Loss가 가장 가파르게 증가하는 방향을 가리킵니다. 따라서 우리는 그 기울기의 반대 방향으로 가중치를 아주 조금씩 수정해 나가면, 전체 오차가 가장 빠르게 줄어드는 내리막길을 타고 마침내 최적점에 도달할 수 있습니다.

### 2. 확률적 경사 하강법 (SGD, Stochastic Gradient Descent)

전통적인 경사 하강법(GD)은 내리막길의 방향을 한 번 계산할 때마다 우리가 가진 '모든 데이터'를 전부 다 살펴봐야 합니다. 데이터가 100만 개라면 너무 무거워서 업데이트 한 번조차 힘듭니다. Out of Memory를 의미하는 OOM이 나올 수 있습니다. 또한 너무 신중하게 업데이트한 나머지 안좋은 Local Minimum에 빠질 수 있습니다.

그래서 전체 데이터 대신 무작위로 뽑은 소규모의 Mini-Batch만 보고 재빨리 미분해서 일단 한 걸음 내딛는 방식입니다. 비록 전체를 다 본 게 아니라서 방향이 완벽하지 않아 지그재그로 헤맬 수 있지만, 발걸음 자체가 압도적으로 빨라져서 결과적으로는 훨씬 빨리 바닥에 도달하게 됩니다.

### 3. Momentum (모멘텀)

SGD처럼 지그재그로 요동치며 내려가거나, Local Minima에 갇히는 문제를 해결하기 위해서입니다. 여기에 이전 이동 방향의 '속도(관성)'를 더해주면, 얕은 웅덩이는 추진력을 받아 뚫고 지나가고 지그재그 진동은 상쇄시켜 훨씬 부드럽고 빠르게 최적점을 향해 나아갑니다.

### 4. RMSProp

어떤 가중치는 학습 내내 엄청나게 크게 변동하고, 어떤 가중치는 거의 변하지 않습니다. RMSProp은 많이 변했던 가중치가 너무 크게 업데이트 되는 문제를 막기 위해 Gradient가 너무 큰 값은 업데이트 값을 줄이고, 적게 변했던 가중치는 빠르게 학습되도록 보폭을 키우는 똑똑한 스텝 조절 기법입니다.

### 5. Adam (Adaptive Moment Estimation)

바로 앞서 말한 Momentum의 '방향성' 장점과, RMSProp의 '개별 보폭 조절' 장점을 하나로 합쳤기 때문입니다. 가장 안정적이면서도 수렴 속도가 빨라 딥러닝의 기본 옵티마이저로 쓰입니다.

## Chapter 3. 다양한 방법

### 1. Non-Linearity Activation (비선형 활성화 함수)

신경망의 층을 쌓을 때 비선형 함수 없이 선형 연산($Y=WX$)만 반복하면 깊이의 의미가 완전히 사라집니다. 수식으로 직접 확인해 볼까요?

1층의 출력: $H = W_1X + B_1$

2층의 출력: $Y = W_2H + B_2$

2층 식에 $H$를 대입하면: $Y = W_2(W_1X + B_1) + B_2 = (W_2W_1)X + (W_2B_1 + B_2)$

여기서 $(W_2W_1)$ 행렬의 곱은 결국 새로운 하나의 행렬 $W'$이고, $(W_2B_1 + B_2)$는 새로운 벡터 $B'$입니다.

즉, 아무리 비싼 비용을 들여 수백 층을 쌓아도 결과적으로는 $Y = W'X + B'$라는 단 1층짜리 얕은 선형 신경망과 똑같은 수식이 되어버립니다. 층 사이사이에 곡선(비선형) 형태의 활성화 함수를 끼워 넣어야만 수식이 단순한 $WX$ 형태로 묶이지 않고, 공간이 꺾이고 왜곡되며 복잡한 문제를 풀 수 있게 됩니다.

### 2. Back Propagation (역전파)

역전파를 수행하려면 반드시 선행되어야 하는 작업이 있습니다. 바로 Forward Propagation를 통해 현재의 가중치로 끝까지 계산하여 예측값을 뽑아내고, 정답과 비교해 '최종 오차(Loss)'를 구하는 일입니다. 오차를 구한 뒤, 수백만 개의 가중치가 이 오차에 각각 얼마나 기여했는지 알아내기 위해 편미분을 해야 합니다. 앞에서부터 일일이 미분하면 한 가중치를 업데이트할 때마다 뒤에 연결된 모든 갈래의 경로를 매번 처음부터 다시 계산해야 하므로 연산량이 우주적으로 폭발합니다. 하지만 미분의 **'연쇄 법칙(Chain Rule)'**을 이용해 출력층의 최종 오차부터 시작해서 입력층 방향으로 거꾸로 전달하며 국소적 미분값을 누적해 곱해 나가면(Dynamic Programming 방식), 불필요한 중복 계산 없이 단 한 번의 순회만으로 모든 가중치의 미분값을 엄청나게 효율적으로 계산할 수 있습니다.

### 3. 이진 분류의 짝꿍: Sigmoid와 BCE Loss

왜 Sigmoid를 쓸까? 결과값을 0과 1 사이의 부드러운 S자 곡선으로 압축시켜, "이것이 정답일 확률은 80%야(0.8)"라고 '확률' 개념으로 해석하기 위해서입니다.

확률의 이분법적 의미: 이진 분류(예: 개 vs 고양이)에서는 정답이 아니면 무조건 오답입니다. 즉, "개일 확률이 0.8"이라는 것은 반대로 "고양이일 확률이 0.2"라는 의미를 필연적으로 내포합니다. 하나의 클래스일 확률을 증가시키는 방향으로 학습하는 것이 곧 반대 클래스의 확률을 줄이는 것과 수학적으로 완벽히 동일한 효과를 내어 이분법적 훈련을 가능하게 합니다.

왜 BCE Loss (Binary Cross Entropy)를 쓸까? 예측이 틀렸을 때 아주 강력한 페널티를 주어 모델을 똑바로 학습시키기 위해서입니다. 또한 Model이 극대/극소값을 갖지 않아 모델이 안정적으로 학습할 수 있습니다. BCE Loss의 수식은 다음과 같습니다.

$$BCE = - \frac{1}{N} \sum_{i=1}^{N} \left[ y_i \log(\hat{y}_i) + (1 - y_i) \log(1 - \hat{y}_i) \right]$$

($y_i$: 실제 정답(0 또는 1), $\hat{y}_i$: 모델의 예측 확률)
실제 정답 $y_i$가 1일 때는 앞부분($\log(\hat{y}_i)$)만 남고, 정답이 0일 때는 뒷부분($\log(1 - \hat{y}_i)$)만 남습니다. 로그 함수의 특성상, 모델의 예측 확률 $\hat{y}_i$가 실제 정답 $y_i$에서 멀어질수록 오차(Loss) 값이 무한대로 치솟게 되어, 잘못된 예측에 강한 충격을 줍니다.

### 4. 다중 분류의 짝꿍: Softmax와 CE Loss

왜 Softmax를 쓸까? 클래스가 여러 개(고양이, 개, 새 등)일 때, 각 출력값을 모두 양수로 만들고 '총합이 무조건 1(100%)'이 되도록 비율을 맞춥니다.

왜 '상호 배타적인 확률'이 중요할까? 만약 모델이 "개 80%, 고양이 70%"라고 예측한다면 모델 스스로도 대상을 헷갈리고 있다는 뜻입니다. Softmax를 통해 총합을 1로 제한하면, "개가 80%라면 고양이는 아무리 높아도 20% 이내여야 한다"는 제약이 생깁니다. 즉, 모델이 정답 클래스의 확률을 높이려면 필연적으로 다른 오답 클래스들의 확률을 강제로 깎아내려야만 합니다. 이 상호 배타적인 경쟁이 클래스 간의 경계선을 훨씬 날카롭고 명확하게 긋도록 도와줍니다.

왜 CE Loss (Cross Entropy)를 쓸까? 다중 분류에서 사용하는 CE Loss의 수식은 다음과 같습니다.

$$CE = - \sum_{c=1}^{C} y_c \log(\hat{y}_c)$$

($C$: 전체 클래스 개수, $y_c$: 정답 여부(정답이면 1, 아니면 0), $\hat{y}_c$: 해당 클래스일 예측 확률)
얼핏 복잡해 보이지만, 정답이 아닌 클래스의 $y_c$는 모두 0이므로 식이 사라집니다. 결국 이 수식은 $-\log(\text{정답 클래스의 예측 확률})$ 단 하나로 압축됩니다. 즉, 오직 '실제 정답'에 해당하는 클래스의 예측 확률값에만 로그를 씌워 집중적으로 오차를 평가하며, 정답 확률을 1에 가깝게 밀어 올리는 데 최적화된 함수입니다.

### 5. 깊은 신경망의 덫: 기울기 소실 (Vanishing Gradient)

> **다리 → [R10].** 여기까지가 "깊으면 학습이 안 된다"의 **역사적** 설명이다.
> 논문 §1도 vanishing이 normalized initialization과 intermediate normalization(BN)으로 "largely addressed"됐다고 인정한다.
> 그런데 ResNet이 다루는 degradation은 **BN을 쓴 뒤에도 남는** 문제라, 논문 §4.1은 vanishing gradient가 그 원인이 **아니라고** 배제한다.
> 즉 이 절은 틀린 게 아니라 **다른 시기의 문제**를 설명한다. 이 절을 읽고 → [R10]에서 배제 논증을 볼 것.

왜 층이 깊어지면 학습이 멈출까? 과거에는 활성화 함수로 앞서 배운 Sigmoid를 많이 썼습니다. 하지만 Sigmoid 함수는 미분했을 때 그 최댓값이 고작 0.25밖에 되지 않습니다. 역전파를 할 때는 연쇄 법칙에 의해 각 층의 미분값을 계속해서 곱해 나가는데, 0.25보다 작은 값들을 수십 번 곱하다 보면 그 값은 순식간에 0에 수렴해 버립니다. 결국 출력층의 오차 신호가 앞쪽 입력층까지 도달하기도 전에 희미해져 사라져버리고, 앞단 층들의 가중치는 전혀 업데이트되지 않는 치명적인 '기울기 소실(Vanishing Gradient)' 현상이 발생하게 됩니다.

### 6. ReLU (Rectified Linear Unit, 수정된 $y = x$ )

> **다리 → [R10].** 이 절의 "오차 신호를 손실 없이 전달"은 **gradient 소실 대응**으로는 맞다.
> 하지만 "그러니 깊이 문제는 해결됐다"로 읽으면 안 된다 — ReLU와 BN을 다 써도 plain-56은 plain-20보다 나쁘다([R02] Fig.1).
> 그 남은 문제가 ResNet의 출발점이다.

왜 Sigmoid를 버리고 ReLU를 쓰게 되었을까? 위에서 언급한 기울기 소실을 극복하기 위해서입니다. ReLU 함수($f(x) = \max(0, x)$)는 입력이 0보다 크면 $y=x$의 직선과 같아 미분값이 항상 '1'입니다. 1은 아무리 여러 번 거듭 곱해도 결코 작아지지 않죠. 덕분에 아무리 깊은 층을 쌓아도 역전파 시 오차 신호를 왜곡이나 손실 없이 그대로 앞단까지 뻥뻥 뚫어 전달해줍니다. 이 발견 덕분에 딥러닝이 수십~수백 층으로 깊어질 수 있는 결정적인 계기가 되었습니다.

### 7. BN (Batch Normalization, 배치 정규화)

> **다리 → [R09].** 논문은 BN을 conv 바로 뒤·activation 앞에 둔다. 쿡북 [C3-2]와 모든 `bias=False` 빈칸이 이 사실에 의존한다.

왜 데이터 분포를 억지로 맞출까? 신경망 층을 하나씩 통과할 때마다 가중치가 곱해지면서 데이터의 분포가 한쪽으로 쏠리거나 퍼지는 현상(Internal Covariate Shift)이 생깁니다. 이러면 다음 층이 학습하기 너무 힘들어집니다. 각 층에 들어가는 입력을 미니배치 단위로 평균을 0, 분산을 1로 깔끔하게 정돈해 주면 최적화 지형이 부드러워져 학습 속도가 폭발적으로 증가하고 초기 가중치 설정에 대한 민감도도 떨어집니다.

## Chapter 4. 모델의 평가와 함정 피하기

### 1. Validation Data (검증 데이터)

왜 학습 데이터를 100% 다 쓰지 않을까? 모델이 문제집의 '원리'를 이해한 것인지, 아니면 문제집의 '답안지'를 통째로 외워버린 것인지(Overfitting) 확인해야 하기 때문입니다. 학습에 단 한 번도 보여주지 않은 검증 데이터로 주기적인 모의고사를 쳐야, 실제 서비스에 투입했을 때 처음 보는 데이터도 잘 맞출 수 있는지(일반화 성능) 평가할 수 있습니다.

### 2. Overfitting (과적합)

> **다리 → [R02].** 아래 본문이 이미 degradation과의 차이를 짚는다. 퀴즈 Q1(1)이 요구하는 대조가 정확히 이것이다.

왜 발생할까? 모델이 너무 복잡하거나 학습을 과하게 오래 하면, 데이터에 숨어있는 진짜 '패턴'뿐만 아니라 쓸데없는 '노이즈(예: 고양이 뒤의 벽지 무늬)'까지 전부 학습해 버립니다. 참고: 이는 모델 깊이가 깊어져 학습 자체가 안 되는 Degradation(성능 저하)과는 다른 개념입니다.

### 3. Data Augmentation (데이터 증강)

왜 원본 이미지를 찌그러뜨리고 돌릴까? AI에게 고양이 사진 수십만 장을 주면 좋겠지만 현실은 데이터가 부족합니다. 사진을 좌우 반전하고, 확대하고, 색을 살짝 비틀어 새로운 데이터처럼 늘리면 과적합을 방지할 수 있습니다. 더 중요한 이유는, 이렇게 방해를 해야 모델이 '고양이는 뒤집혀 있어도 고양이다'라는 본질적인 특징(불변성)을 깨닫게 되기 때문입니다.

### 4. Dropout (드롭아웃)

왜 멀쩡히 학습 중인 노드들을 무작위로 꺼버릴까? 팀 과제를 할 때, 너무 똑똑한 한 명(특정 가중치)에게만 의존하면 그 사람이 없을 때 팀이 무너집니다. 매 학습(Batch)마다 노드의 끄는 스위치를 랜덤하게 내리면, 신경망은 특정 노드에 과도하게 의존하지 못하고 나머지 노드들이 골고루 특징을 분산해서 학습하게 되어 모델이 훨씬 튼튼해집니다.

## Chapter 5. CNN

### 1. CNN은 어떻게 인간의 사고방식을 흉내 냈을까?

왜 이런 구조가 나왔을까? 고양이를 볼 때 사람은 픽셀 하나하나를 보지 않습니다. 눈, 코, 귀 같은 '국소적인 특징(선, 모서리)'을 먼저 파악한 뒤 이를 조합해 형태를 인지합니다. CNN의 필터(도장) 역시 이미지 전체가 아니라 **아주 좁은 시야각(Receptive Field, 수용 영역)**씩만 집중해서 바라보며 특징을 추출하도록 인간 시각 피질의 원리를 수학적으로 모방했습니다.

### 2. 이미지 인식에서 FC 레이어가 가지는 문제

왜 이미지를 1차원 줄로 펴면(Flatten) 안 될까? 가로 세로가 있는 $28 \times 28$ 이미지를 길이 784의 1차원 끈으로 쭉 펴서 일반 신경망(FC Layer)에 넣는 순간, 픽셀의 바로 위, 아래, 좌우에 어떤 픽셀이 있었는지에 대한 '공간적 맥락(위치 정보)'이 완전히 찢겨 나갑니다. 코 바로 위에 눈이 있다는 구조적 정보가 사라져 버리기 때문에 이미지 분류에 치명적입니다.

### 3. 컨볼루션의 동작 방식

7.3.1 위치별 특징 추출: 필터(보통 $3 \times 3$ 크기의 돋보기)가 이미지의 왼쪽 위에서부터 오른쪽 아래까지 한 칸씩 미끄러지듯(Sliding Window) 이동합니다. 이때 겹치는 부분의 픽셀값과 필터 안의 가중치를 각각 곱하고 모두 더하는 연산을 수행합니다.

7.3.2 특징 맵 (Feature Map): 이렇게 돋보기로 이미지 전체를 훑고 지나가며 계산된 결과값들을 모아놓은 새로운 2차원 지도를 '특징 맵'이라고 합니다. 이 지도는 원본 이미지에서 특정 패턴이 어디에 묻어 있는지를 보여주는 흔적과 같습니다.

7.3.3 AI가 특징을 알아낸다!: 과거에는 전문가들이 "가로선을 찾는 필터는 이렇게 생겨야 해!"라며 아래처럼 직접 숫자를 짜넣었습니다.

$$\begin{bmatrix} 
1 & 1 & 1 \\ 
0 & 0 & 0 \\ 
-1 & -1 & -1 
\end{bmatrix}$$

하지만 CNN은 이 필터 안의 숫자(가중치 $W$)들을 초기에는 아무렇게나(무작위로) 둔 다음, 역전파를 통해 오차를 줄여가며 "강아지를 맞추려면 털 질감을 찾는 필터가 유리하군"이라며 컴퓨터가 스스로 저 숫자들을 정교하게 조각해 나갑니다.

### 4. 다채널 입력에 대한 컨볼루션

왜 필터는 두께를 가져야 할까? 컬러 이미지는 Red, Green, Blue 3개의 채널(깊이)이 겹쳐진 입체적인 데이터(텐서)입니다. 빨강, 초록, 파랑 3장의 투명한 셀로판지가 겹쳐져 있다고 생각하면 쉽습니다. 이를 한 번에 투과해서 보려면 돋보기(필터) 역시 똑같이 두께가 3장이어야 합니다. 즉, $3 \times 3 \times 3$ 두께를 가진 필터가 RGB 3장을 한꺼번에 훑어 계산한 뒤, 하나의 값으로 꾹 눌러서 단 1장의 얇은 특징 맵으로 압축해 냅니다.

### 5. 1x1 컨볼루션의 의미

> **다리 → [R08] [R12].** projection shortcut(Option B, [C2-1])과 bottleneck의 압축·복원([C4-1] [C4-3])이 전부 이 연산이다.

크기가 1x1이면 공간도 못 보는데 왜 쓸까요? 1x1 컨볼루션은 가로/세로 영역은 넓게 보지 않고, 오직 '채널(셀로판지 장수)' 방향으로만 픽셀들을 섞어줍니다. 이전 층에서 채널이 256장으로 너무 두꺼워져서 연산이 무거울 때, 1x1 필터 64개를 통과시키면 가로세로 그림 크기는 유지하면서 두께만 64장으로 획기적으로 다이어트시킬 수 있습니다. 연산량을 지능적으로 통제하는 '두께 조절기' 역할입니다.

### 6. Padding & Stride

> **다리 → [R16].** `padding=1`·`stride=2`가 stage 경계 계약의 코드판이다 ([C5-4]).

Padding (패딩)은 왜 할까? 필터가 이미지를 훑다 보면 가장자리(테두리)에 있는 픽셀은 중앙 픽셀에 비해 덜 스쳐 지나가게 되어 정보가 유실되고, 지도의 크기도 점점 쪼그라듭니다. 이를 막기 위해 도화지 가장자리에 0이라는 가짜 여백을 둘러싸는(Zero-padding) 처리를 하여 모서리 정보도 챙기고 크기도 보존합니다.

Stride (보폭)는 왜 할까? 필터가 촘촘하게 1칸씩 이동하면 너무 느립니다. Stride를 2로 주어 2칸씩 성큼성큼 건너뛰며 훑으면, 디테일은 살짝 놓치더라도 전체적인 지도의 크기를 가로세로 절반으로 빠르게 압축할 수 있어 컴퓨터의 부담을 크게 덜어줍니다.

### 7. Pooling 레이어

> **다리 → [R17].** ResNet의 출력단은 FC 여러 층 대신 Global Average Pooling 하나를 쓴다 ([C5-3]).

왜 기껏 찾은 특징을 다시 뭉갤까? (Max Pooling 등)

위치가 조금 틀어져도 알아보게 하기 위해서(공간적 불변성): 강아지 귀가 사진의 정중앙에 있든 살짝 왼쪽에 있든, Max Pooling(가장 큰 값 하나만 뽑기)을 거치면 "어쨌든 이 구역 안에 귀가 존재한다"는 핵심 신호만 다음 층에 전달됩니다.

너무 자잘한 디테일은 버리고 해상도를 확 줄여서 컴퓨팅 자원 소모를 낮춥니다.

### 8. CNN의 전체 구조: 특징 추출부터 분류까지

두 가지 역할의 완벽한 분업화:

전반부 (Convolution + Pooling 반복): "이 이미지 안에 어떤 특징이 있나?"를 돋보기로 조사하는 눈(Eye)의 역할입니다. 얕은 층에서는 '선'이나 '점'을 찾고, 깊은 층으로 갈수록 이것들이 조립되어 '눈', '코', '바퀴' 같은 고차원적인 조각들을 찾아냅니다.

후반부 (FC Layer로 연결): 눈이 찾아낸 여러 장의 2차원 특징 지도들을, 뇌가 한눈에 볼 수 있도록 1차원 리스트로 길게 쭉 펴는 평탄화(Flatten) 작업을 거칩니다. 이 리스트를 일반 신경망(FC Layer)에 넘겨주면, 뇌는 "둥근 귀, 긴 수염이라는 단서들이 떴으니 정답 확률은 고양이 90%다!"라고 최종 결론을 내립니다.


---

<a id="part2"></a>
## 참고 2. 논문 가이드

### 2.1 논문 가이드(허브)

Week1은 전체 17개 R을 읽는 단계가 아니라, 아래 8개만 읽는 단계입니다. 나머지는 Week2/3에서 다시 등장합니다.

| R | 제목 | Week 1에서 확인할 것 |
| --- | --- | --- |
| [R01](#r01-깊이는-왜-중요한가) | 깊이는 왜 중요한가 | 층이 늘면 왜 좋아지는가, 근거는 이론인가 실험인가 |
| [R02](#r02-degradation--overfitting) | Degradation ≠ Overfitting | training error까지 오르는가, 왜 최적화 문제인가 |
| [R03](#r03-구성적-해constructed-solution-논증) | 구성적 해 논증 | "쌓으면 나빠진다"에 대한 반론의 구조 |
| [R04](#r04-hx-대신-fxhxx) | H(x) 대신 F(x)=H(x)−x | 재매개화와 F=0이 쉬운 이유 |
| [R05](#r05-덧셈이-성립하려면-차원이-같아야-한다-식1식2) | 덧셈이 성립하려면 차원이 같아야 | Eqn 1·2와 add 가능 조건 |
| [R08](#r08-option-abc--세-가지-차원-맞추기와-그-비용) | Option A/B/C | 세 방식, 비용, C를 버린 이유 |
| [R10](#r10-degradation은-vanishing-gradient가-아니다) | degradation은 vanishing gradient가 아니다 | 배제 논증 |
| [R11](#r11-residual-net의-결과) | Residual net의 결과 | plain 대비 ResNet의 역전 |

Q1~Q3는 이 8개로 충분합니다. Q4(R12)/Q5(R15)는 Week2 미리보기라 Week1 퀴즈가 아닙니다.

### 2.2 논문 정보와 참조 문법

- 논문: He, Zhang, Ren, Sun, *Deep Residual Learning for Image Recognition*, arXiv:1512.03385v1
  [source: sources/resnet-study/arXiv-1512.03385v1.tar.gz]
- 스터디 자료 4종: 치트시트 / 쿡북 / 빈칸 노트북 / 퀴즈
  [source: sources/resnet-study/]

## 참조 문법

| 표기 | 가리키는 것 |
| --- | --- |
| `[R05]` | 이 허브의 R 항목 |
| `[CS§n]` | 치트시트 n번 절 |
| `[Cn-m]` | 쿡북 n절 m번 항목 |
| `[N-k]` | 빈칸 노트북 k번 빈칸 |
| `[Qn]` | 퀴즈 n번 문항 |
| `[An]` | 퀴즈 모범답안 n번 문항 |

허브의 각 R은 자기를 참조하는 자료 좌표를 `자료 좌표` 칸에 전부 나열하고,
각 자료는 자기 절이 어느 R인지 밝힙니다 (**양방향**).

## 각 R 항목의 6칸 템플릿

| 칸 | 내용 |
| --- | --- |
| `논문 위치` | §번호, 식 번호, Table/Fig 번호 |
| `읽기 전 질문` | 이 대목을 읽기 **전에** 품고 갈 질문 1~2개 |
| `원문 핵심` | 영어 원문 발췌 1~2문장 (3줄 이내) |
| `확인 질문` | **답이 논문에만 있는** 질문 2~3개 + 어디를 볼지 |
| `해석 노트` | 논문이 **명시하지 않은 것**만 — 오해 교정·코드 연결·자료 간 모순 (3줄) |
| `자료 좌표` | `[CS§n] [Cn-m] [N-k] [Qn] [An]` |

읽는 법: `읽기 전 질문`을 품고 논문의 `논문 위치`를 편 다음, 읽고 나서 `확인 질문`에 답합니다.
`확인 질문`의 답이 허브만 보고 나온다면 그건 이 허브의 버그입니다 — 답은 논문에만 있어야 합니다.

## 범위

이 허브가 덮는 범위는 스터디 4주가 다루는 **§1, §3.1~§3.4, §4.1~§4.2**뿐입니다.

**범위 밖 (의도적으로 다루지 않음)**

- §2 Related Work
- §4.3 Object Detection on PASCAL and MS COCO
- Appendix 전부 (§A Object Detection Baselines, §B Object Detection Improvements, §C ImageNet Localization)

## 주차별 읽기 경로

R 번호는 **논문 순서**라 학습 순서와 다릅니다. 주차별로는 이 순서를 따릅니다.

| 주차             | R 범위                            | 비고                                  |
| -------------- | ------------------------------- | ----------------------------------- |
| Week 1 (논문 정독) | R01 R02 R03 R04 R05 R08 R10 R11 | 개념과 논증                              |
| Week 2 (구현)    | R05 R06 R07 R15 R16 R17 R12     | 노트북 빈칸 순서(cell 9→13→17→25→27)대로     |
| Week 3 (튜닝)    | R13 R15 R14                     | R13은 baseline, 리그전은 여기서 의도적으로 벗어납니다 |
| Week 4 (분석)    | R14 R02 R10                     | 1202층 overfitting이 R02·R10 쌍을 닫는 논증 |

논문 순서대로만 읽으면 R15·R16이 맨 뒤에 오는데, 노트북 cell 25·27은 그 둘 없이는 채울 수 없습니다.
이 표가 그 역전을 막습니다.

## 목차

### §1 Introduction

| ID | 제목 |
| --- | --- |
| [R01](#r01-깊이는-왜-중요한가) | 깊이는 왜 중요한가 |
| [R02](#r02-degradation--overfitting) | Degradation ≠ Overfitting |
| [R03](#r03-구성적-해constructed-solution-논증) | 구성적 해(constructed solution) 논증 |

### §3.1~§3.2 잔차 학습의 정의와 shortcut

| ID | 제목 |
| --- | --- |
| [R04](#r04-hx-대신-fxhxx) | H(x) 대신 F(x)=H(x)−x |
| [R05](#r05-덧셈이-성립하려면-차원이-같아야-한다-식1식2) | 덧셈이 성립하려면 차원이 같아야 한다 (식1·식2) |
| [R06](#r06-post-activation-왜-relu가-덧셈-뒤인가) | Post-activation: 왜 ReLU가 덧셈 *뒤*인가 |

### §3.3~§3.4 아키텍처와 구현

| ID | 제목 |
| --- | --- |
| [R07](#r07-plain-net과-residual-net을-왜-그렇게-짝지었나) | Plain net과 Residual net을 왜 그렇게 짝지었나 |
| [R08](#r08-option-abc--세-가지-차원-맞추기와-그-비용) | Option A/B/C — 세 가지 차원 맞추기와 그 비용 |
| [R09](#r09-구현-설정--bn-위치he-initimagenet-스케줄) | 구현 설정 — BN 위치·He init·ImageNet 스케줄 |
| [R16](#r16-stage-구조와-downsampling-좌표) | Stage 구조와 downsampling 좌표 |
| [R17](#r17-출력단-gap--fc) | 출력단: GAP + FC |

### §4.1 ImageNet 실험

| ID | 제목 |
| --- | --- |
| [R10](#r10-degradation은-vanishing-gradient가-아니다) | degradation은 vanishing gradient가 **아니다** |
| [R11](#r11-residual-net의-결과) | Residual net의 결과 |
| [R12](#r12-bottleneck과-더-깊은-모델) | Bottleneck과 더 깊은 모델 |

### §4.2 CIFAR-10 실험 (스터디 구현의 직접 근거)

| ID | 제목 |
| --- | --- |
| [R13](#r13-cifar-10-학습-설정-논문-baseline) | CIFAR-10 학습 설정 (논문 baseline) |
| [R14](#r14-실험-결과-읽는-법) | 실험 결과 읽는 법 |
| [R15](#r15-6n2-규칙--option-a-고정--small-stem) | 6n+2 규칙 · Option A 고정 · small stem |

> R16·R17은 논문 위치가 §3.3이라 §3.3~3.4 묶음에 두었습니다. 자료(치트시트 §4·§6, 쿡북 `[5]`, 노트북 Step 16·17)가
> 실제로 쓰는 개념인데 담당 R이 없어 신설한 항목입니다.

---

## R01 깊이는 왜 중요한가

- **논문 위치**: §1 첫 2문단 (`sec:intro`)
- **읽기 전 질문**
    - 층을 쌓으면 정확히 **무엇이** 좋아진다는 주장입니까?
    - 그 주장의 근거로 논문이 든 것은 이론입니까, 실험 결과입니까?
- **원문 핵심**
    - "the ``levels'' of features can be enriched by the number of stacked layers (depth)"
    - "network depth is of crucial importance"
- **확인 질문**
    - 1) 논문이 예로 든 "very deep" 모델의 깊이 범위는 `___`층 ~ `___`층입니까? (§1 2문단에서 두 인용 모델의 깊이를 찾아 적으세요)
    - 2) 저자는 깊이의 중요성을 **자기 실험**으로 논증합니까, 아니면 선행 연구를 인용해 전제로 깔고 넘어갑니까? 근거가 되는 문장 하나를 찾으세요.
    - 3) 2문단 끝에서 "vanishing/exploding gradients"가 **이미 해결된 문제**로 처리되는데, 무엇으로 해결됐다고 적혀 있습니까? (두 가지)
- **해석 노트**
    - 이 항목은 동기 전용이라 스터디 자료 어디도 참조하지 않습니다 — 코드로 옮길 것이 없습니다.
    - 하지만 여기서 gradient 문제를 미리 치워둔 것이 [R10]의 배제 논증을 가능하게 하는 사전 작업입니다. 즉 R01은 R10의 전제입니다.
- **자료 좌표**: [NB 학습목표]

---

## R02 Degradation ≠ Overfitting

- **논문 위치**: §1 4문단, `fig:teaser`(Fig.1) — CIFAR-10, plain 20층 vs 56층
- **읽기 전 질문**
    - "깊은 모델이 더 나쁘다"를 봤을 때 보통 overfitting을 의심합니다.
    - 그 의심을 **한 장의 그림으로** 기각하려면 무엇을 보여야 합니까?
- **원문 핵심**: "such degradation is *not caused by overfitting*, and adding more layers to a suitably deep model leads to *higher training error*"
- **확인 질문**
    - 1) Fig.1의 두 패널(left/right)은 각각 무슨 error입니까? 56층이 20층보다 나쁜 것이 **양쪽 다**인가, 한쪽뿐입니까?
    - 2) Fig.1에서 20층과 56층의 최종값을 읽어 채우세요: train error 20층=___% 56층=___%, test error 20층=___% 56층=___%.
    - 3) 이 그림만 놓고 "56층이 overfit 됐다"고 말할 수 있습니까? 그 판정에 필요한 정보가 Fig.1의 어느 패널에 있는지 짚으세요.
- **해석 노트**
    - 학습자 최대 오해 지점: "깊으면 overfit"은 **train error가 낮을 때만** 성립하는 진단입니다.
    - Fig.1은 train부터 지고 있으므로 일반화 문제가 아니라 **최적화 문제**입니다.
    - 진짜 overfitting 사례는 논문 안에 딱 하나 있습니다 — 1202층([R14]).
    - 그 둘을 나란히 놓는 것이 Week 4의 논증입니다.
- **자료 좌표**: [Q1] [A1] [A2] [NB 학습목표]

---

## R03 구성적 해(constructed solution) 논증

- **논문 위치**: §1 5문단 "There exists a solution *by construction*…"
- **읽기 전 질문**: 깊은 모델이 얕은 모델보다 **원리상** 나쁠 수 없다는 것을 학습 없이 증명하려면 어떤 모델을 손으로 지어 보이면 됩니까?
- **원문 핵심**: "There exists a solution *by construction* to the deeper model: the added layers are *identity* mapping, and the other layers are copied from the learned shallower model." / "our current solvers on hand are unable to find solutions that are comparably good or better than the constructed solution"
- **확인 질문**
    - 1) 구성적 해에서 추가된 층이 맡는 mapping은 무엇이며, 나머지 층의 가중치는 어디서 옵니까?
    - 2) 이 구성이 성립하면 깊은 모델의 training error에 대해 무엇이 따라 나옵니까? (5문단에서 그 결론 문장을 찾으세요)
    - 3) 논문은 실패의 책임을 **모델 표현력**에 두는가 **solver**에 둡니까? 그 판정이 드러나는 단어를 원문에서 집으세요.
- **해석 노트**
    - 이 논증은 존재 증명일 뿐 도달 가능성 증명이 아니다 — "있다"와 "SGD가 찾는다"는 다릅니다.
    - 그 간극이 곧 논문의 문제 정의이고, [R04]의 F(x)=H(x)−x는 그 간극을 **좁히는 재매개화**이지 새 표현력을 주는 게 아닙니다.
    - identity를 학습으로 맞추는 대신 기본값으로 깔아 준다는 뜻.
- **자료 좌표**: [Q2] [A2]

---

## R04 H(x) 대신 F(x)=H(x)−x

- **논문 위치**: §3.1 Residual Learning (`sec:motivation`) 전체 3문단
- **읽기 전 질문**
    - 두 형태가 **표현력은 같다**면, 왜 굳이 바꿉니까?
    - 논문이 기대하는 이득은 표현력인가 다른 무엇입니까?
- **원문 핵심**: "we explicitly let these layers approximate a residual function $\mathcal{F}(\ve{x}):=\mathcal{H}(\ve{x})-\ve{x}$" / "Although both forms should be able to asymptotically approximate the desired functions (as hypothesized), the ease of learning might be different."
- **확인 질문**
    - 1) identity가 최적일 때, 잔차 형태에서 solver가 해야 할 일은 무엇입니까? 원래 형태에서는? (2문단 마지막 문장)
    - 2) 3문단에서 저자가 identity mapping의 최적성에 대해 취하는 입장은 무엇입니까? 그 입장을 담은 핵심 동사 하나를 원문에서 찾아 적으세요.
    - 3) 이 재정식화가 옳다는 **실험적 증거**로 논문이 가리키는 그림 번호는 무엇입니까? (그 그림은 §4.2에 있습니다 → [R14])
- **해석 노트**
    - §1의 구성적 해 논증([R03])이 남긴 간극을 메우는 자리입니다 — 논증은 §1, 처방은 §3.1, 증거는 §4.2 `fig:std`로 세 곳에 흩어져 있습니다.
    - 코드로는 `out = F(x) + x` 한 줄이지만 그 한 줄이 사는 이유는 이 셋을 이어야 보입니다.
    - 각주가 근사 가설 자체를 open question으로 인정하는 점도 놓치지 말 것.
- **자료 좌표**: [CS§0] [Q2] [A2] [N-11] [N-12] [N-13] [N-14] [N-15] [N-16] [NB 학습목표] [NB 0) 도입]

---

## R05 덧셈이 성립하려면 차원이 같아야 한다 (식1·식2)

- **논문 위치**: §3.2 Identity Mapping by Shortcuts — 식(1) `eq:identity`, 식(2) `eq:transform`
- **읽기 전 질문**
    - `F(x) + x`라는 덧셈이 성립하려면 두 항이 무엇을 공유해야 합니까?
    - 그 조건이 깨지는 순간은 네트워크의 **어디**입니까?
- **원문 핵심**: "The dimensions of $\ve{x}$ and $\mathcal{F}$ must be equal in Eqn.(1). If this is not the case (\eg, when changing the input/output channels), we can perform a linear projection $W_{s}$…"
- **확인 질문**
    - 1) 식(1)의 shortcut이 파라미터·계산량에 미치는 영향을 논문은 어떻게 서술합니까? 그 서술이 **비교 실험**에서 왜 중요합니까?
    - 2) 식(2)의 $W_s$는 언제 쓰이는가 — 항상인가, 특정 조건에서만입니까? 근거 문장을 찾으세요.
    - 3) $\mathcal{F}$가 **1층뿐**이면 식(1)은 무엇과 비슷해지고, 저자는 거기서 이득을 관찰했습니까?
- **해석 노트**
    - 조건이 깨지는 자리는 **stage 경계 딱 하나**다 — 채널이 2배, 맵이 절반 되는 지점([R16]).
    - 그 외 블록은 전부 identity로 충분합니다.
    - 그리고 conv에서 "차원이 같다"는 (C,H,W) 셋 다 같다는 뜻이지 채널만이 아니다 — 노트북 Option A 빈칸이 stride 슬라이싱과 zero-pad를 **둘 다** 요구하는 이유가 이것.
- **자료 좌표**: [C1-2] [C2] [C3-4] [CS§0] [CS§1] [A2] [A3] [NB 2) Option B] [N-5] [N-6] [N-10] [N-16] [N-7] [N-8] [N-9] [NB Option A/B 용어] [NB 0) 도입] [N-2] [N-3] [N-4]

---

## R06 Post-activation: 왜 ReLU가 덧셈 *뒤*인가

- **논문 위치**: §3.2 "We adopt the second nonlinearity after the addition", `fig:block`(Fig.2)
- **읽기 전 질문**
    - 블록 안에 ReLU가 두 번 나옵니다.
    - 두 번째 ReLU를 덧셈 **앞**에 두면 무엇이 달라집니까?
- **원문 핵심**: "The operation $\mathcal{F}+\ve{x}$ is performed by a shortcut connection and element-wise addition. We adopt the second nonlinearity after the addition (\ie, $\sigma(\ve{y})$, see Fig.2)."
- **확인 질문**
    - 1) Fig.2에서 ReLU는 총 몇 번 나오고, 각각 덧셈 기호 기준으로 앞인가 뒤입니까?
    - 2) §3.2는 Fig.2의 2층 블록에서 $\mathcal{F}$를 어떤 식으로 적습니까? 그 식 안에 $\sigma$가 몇 번 나오며, 그것은 Fig.2의 어느 ReLU에 해당합니까?
    - 3) 논문은 이 배치를 "adopt"한다고만 하는데, **왜** 그래야 하는지 §3.2에서 근거를 댑니까? (대지 않는다면 그 사실 자체가 답입니다)
- **해석 노트**
    - 논문은 근거 없이 채택만 합니다 — 이 선택이 논쟁이 되는 건 후속 v2 논문(He et al.
    - 2016, *Identity Mappings in Deep Residual Networks*)에서입니다.
    - **이 논문(v1)의 내용이 아닙니다.** 덧셈 뒤 ReLU를 빠뜨리면 학습은 돌아가고 성능만 조용히 떨어져 디버깅이 어렵습니다.
    - 블록 내 첫 ReLU는 conv1-BN1 뒤라 shortcut 가지에는 ReLU가 없습니다 — identity 경로가 선형 통로로 남는 이유.
- **자료 좌표**: [C3-3] [C3-4] [C3] [CS§2] [NB 3) BasicBlock] [N-14] [N-15] [N-17]

---

## R07 Plain net과 Residual net을 왜 그렇게 짝지었나

- **논문 위치**: §3.3 'Plain Network'·'Residual Network' 두 소제목, `fig:arch`(Fig.3 middle/right)
- **읽기 전 질문**: 두 네트워크를 비교해 "shortcut 덕분"이라 결론 내리려면, 두 모델이 shortcut 말고 무엇무엇을 공유해야 합니까?
- **원문 핵심**: "Based on the above plain network, we insert shortcut connections which turn the network into its counterpart residual version." / "The identity shortcuts can be directly used when the input and output are of the same dimensions (solid line shortcuts in Fig.3)."
- **확인 질문**
    - 1) Fig.3 middle과 right는 **몇 개의 weighted layer**를 갖습니까? FLOPs는 각각 얼마입니까? (caption에서 읽으세요)
    - 2) 'Residual Network' 소제목 첫 문장은 residual net이 plain net으로부터 어떻게 만들어졌다고 적습니까? 그 문장을 옮기세요.
    - 3) Fig.3 right에서 실선 shortcut과 점선 shortcut의 차이는 무엇입니까? 점선은 그림의 어느 위치에 몰려 있습니까?
- **해석 노트**
    - 대조군 설계가 이 실험의 전부입니다 — 파라미터·깊이·너비·연산량이 같아야 [R11]의 역전을 shortcut 하나로 돌릴 수 있다([R05]의 "no extra parameter"가 여기서 값을 합니다).
    - 설계 규칙 (i)(ii)는 이 항목이 아니라 [R16] 소유입니다.
    - 코드로는 plain/residual이 `use_shortcut` 플래그 하나 차이여야 공정한 비교가 됩니다.
- **자료 좌표**: [C3] [CS§2] [NB 3) BasicBlock] [N-7] [N-8] [N-9]

---

## R08 Option A/B/C — 세 가지 차원 맞추기와 그 비용

- **논문 위치**: §3.3 끝 (A·B **둘만** 정의) + §4.1 'Identity vs Projection Shortcuts' (**C는 여기서만 정의**), `tab:10crop`(Table 3)
- **읽기 전 질문**: 차원이 늘어나는 자리에서 shortcut을 맞추는 방법이 여럿이라면, 각각의 **비용**(파라미터·연산·학습 가능성)은 어떻게 다릅니까?
- **원문 핵심**: "(A) The shortcut still performs identity mapping, with extra zero entries padded for increasing dimensions. This option introduces no extra parameter; (B) The projection shortcut in Eqn.(2) is used to match dimensions (done by 1×1 convolutions)."
- **확인 질문**
    - 1) §3.3에서 저자가 고려한 옵션은 **몇 개**입니까? C는 어느 절에서 처음 정의됩니까? A/B/C 각각의 정의를 §4.1 문장 그대로 옮겨 적으세요.
    - 2) Table 3에서 세 옵션의 top-1 error를 읽어 채우세요: A=___% B=___% C=___%. B가 A보다 나은 이유로 저자가 든 문장은 무엇입니까?
    - 3) C가 가장 좋은데도 논문이 C를 **쓰지 않는** 이유 두 가지를 §4.1 마지막 두 문장에서 찾으세요. 그 이유가 [R12] bottleneck과 어떻게 연결됩니까?
- **해석 노트**
    - 함정: 논문의 결론은 "A/B/C 중 뭐가 낫냐"가 아니라 **차이가 작다**이고, 거기서 degradation의 원인이 shortcut 종류가 아님이 따라 나옵니다. A의 비용은 두 겹입니다. ① **논문이 말하는 것**(§4.1): zero-pad된 차원은 residual 학습을 하지 않습니다. ② **논문에 없는 것**: stride 슬라이싱 `x[:, :, ::2, ::2]`가 픽셀의 3/4를 버립니다 — 구현을 봐야 보이는 비용입니다.
    - CIFAR는 A로 고정([R15]).
- **자료 좌표**: [C1-1] [C1-2] [C1] [C2] [CS§1] [Q3] [A3] [A4] [A5] [NB 2) Option B] [N-5] [N-6] [NB Option A/B 용어] [NB 1) Option A] [N-1] [N-2] [N-3] [N-4]

---

## R09 구현 설정 — BN 위치·He init·ImageNet 스케줄

- **논문 위치**: §3.4 Implementation (`sec:impl`)
- **읽기 전 질문**
    - BN을 conv **뒤·activation 앞**에 두면 conv의 bias 항은 어떻게 됩니까?
    - 이 배치는 코드 한 줄에 어떻게 나타납니까?
- **원문 핵심**: "We adopt batch normalization (BN) right after each convolution and before activation" / "We initialize the weights as in [13] and train all plain/residual nets from scratch."
- **확인 질문**
    - 1) BN이 들어가는 위치를 §3.4의 원문 표현 그대로 적으세요. 그 표현대로면 conv·BN·activation 셋의 순서는 어떻게 됩니까?
    - 2) ImageNet 학습 설정을 채우세요: batch=___, 초기 lr=___, lr을 ÷10 하는 **조건**은 무엇인가(고정 iteration인가 다른 기준입니까?), 총 ___×10⁴ iterations, weight decay=___, momentum=___.
    - 3) 저자가 **쓰지 않는다**고 명시한 정규화 기법은 무엇이며, 왜입니까?
- **해석 노트**
    - BN이 conv 바로 뒤라 `nn.Conv2d(..., bias=False)`가 정답입니다 — BN의 β가 bias를 대신하므로 conv bias는 학습되되 효과 없이 낭비됩니다(논문은 이 코드 함의를 말하지 않습니다).
    - ÷10 조건이 **plateau 기준**인 점이 [R13] CIFAR의 32k/48k **고정 스텝**과 다릅니다.
    - "as in [13]"이 He 초기화(PyTorch `kaiming_normal_`)이고, 가중치를 **0 근처**로 두는 이 관행이 [R04]의 "residual을 0으로 미는 게 쉽다"는 논증의 숨은 전제입니다 — 그 연결은 논문이 말하지 않습니다(모범답안 `(2-a)` 부연).
- **자료 좌표**: [C3-1] [C3-2] [C3] [N-11] [N-12] [N-13] [N-14] [N-15] [NB 7) Train/Eval] [LG cell11]

---

## R10 degradation은 vanishing gradient가 *아니다*

- **논문 위치**: §4.1 'Plain Networks' 마지막 2문단 + 각주, `fig:imagenet`(Fig.4 left) — ImageNet 18층 vs 34층
- **읽기 전 질문**
    - "gradient가 사라져서 그렇다"는 가설을 **배제**하려면 어떤 관찰을 제시해야 합니까?
    - 배제 논증은 원인 규명과 무엇이 다릅니까?
- **원문 핵심**: "We argue that this optimization difficulty is *unlikely* to be caused by vanishing gradients. These plain networks are trained with BN, which ensures forward propagated signals to have non-zero variances."
- **확인 질문**
    - 1) 저자가 vanishing gradient를 배제하며 든 근거는 **몇 가지**이고 각각 forward인가 backward입니까? (해당 문장을 그대로 옮기세요)
    - 2) 34층 plain이 "solver가 어느 정도 작동한다"는 증거로 제시된 것은 무엇입니까?
    - 3) 각주는 어떤 추가 실험을 했고 결과가 어땠습니까? 그 실험이 배제하는 가설은 무엇입니까?
    - 4) 이 문단이 원인 규명으로 끝나는지 확인하세요 — 저자가 자기 설명에 붙인 동사를 그대로 적고, 이 절이 어떤 문장으로 끝나는지 보세요.
- **해석 노트**
    - [R02]와 짝이다: R02는 overfitting을, R10은 vanishing gradient를 배제합니다.
    - 둘 다 배제일 뿐 원인 규명이 아니고 논문은 future work로 남깁니다 — "ResNet이 gradient 소실을 해결했다"는 요약은 논문을 거꾸로 읽은 것입니다.
    - [R01]에서 gradient 문제를 치워둔 것이 이 배제의 전제.
- **자료 좌표**: [Q1] [A1]

---

## R11 Residual net의 결과

- **논문 위치**: §4.1 'Residual Networks' 3개 관찰, `tab:plain_vs_shortcut`(Table 2), `fig:imagenet`(Fig.4 right)
- **읽기 전 질문**: shortcut을 넣기 전후로 "18층 vs 34층"의 대소 관계가 어떻게 바뀌습니까? 파라미터는 얼마나 늘었습니까?
- **원문 핵심**: "the situation is reversed with residual learning -- the 34-layer ResNet is better than the 18-layer ResNet" / "So they have *no extra parameter* compared to the plain counterparts."
- **확인 질문**
    - 1) Table 2의 네 칸을 채우세요: plain-18=___ plain-34=___ ResNet-18=___ ResNet-34=___ (top-1 err %). 각 열에서 18층과 34층의 대소를 비교하고, 두 열의 결과를 나란히 적으세요.
    - 2) 이 실험에서 쓴 shortcut 옵션은 A/B/C 중 무엇입니까? 그 선택이 "no extra parameter" 주장에 왜 필수입니까?
    - 3) 18층에서는 plain과 ResNet의 최종 정확도가 비슷한데, 그럼 18층에서 ResNet의 이득은 무엇으로 나타납니까? (Fig.4 left vs right를 비교해 답하세요)
- **해석 노트**
    - 세 번째 관찰이 가장 자주 잘려 나간다: **얕으면 이득이 정확도가 아니라 수렴 속도로만 나타납니다.** 이것이 스터디 리그전(작은 모델·짧은 예산)에서 ResNet 효과가 기대만큼 안 보일 수 있는 이유이기도 합니다.
    - 그리고 "역전"이 성립하는 건 [R07]의 대조군 설계가 다른 변수를 모두 묶어 뒀기 때문입니다.
- **자료 좌표**: [NB 8) 실습]

---

## R12 Bottleneck과 더 깊은 모델

- **논문 위치**: §4.1 'Deeper Bottleneck Architectures' + 각주, `fig:block_deeper`(Fig.5), `tab:arch`(Table 1)
- **읽기 전 질문**
    - 층을 3배로 늘리면서 연산량을 비슷하게 유지하려면 무엇을 좁혀야 합니까?
    - 그 좁힘이 shortcut 쪽에는 어떤 제약을 만드습니까?
- **원문 핵심**: "The three layers are 1×1, 3×3, and 1×1 convolutions, where the 1×1 layers are responsible for reducing and then increasing (restoring) dimensions, leaving the 3×3 layer a bottleneck with smaller input/output dimensions."
- **확인 질문**
    - 1) Fig.5 right에서 세 conv의 채널 수를 읽어 채우세요: 1×1 ___ → 3×3 ___ → 1×1 ___. 이 세 값 사이에 어떤 관계가 보이습니까?
    - 2) bottleneck에서 identity shortcut을 projection으로 바꾸면 어떻게 되는지 논문이 정량적으로 말하는 문장을 찾아 그대로 옮기세요.
    - 3) Table 1에서 50층의 conv2_x~conv5_x 블록 반복 수를 읽으세요: [___, ___, ___, ___]. 101층·152층은 어느 stage에서 늘어나습니까?
    - 4) 각주는 bottleneck을 쓰는 이유를 무엇이라고 밝히습니까? 해당 표현을 그대로 적으세요.
- **해석 노트**
    - expansion=4가 논문 본문에 숫자로 적혀 있지 않습니다 — Fig.5의 64/64/256에서 **읽어내야** 나옵니다.
    - 구현에서 `planes`와 `planes*expansion`을 혼동하면 shortcut 채널이 어긋나 shape 에러가 나는데, 이 클래스의 버그는 "in_channels가 이전 블록의 **출력**(=planes*4)"이라는 계약을 놓쳐서 생긴다([R16]).
    - 또 identity가 여기서는 취향이 아니라 **비용 문제**입니다: 양 끝이 고차원이라 projection 하나가 블록 전체만큼 비싸집니다 — [R08]에서 C를 버린 결정이 여기서 값을 합니다.
    - 각주가 말하듯 bottleneck은 정확도가 아니라 **예산** 때문에 씁니다.
    - CIFAR 구현([R15])은 bottleneck을 쓰지 않으므로 이 항목은 Week 2 후반 확장 과제에 해당합니다.
- **자료 좌표**: [CS§3] [Q4] [A3] [A4] [NB 4) Bottleneck] [NB Appendix ImageNet] [LG cell9] [N-23] [N-25]

---

## R13 CIFAR-10 학습 설정 (논문 baseline)

- **논문 위치**: §4.2, 아키텍처 표 아래 학습 설정 문단 + 110층 warm-up 문단
- **읽기 전 질문**
    - ImageNet 설정([R09])과 CIFAR 설정 중 **무엇이 같고 무엇이 다른가**?
    - lr을 낮추는 기준이 두 곳에서 같습니까?
- **원문 핵심**: "We start with a learning rate of 0.1, divide it by 10 at 32k and 48k iterations, and terminate training at 64k iterations, which is determined on a 45k/5k train/val split."
- **확인 질문**
    - 1) 다음을 채우세요: batch=___, 초기 lr=___, ÷10 시점 ___k·___k iter, 종료 ___k iter, weight decay=___, momentum=___. 이 중 [R09] ImageNet과 **다른** 항목에 표시하세요.
    - 2) data augmentation은 무엇 무엇입니까? 테스트 시에는 몇 개의 view를 쓰습니까?
    - 3) 110층 문단을 읽으세요 — 이 깊이에서 학습 절차가 달라집니까? 달라진다면 무엇이 어떻게 바뀌고, 원래 스케줄로 돌아가는 기준은 무엇입니까?
- **해석 노트**
    - 이 설정은 **리그전의 근거가 아니라 리그전이 의도적으로 벗어난 baseline**입니다 — 아래 대조표를 볼 것.
    - 그리고 32k/48k는 CIFAR 값이고 ImageNet은 plateau 기준이라, 둘을 섞어 적는 것이 흔한 오답이다([R09]).
    - 110층 warm-up은 "깊으면 초반이 불안정하다"는 신호이지 residual이 안 통한다는 뜻이 아닙니다.
- **자료 좌표**: [NB 7) Train/Eval] [NB 8) 실습] [LG cell0] [LG cell11] [LG cell5]

**논문 baseline vs 3주차 리그전** — 리그전은 이 표에서 **의도적으로 벗어납니다**. *왜 벗어나도 되는지*가 3주차의 진짜 교육 포인트입니다.

| | 논문 §4.2 (R13) | Week 3 리그전 (cell 6, 12) |
| --- | --- | --- |
| 데이터 | 50k 전체, 45k/5k split | `TRAIN_SAMPLES_FIXED = 10_000` / `VALID_SAMPLES_FIXED = 2_000` |
| 예산 | 64k iterations | `EPOCHS_FIXED = 25` (epoch 기반) |
| 스케줄 | MultiStep, 32k/48k에서 ÷10 | `CosineAnnealingLR(T_max=EPOCHS_FIXED)` |
| batch | 128 | `BATCH_SIZE_FIXED = 128` (일치) |

생각할 거리: 25 epoch·10k 샘플이라는 예산 안에서 32k/48k MultiStep을 그대로 쓰면 **첫 감쇠 시점에 도달하기도 전에** 학습이 끝납니다.
리그전 TUNE 항목(`LR`, `WEIGHT_DECAY`, `MOMENTUM`, `GRAD_ACCUM`, optimizer/scheduler)이 논문의 어느 선택에 대응하는지 하나씩 짚어 보세요.

---

## R14 실험 결과 읽는 법

- **논문 위치**: §4.2 — `tab:cifar`(Table 6), `fig:cifar`(Fig.6), `fig:std`(Fig.7), 'Analysis of Layer Responses' + 'Exploring Over 1000 layers'
- **읽기 전 질문**
    - 표 한 줄에서 읽어야 할 축은 몇 개인가(깊이·파라미터·error)?
    - 어느 지점에서 "깊을수록 좋다"가 **깨지는가**?
- **원문 핵심**: "The testing result of this 1202-layer network is worse than that of our 110-layer network, although both have similar training error. We argue that this is because of overfitting."
- **확인 질문**
    - 1) Table 6에서 ResNet 계열만 뽑아 채우세요: 20층 ___M/___% · 56층 ___M/___% · 110층 ___M/___% · 1202층 ___M/___%. 깊이-error 곡선이 꺾이는 지점은 어디입니까?
    - 2) §4.2 마지막 문단에서 1202층의 training error와 test error를 각각 읽으세요: train=___ test=___%. 110층과 비교했을 때 두 지표가 각각 어떻게 다릅니까? 저자는 이 결과를 무엇으로 설명하습니까?
    - 3) Fig.7에서 ResNet과 plain 중 어느 쪽 response std가 더 작습니까? 20/56/110층을 비교하면 깊어질수록 std는 어떻게 됩니까? 이 관찰이 §3.1의 어떤 주장을 뒷받침하습니까?
    - 4) Fig.6 left에서 plain-110이 그래프에 없는 이유는 무엇입니까? (caption을 읽으세요)
- **해석 노트**
    - 1202층은 논문 **유일의 진짜 overfitting** 사례라 [R02]의 대조군이 됩니다 — "train은 잘 되는데 test만 나쁘다"가 있어야 Fig.1이 왜 overfitting이 아닌지 대조로 확정됩니다.
    - Fig.7은 §3.1([R04])의 "residual은 0에 가깝다" 가설을 닫는 고리입니다.
    - Week 4 로그 분석은 이 세 그림 읽는 법이 전부.
- **자료 좌표**: [NB 8) 실습] [LG cell13] [LG cell15]

---

## R15 6n+2 규칙 · Option A 고정 · small stem

- **논문 위치**: §4.2 아키텍처 문단 + 그 아래 요약 표(output map size / #layers / #filters)
- **읽기 전 질문**
    - 32×32 입력에 ImageNet stem(7×7 stride 2 + maxpool)을 그대로 쓰면 맵 크기가 어떻게 됩니까?
    - 왜 CIFAR는 다른 stem을 써야 합니까?
- **원문 핵심**: "The first layer is 3×3 convolutions. Then we use a stack of $6n$ layers with 3×3 convolutions on the feature maps of sizes {32,16,8} respectively, with $2n$ layers for each feature map size." / "There are totally $6n$+2 stacked weighted layers."
- **확인 질문**
    - 1) 6n+2에서 `6n`과 `+2`는 각각 무엇을 세습니까? 논문이 실험한 n 값 집합을 §4.2에서 모두 찾아 적고, 각각의 총 층수를 계산하세요.
    - 2) 표에서 읽어 채우세요 — feature map 크기 {___, ___, ___}, 필터 수 {___, ___, ___}, 각 크기의 층 수 ___. 세 stage의 층 수가 서로 같습니까? 다르다면 왜인지 stem을 세는 방식과 연결해 설명하세요.
    - 3) shortcut은 총 몇 개이며, 어느 옵션(A/B/C)으로 **고정**됩니까? 그 고정이 "plain과 파라미터 수가 정확히 같다"는 주장에 왜 필요합니까?
    - 4) 네트워크의 마지막 두 층은 무엇입니까? ([R17])
- **해석 노트**
    - 구현 시 자주 틀리는 곳 셋.
    - (a) `+2`는 stem conv 1층과 최종 FC 1층입니다 — GAP은 학습 파라미터가 없어 세지 않습니다.
    - 그래서 `(depth-2) % 6 == 0`이 유효성 검사가 되고, 노트북 cell 27이 정확히 이걸 묻습니다.
    - (b) stem이 3×3 stride 1 **단일 conv**이고 maxpool이 없습니다 — ImageNet stem을 복붙하면 32×32가 8×8로 시작해 stage 구조가 무너집니다.
    - (c) 각 stage는 2n층 = **n개 블록**(블록당 conv 2개)이라 `[n,n,n]`이 나옵니다 — 층 수와 블록 수를 혼동하면 정확히 2배가 어긋납니다.
    - 그리고 CIFAR가 Option A로 고정된 탓에 [R08]의 A/B/C 비교는 여기서 재현되지 않습니다 — 스터디 코드에 projection 경로가 있어도 CIFAR 기본 경로는 A입니다.
    - 논문 baseline([R13])의 shortcut 개수 3n도 이 구조에서 곧바로 나옵니다.
- **자료 좌표**: [C1] [C5-1] [C5] [CS§5] [Q5] [A5] [NB 5) ResNetV1] [N-18] [NB 6) CIFAR Factory] [NB 1) Option A] [N-1] [LG cell0] [LG cell7] [LG cell9] [N-28] [N-29] [N-30]

---

## R16 Stage 구조와 downsampling 좌표

- **논문 위치**: §3.3 'Plain Network'의 설계 규칙 (i)(ii) + §3.3 끝 "when the shortcuts go across feature maps of two sizes…" + `tab:arch`(Table 1) caption + §4.2 아키텍처 표
- **읽기 전 질문**
    - 맵 크기가 절반이 될 때 필터 수를 2배로 하면 층당 연산량은 어떻게 됩니까?
    - 그 규칙이 **어디서** 적용되는가 — 모든 블록인가 특정 블록입니까?
- **원문 핵심**: "(i) for the same output feature map size, the layers have the same number of filters; and (ii) if the feature map size is halved, the number of filters is doubled so as to preserve the time complexity per layer. We perform downsampling directly by convolutional layers that have a stride of 2."
- **확인 질문**
    - 1) §3.3의 설계 규칙 (i)과 (ii)를 각각 원문 그대로 옮기세요. (ii)에 붙은 목적절("so as to …")이 주장하는 바를 conv FLOPs 계산으로 직접 검산하세요.
    - 2) Table 1 caption은 downsampling이 어느 층에서 일어난다고 적습니까? 그 층 이름을 모두 옮기고, 이름의 숫자 부분이 stage 안에서 몇 번째 블록을 뜻하는지 판단하세요.
    - 3) shortcut이 두 맵 크기를 가로지를 때 stride는 얼마입니까? (§3.3 마지막 문장)
    - 4) CIFAR(§4.2)에서 stage는 몇 개이고 각 맵 크기·필터 수는 무엇입니까? ([R15])
- **해석 노트**
    - 규칙 (ii)는 곧 **stage 경계 계약**이다: `stride=2`와 `channels×2`가 항상 같은 블록에서 함께 일어나고 그 블록이 stage의 **첫** 블록이다(나머지는 stride 1·채널 유지).
    - 함정 둘 — 모든 블록에 stride 2를 주면 맵이 GAP 전에 무너지고, 루프에서 `in_channels`를 갱신하지 않으면 다음 블록에서 shape mismatch가 납니다.
- **자료 좌표**: [C5-2] [C5] [CS§4] [A5] [NB 5) ResNetV1] [N-19] [N-20] [N-21] [NB Appendix ImageNet] [LG cell7] [N-23] [N-24] [N-25] [N-26] [N-27]

---

## R17 출력단: GAP + FC

- **논문 위치**: §3.3 "The network ends with a global average pooling layer and a 1000-way fully-connected layer with softmax." + §4.2 "ends with a global average pooling, a 10-way fully-connected layer, and softmax" + `tab:arch`(Table 1) 마지막 두 행
- **읽기 전 질문**
    - VGG는 마지막에 FC를 여러 층 쌓습니다.
    - 그 자리를 GAP 하나로 바꾸면 파라미터 수와 입력 크기 의존성은 어떻게 달라집니까?
- **원문 핵심**: "The network ends with a global average pooling layer and a 1000-way fully-connected layer with softmax."
- **확인 질문**
    - 1) Table 1 마지막 두 행에서 GAP 직전 output size와 GAP 직후 output size를 읽으세요: ___×___ → ___×___. FC의 출력 차원은 ImageNet에서 ___, CIFAR에서 ___입니까?
    - 2) GAP은 학습 파라미터를 몇 개 갖습니까? 이 답이 [R15]의 `6n+2`에서 GAP이 세어지지 않는 이유와 어떻게 연결됩니까?
    - 3) §3.3은 34층 baseline과 VGG-19의 FLOPs를 각각 얼마로 적습니까? ___ vs ___ (billion). 두 모델의 마지막 단(FC 구성) 차이가 이 격차에 어떻게 기여하습니까?
- **해석 노트**
    - 코드로는 `nn.AdaptiveAvgPool2d(1)` → `flatten` → `nn.Linear(C, num_classes)`.
    - GAP의 값은 파라미터 절감이 아니라 **위치 불변성을 구조로 강제**하는 데 있습니다 — 공간 위치를 평균으로 뭉개 버리므로 FC가 위치에 과적합할 여지 자체가 사라진다(그래서 `view(-1, C*H*W)`로 바꾸면 입력 크기 변화에 깨질 뿐 아니라 이 규제도 함께 잃습니다).
    - `Linear`의 in_features는 마지막 stage 채널(CIFAR 64, bottleneck은 planes×4 → [R12]), softmax는 `CrossEntropyLoss`가 처리하니 모델에 넣지 않습니다.
- **자료 좌표**: [C5-3] [C5] [CS§6] [A5] [NB 5) ResNetV1] [N-22] [LG cell7]

---

## 부록 A — 논문 → R 커버리지 (V3)

| 논문 절 | 덮는 R |
| --- | --- |
| §1 Introduction | R01 R02 R03 |
| §3.1 Residual Learning | R04 |
| §3.2 Identity Mapping by Shortcuts | R05 R06 |
| §3.3 Network Architectures | R07 R08 R16 R17 |
| §3.4 Implementation | R09 |
| §4.1 ImageNet Classification | R08 R10 R11 R12 |
| §4.2 CIFAR-10 and Analysis | R13 R14 R15 |
| §2 / §4.3 / Appendix | **범위 밖** |

## 부록 B — 자료 → R 매핑 (V7)

각 자료의 모든 절이 최소 1개 R에 매핑됩니다. Phase 2에서 이 표의 역방향(`자료 좌표` 칸)을 채웁니다.

| 자료 절 | 담당 R |
| --- | --- |
| 치트시트 §0 Residual Learning | R04 R05 |
| 치트시트 §1 Shortcut 연결 방식 (Option A/B) | R05 R08 |
| 치트시트 §2 Basic Residual Block | R07 R06 |
| 치트시트 §3 Bottleneck Block | R12 |
| 치트시트 §4 Stage 구조와 Downsampling | R16 |
| 치트시트 §5 CIFAR-10 코드에서 다르게 구현한 부분 | R15 |
| 치트시트 §6 Global Average Pooling | R17 |
| 쿡북 `[C0]` 먼저 읽기 — nn.Module | (구현 준비, R 없음) |
| 쿡북 `[C1]` Shortcut Option A (Slicing / Zero Padding) | R08 R15 |
| 쿡북 `[C2]` Shortcut Option B (Projection) | R05 R08 |
| 쿡북 `[C3]` BasicBlockV1 (Conv / BN / ReLU / ShortCut) | R06 R07 R09 |
| 쿡북 `[C4]` BottleneckV1 | R12 |
| 쿡북 `[C5-1]` Model Stem | R15 |
| 쿡북 `[C5-2]` Layer Stacking | R16 |
| 쿡북 `[C5-3]` Final Classification | R17 |
| 쿡북 `[C6]` CIFAR Factory (depth = 6n+2) | R15 |
| 퀴즈 `[Q1]` degradation vs overfitting | R02 R10 |
| 퀴즈 `[Q2]` H(x) → F(x) | R03 R04 |
| 퀴즈 `[Q3]` Option A/B/C, C를 버린 이유 | R08 |
| 퀴즈 `[Q4]` Bottleneck, identity가 중요한 이유 | R12 |
| 퀴즈 `[Q5]` 6n+2, identity 고정 | R15 |
| 모범답안 `[A1]`~`[A5]` | 위 Q1~Q5와 동일 |
| 노트북 `[N-1]`~`[N-4]` ShortcutZeroPad | R05 R08 R15 |
| 노트북 `[N-5]` `[N-6]` ShortcutProjection | R05 R08 R09 |
| 노트북 `[N-7]`~`[N-17]` BasicBlockV1 | R04 R05 R06 R07 |
| 노트북 `[N-18]`~`[N-21]` stage 채널·stride | R16 |
| 노트북 `[N-22]` GAP+FC | R17 |
| 노트북 `[N-23]`~`[N-27]` _make_layer | R12 R16 |
| 노트북 `[N-28]`~`[N-30]` resnet_cifar (6n+2) | R15 |
| 노트북 train/eval + degradation 재현 셀 | R02 R09 R10 R13 |
| 리그전 FIXED/TUNE | R13 R14 R15 |

> R01은 유일하게 자료 참조가 없습니다 — 동기 전용 항목이라 정상입니다.

> 이 표는 **현재 번호 기준**입니다 (2026-08-27 갱신). 쿡북은 `[C0]`~`[C6]`, 노트북은 `[N-1]`~`[N-30]`,
> 퀴즈는 `[Q1]`~`[Q5]`, 모범답안은 `[A1]`~`[A5]`가 실제로 문서에 박혀 있는 앵커입니다.


---

<a id="part3"></a>
## 참고 3. 치트시트

### 3.1 치트시트

Week1은 §0, §1, §2만입니다. §3(bottleneck), §4(stage/downsampling), §5(CIFAR 6n+2/small stem), §6(GAP)은 Week2/3 내용입니다.

**Week1 핵심 3문장**
1. 잔차학습은 H(x) 대신 F(x)=H(x)−x를 학습해 F=0이라는 쉬운 해를 만든다.
2. 차원이 같으면 identity, 다르면 Option A/B/C 중 하나로 맞춘다.
3. degradation은 overfitting이 아니라 최적화 문제다.

## 0) Residual Learning (핵심 아이디어)  `[CS§0]`

> 허브: [R04] [R05]
> 대응: [C3-4] · [N-16] · [Q1] [Q2] / [A1] [A2]

이 절은 ResNet 논문 전체가 걸려 있는 한 문장을 다룹니다 — **"층에게 정답 H(x)를 만들라고 시키지 말고, 입력 x와 정답의 차이 F(x) = H(x) − x만 만들라고 시키자."** 나머지 절(shortcut, block, bottleneck)은 전부 이 아이디어를 실제 텐서 연산으로 성립시키기 위한 장치입니다.

### 1. Residual Addition

- **논문 위치**: Eqn.(1) $y = F(x, \{W_i\}) + x$
- **코드 좌표**: `out = out + residual # 그대로 복사하면 운영진한테 혼나요^^`
- **비유**: 새 글을 처음부터 쓰는 게 아니라, 원본 초안을 그대로 두고 빨간펜으로 수정사항만 적는 방식입니다.
- **수학적 증명**: `+ x`가 붙는 순간 역전파가 $\frac{\partial L}{\partial x} = \frac{\partial L}{\partial y} \cdot \left(1 + \frac{\partial F}{\partial x}\right)$ 형태가 됩니다. 괄호 안의 **1**이 핵심입니다. $\frac{\partial F}{\partial x}$가 아무리 작아져도 1이 남아 있으므로, 기울기가 0으로 소멸하는 경로가 구조적으로 막힙니다. 즉 최소한 그대로 지나가는 경로가 항상 존재합니다.
- **핵심**: 기존 모델은 정답 y를 처음부터 만들어야 했지만, 잔차학습은 이미 알고 있는 입력 x를 기준으로 필요한 변화분만 학습하도록 문제를 단순화합니다. 이 덕분에 깊이가 늘어나도 "아무것도 안 하기($F=0$)"라는 쉬운 해가 항상 가능해지고, 깊어질수록 학습이 어려워지는 degradation 문제가 구조적으로 완화됩니다.
- **왜 "쉬운 해"인가 — weight가 어디서 출발하는지를 보면 보입니다**
    - **초기화는 weight를 0 근처에 둡니다.** Xavier/He 초기화 모두 평균 0, 분산이 채널 수에 반비례하는 작은 값에서 시작합니다. 순전파에서 activation의 variance가, 역전파에서 gradient의 variance가 층을 지나며 폭발하거나 소멸하지 않게 맞춘 값입니다. weight decay(L2)도 학습 내내 weight를 0 쪽으로 끌어당깁니다 — 이쪽은 variance 안정이 아니라 정규화(모델이 특정 입력에 과하게 반응하지 않게 하는 것)가 목적이지만, **미는 방향은 같습니다.** 결과적으로 conv filter는 학습 시작 시점에 **zero matrix에 가깝고, 특별한 이유가 없으면 계속 그 근처에 머무릅니다.**
    - **그런데 깊은 네트워크가 원하는 해는 "입력을 거의 안 바꾸는 것"입니다.** 층을 통과할 때마다 x가 크게 뒤틀리면 깊이가 늘수록 표현이 망가집니다. 즉 이상적으로는 출력 ≈ 입력이어야 합니다.
    - **skip connection이 없으면**: 층이 직접 $F(x) \approx x$를 만들어야 합니다. 그러려면 conv filter가 **identity kernel** — 커널 중심 탭만 1이고 나머지는 전부 0, 채널 대응도 일대일인 아주 특수한 모양 — 로 학습되어야 합니다. 이건 초기값(0 근처)에서도 멀고, weight decay가 당기는 방향과도 정반대입니다. **가고 싶은 곳이 출발점 반대편에 있는 셈입니다.**
    - **skip connection이 있으면**: 출력이 $x + F(x)$이므로 출력 ≈ 입력이 되려면 $F(x) \approx 0$이면 됩니다. filter가 **원래 있던 0 근처에 그냥 머무르면** 끝입니다. 더 학습할 것이 없습니다.
    - **그래서**: 같은 목표(입력 보존)를 두고 skip connection이 없을 때는 특수한 identity kernel까지 이동해야 하고, 있을 때는 출발점에 가만히 있으면 됩니다. Residual addition이 학습을 쉽게 만든다는 말의 실체가 이것입니다. 논문의 "identity mapping이 optimal에 가깝다면 solver가 zero로 밀어붙이기가 더 쉽다"는 문장(§3.1)과 같은 얘기입니다.
    - **덧붙임**: 여기서 말한 "0 근처"는 residual branch **마지막 BN의 $\gamma$로도 직접 조작할 수 있습니다. 그 $\gamma$를 0으로 초기화하면 학습 시작 시 $F(x)=0$, 즉 블록이 **정확히** identity에서 출발합니다. 이 논문 밖의 기법(zero-init residual)이지만, 위 논리가 맞다는 실증에 가깝습니다.
- **주의 — degradation은 overfitting이 아닙니다**: 논문 Figure 1에서 56층 plain net은 20층보다 **training error**부터 높습니다. 과적합이면 training error는 낮고 test error만 높아야 하므로, 이것은 표현력 부족도 과적합도 아닌 **최적화의 문제**입니다. Residual learning은 모델 용량을 늘리는 기법이 아니라 최적화를 쉽게 만드는 기법입니다. → [퀴즈](Week1_Quiz.md) [Q1]

### 2. Residual Function

- **논문 위치**: Figure 2
- **코드 좌표**: `conv → bn → relu → conv → bn`
- **비유**: 집을 새로 짓는 게 아니라, 이미 튼튼한 집(입력 x)에 생긴 흠집만 메우는 보수공사입니다.
- **수학적 근거**: 잔차는 사실상 $F(x) \approx y - x$를 학습하는 셈이라, 목표가 전체 y가 아니라 차이(변화분)로 바뀝니다. 특히 최적해가 '거의 그대로'라면 정답은 $F(x)=0$ 근처로 몰려 학습이 쉬워집니다(왜 그것이 쉬운지는 위 §0-1의 "왜 쉬운 해인가" 참고).
- **핵심**: 기존 모델은 매 층마다 입력을 새롭게 변환해 정답에 가까워져야 했기 때문에, 깊어질수록 불필요한 변화가 누적되기 쉬웠습니다. 잔차 함수는 입력 x를 기준으로 정말로 필요한 변화분만 학습하도록 문제를 바꿔, 아무 변화가 필요 없을 경우에는 그대로 두는 것($F(x)=0$)이 가장 쉬운 선택이 되게 만듭니다. 이 덕분에 네트워크는 깊어져도 입력을 망가뜨리며 헤매지 않고, 학습이 자연스럽게 "유지 + 필요한 만큼만 수정"하는 방향으로 정렬됩니다.
- **왜 마지막이 BN인가**: residual branch는 `conv → bn → relu → conv → bn`으로 끝나고, 마지막 ReLU는 덧셈 **뒤**에 있습니다. branch 끝에 ReLU를 두면 $F(x) \ge 0$이 되어 잔차가 뺄셈(음의 보정)을 표현할 수 없게 됩니다. → §2 Post-activation

---

## 1) Shortcut 연결 방식 (Option A / B)  `[CS§1]`

> 허브: [R05] [R08]
> 대응: [C1] [C2] [C3-5] · [N-1]~[N-9] · [Q3] / [A3]

$F(x) + x$를 하려면 두 텐서의 **shape가 같아야** 합니다. 그런데 stage가 바뀌면 채널이 늘고 해상도가 절반이 되므로 그대로는 못 더합니다. 이 절의 세 방식은 전부 "그 차원을 어떻게 맞출 것인가"에 대한 서로 다른 답입니다.

| | 파라미터 추가 | 언제 쓰나 |
| --- | --- | --- |
| Identity | 없음 | 차원이 그대로일 때 (대부분의 블록) |
| Zero-padding (Option A) | 없음 | 차원이 바뀔 때, 통제된 실험용 (CIFAR-10) |
| Projection (Option B) | 1×1 conv | 차원이 바뀔 때, 성능 우선 (ImageNet) |

논문은 Option C(**모든** shortcut을 projection으로)도 실험했지만, A/B/C의 성능 차이가 작아 "projection이 degradation 해결의 본질이 아니다"라는 근거로 삼고 C는 채택하지 않았습니다. → [퀴즈](Week1_Quiz.md) [Q3]

### 1. Identity Shortcut

- **논문 위치**: Option A, Eqn.(1) $y = F(x, \{W_i\}) + x$
- **코드 좌표**: `nn.Identity()`
- **비유**: 복잡한 골목길(residual branch) 옆에 직진 고속도로 하나를 공짜로 깔아둔 것입니다.
- **수학적 근거**: shortcut이 그대로 x라서, 이 경로의 도함수는 항상 $I$(항등)입니다. 학습 신호가 '변환을 거치지 않고' 지나갈 수 있습니다.
- **핵심**: 기존의 깊은 네트워크에서는 학습 신호가 여러 변환을 거치며 약해지거나 왜곡되기 쉬웠습니다. Identity shortcut은 입력 x를 아무 변화 없이 그대로 전달하는 경로를 추가해, 모델이 어떤 층에서도 "굳이 변환하지 않아도 된다"는 선택지를 항상 갖게 합니다. 이 경로는 파라미터를 전혀 늘리지 않으면서도, 깊어질수록 학습이 막히는 문제를 구조적으로 완화해 모델의 성능이 아니라 **학습 가능성 자체**를 안정화하는 역할을 합니다.
- **적용 조건**: 입력과 출력의 차원이 같을 때 쓰는 기본 shortcut입니다. 한 stage 안의 블록은 대부분 여기에 해당합니다.
- **구현 메모**: 통과일 때 `None`을 넣으면 `forward`에서 매번 `if`를 써야 하므로, "아무것도 안 하는 모듈"인 `nn.Identity()`를 넣어 분기를 `__init__` 쪽으로 몰아넣습니다. → [쿡북](../Week%202/resnet_cookbook.md) [C0]

### 2. Projection Shortcut

- **논문 위치**: Option B, Eqn.(2) $y = F(x, \{W_i\}) + W_s x$
- **코드 좌표**: `ShortcutProjection`
- **비유**: 플러그 모양이 달라서 안 꽂히면, 어댑터(변환 젠더)로 규격을 맞추는 것입니다.
- **수학적 근거**: $W_s$(보통 1×1 conv, stride=2)가 채널과 해상도를 동시에 바꿔 덧셈이 가능한 동일 차원으로 보냅니다. 'add 가능 조건'을 만족시키는 수학적 장치입니다.
- **핵심**: 스테이지가 바뀌는 지점에서는 해상도나 채널 수가 달라져 입력 x를 그대로 더할 수 없는 문제가 생깁니다. Projection shortcut은 이 불일치를 단순히 피하는 대신, 1×1 conv를 통해 **어떤 정보를 남기고 어떤 정보를 줄일지를 학습**하면서 입력을 다음 스테이지와 호환되는 형태로 변환합니다. 그 결과, 구조적 제약(add 가능 조건)을 만족시키는 동시에 다운샘플링 구간에서도 중요한 정보가 끊기지 않고 전달되도록 합니다.
- **적용 조건**: 차원이 바뀌는 구간에서 성능과 안정성을 우선할 때 선택합니다. ImageNet ResNet의 기본값입니다.
- **비용**: 1×1 conv 하나가 추가되므로 파라미터와 연산이 늘어납니다. 다만 stage 경계에서만 쓰이므로 전체 대비 비중은 작습니다.
- **주의**: shortcut의 1×1 conv에도 BN이 붙습니다. 그리고 이 conv에는 `bias=False`입니다 — 뒤에 BN이 평균을 빼기 때문에 bias가 무의미해집니다. → [쿡북](../Week%202/resnet_cookbook.md) [C3-2]

### 3. Zero-padding Shortcut

- **논문 위치**: Option A 응용 (Figure 4 right)
- **코드 좌표**: `ShortcutZeroPad`
- **비유**: 단체 사진에서 인원이 모자라면, 빈 의자(0)를 옆에 두어 줄을 맞추는 것입니다.
- **수학적 근거**: 채널을 $[x, 0]$처럼 0으로 패딩해 차원만 맞춘 뒤 $F(x)+x$를 수행합니다. $W_s$를 학습하지 않는 고정 매핑이라 파라미터가 늘지 않습니다.
- **핵심**: CIFAR-10 설정에서는 채널 수가 바뀌는 구간에서도 **추가 파라미터 없이** residual 구조를 유지할 필요가 있었습니다. Zero-padding shortcut은 학습 가능한 변환을 아예 도입하지 않고, 입력에 0을 덧붙여 차원만 맞춘 채 그대로 더하는 방식을 선택합니다. 이 설계는 성능을 최대화하기 위한 선택이 아니라, **잔차 연결 자체가 학습을 쉽게 만든다는 효과를 추가 파라미터의 도움 없이도 확인하기 위한 실험적 통제 장치**입니다.
- **두 단계로 나뉩니다**: 해상도는 slicing(`x[:, :, ::2, ::2]`)으로 절반으로 줄이고, 채널은 부족한 만큼 0 텐서를 만들어 `torch.cat`으로 이어 붙입니다. 순서를 바꿔도 결과는 같지만 노트북은 slicing → padding 순서입니다. → [쿡북](../Week%202/resnet_cookbook.md) [C1-1] `[C1-2]`
- **왜 성능이 아니라 통제인가**: 이 설정에서 성능이 좋아졌다면 그 원인이 "파라미터가 늘어서"일 수는 없습니다. 원인을 잔차 구조 하나로 좁히기 위한 실험 설계입니다.

---

## 2) Basic Residual Block  `[CS§2]`

> 허브: [R07] [R06]
> 대응: [C3] · [N-10]~[N-17] · [Q2] / [A2]

Residual learning을 실제 층으로 구현한 최소 단위입니다. ResNet-18/34가 이 블록으로만 이루어져 있습니다.

### 1. Basic Block

- **논문 위치**: Figure 5 (left)
- **코드 좌표**: `BasicBlockV1`
- **비유**: 한 번에 인테리어를 갈아엎지 말고, 사포질 → 한 번 더 사포질처럼 작은 개선을 두 번 누적하는 방식입니다.
- **수학적 근거**: $F(x)$를 3×3 conv 두 번으로 구성해 '작은 변화'를 만들고, 마지막에 `+x`로 합칩니다. 깊게 쌓아도 각 블록은 '미세 업데이트'로 동작해 최적화가 안정적입니다.
- **핵심**: 기존의 깊은 네트워크에서는 여러 층이 한꺼번에 큰 변화를 만들려다 학습이 불안정해지기 쉬웠습니다. Basic Residual Block은 한 블록 안에서 3×3 conv 두 개로 아주 작은 변화만 만들고, 이를 입력과 더해 누적하도록 설계됩니다. 그 결과 각 블록은 "크게 바꾸는 단계"가 아니라 **조금씩 고쳐 나가는 반복 개선 단계**로 동작하며, 네트워크가 깊어져도 학습이 무너지지 않는 구조가 됩니다.
- **정확한 연산 순서**: `conv3×3 → BN → ReLU → conv3×3 → BN → (+ shortcut) → ReLU`. 마지막 ReLU가 덧셈 **뒤**에 있다는 점이 v1의 정의입니다.
- **(풀어 쓰기) 왜 하필 conv가 두 개인가 — 1개도 3개도 아닌 이유**
    - **1개면 안 되는 이유 — 잔차가 선형이 됩니다.** conv 하나짜리 블록은 `conv → BN`뿐이라 그 사이에 ReLU가 낄 자리가 없습니다. BN도 (학습 후 고정되면) affine 변환이므로 $F(x)$ 전체가 **선형 변환 하나**가 됩니다. 그러면 $y = x + Wx = (I+W)x$가 되어 블록을 아무리 쌓아도 결국 행렬 곱 하나로 접히고, **깊이가 표현력을 늘리지 못합니다.** 비선형성이 있어야 층을 쌓는 의미가 생깁니다.
    - **2개면 되는 이유 — 비선형성 1개가 들어가는 최소 구성.** `conv → BN → ReLU → conv → BN`에서 가운데 ReLU 하나가 $F$를 비선형 함수로 만듭니다. 동시에 3×3을 두 번 쌓으면 **receptive field가 5×5**가 되어, 5×5 conv 하나(25 파라미터)보다 적은 비용(3×3 두 개 = 18 파라미터)으로 같은 시야를 얻습니다. VGG가 먼저 쓴 논리를 residual block 안으로 가져온 것입니다.
    - **3개 이상이 아닌 이유 — 블록이 두꺼워지면 residual의 이점이 흐려집니다.** 잔차 하나가 담당하는 변화가 커질수록 "미세 업데이트"라는 성격이 사라지고, shortcut 사이의 거리가 멀어져 gradient가 그대로 지나가는 구간이 줄어듭니다. 논문도 §3.3에서 층 2~3개짜리 블록을 언급하며, **1층짜리 블록은 이점을 관찰하지 못했다**고 적습니다(위의 선형 문제와 같은 이야기입니다).
    - 참고로 bottleneck의 conv 3개는 여기서 말하는 "더 깊은 잔차"가 아닙니다. 1×1 두 개는 채널을 줄였다 늘리는 **비용 장치**이고, 실제로 공간 패턴을 보는 건 가운데 3×3 하나뿐입니다. → §3
- **`expansion = 1`**: Basic block은 입력 채널과 출력 채널이 같습니다. 이 값이 bottleneck과 갈리는 지점입니다. → §3

### 2. Post-activation

- **논문 위치**: Figure 2 (v2 언급은 **이 논문 밖** — 아래 출처 주의 참고)
- **코드 좌표**: `relu(out)` (add 이후)
- **비유**: 원본과 수정본을 합친 뒤, 최종 도장(활성화)을 찍어 '이 값은 통과/보류'를 결정하는 것입니다.
- **수학적 근거**: v1은 $y = \mathrm{ReLU}(F(x)+x)$입니다. 즉 비선형성이 **합산 결과 전체**에 적용됩니다.
- **핵심**: Residual 구조에서는 학습 신호가 더하기를 통해 잘 흐르더라도, 그 이후에 어떤 연산을 두느냐에 따라 흐름이 다시 막힐 수 있습니다. ResNet v1은 잔차를 더한 뒤에 ReLU를 적용해 표현력을 높이는 선택을 했지만, 이로 인해 경우에 따라 shortcut을 통해 전달된 신호까지 함께 차단될 가능성이 생깁니다. 이 한계를 인식하고, 이후 ResNet v2에서는 비선형성을 더하기 **이전**으로 옮겨 잔차 경로와 identity 경로의 흐름을 더 부드럽게 유지하도록 구조를 개선했습니다.
- **어디서 신호가 막히는가**: ReLU는 음수 입력에 대해 도함수가 0입니다. 덧셈 결과가 음수인 위치에서는 shortcut을 타고 온 성분까지 함께 0으로 곱해지므로, "항상 열려 있는 고속도로"가 그 위치에서는 닫힙니다. v2의 pre-activation은 identity 경로에 아무 연산도 두지 않아 이 문제를 없앱니다.
- **출처 주의**: v2(pre-activation) 이야기는 **이 논문(arXiv:1512.03385)에 없습니다.** 후속 논문 He et al. 2016, *Identity Mappings in Deep Residual Networks*의 내용입니다. Figure 2는 v1의 post-activation만 보여줍니다 → [R06]. 스터디 코드도 v1 기준이므로, 구현할 때 v2 순서를 섞지 않도록 주의해 주세요.

---

## 3) Bottleneck Block (깊은 ResNet)  `[CS§3]`

> 허브: [R12]
> 대응: [C4] · [N-23] [N-25] · [Q4] / [A4]

ResNet-50 이상에서 basic block을 대체하는 블록입니다. 목적은 표현력 향상이 아니라 **같은 예산으로 더 깊게 쌓기**입니다.

### 1. Bottleneck Block

- **논문 위치**: Figure 5 (right)
- **코드 좌표**: `BottleneckV1`
- **비유**: 큰 짐을 압축(좁은 통로 통과) → 이동 → 재포장해서 운송비를 줄이는 택배입니다.
- **수학적 근거**: 1×1로 채널을 줄인 뒤(압축), 3×3을 작아진 채널에서만 돌리고, 다시 1×1로 확장합니다. 3×3 conv의 연산량은 (입력 채널 × 출력 채널 × 9 × H × W)로 **채널 수의 곱에 비례**하므로, 양쪽 채널을 1/4로 줄이면 그 구간 비용이 대략 1/16이 됩니다. 3×3 연산이 가장 비싸니, 그 구간을 얇게 만드는 게 포인트입니다.
- **핵심**: ResNet을 더 깊게 쌓으려 할수록 문제는 표현력이 아니라 **연산량과 최적화 비용이 급격히 커진다**는 점이었습니다. Bottleneck 구조는 깊이를 줄이지 않으면서도 가장 비용이 큰 3×3 연산을 채널이 줄어든 상태에서만 수행하도록 설계해, 계산 부담을 구조적으로 억제합니다. 그 결과 "깊이는 유지하되 비싼 연산은 최소화"하는 방식으로 아주 깊은 ResNet을 실제로 학습 가능한 모델로 만듭니다.
- **연산 순서**: `1×1(축소) → BN → ReLU → 3×3 → BN → ReLU → 1×1(확장) → BN → (+ shortcut) → ReLU`. conv가 세 개이므로 ResNet-50의 층 수 계산도 블록당 3으로 셉니다.
- **(풀어 쓰기) 실제 숫자로 — 왜 굳이 압축했다 푸는가**
    - 3×3 conv 한 개의 파라미터 수는 $C_{in} \times C_{out} \times 3 \times 3$입니다. **입출력 채널의 곱**에 비례한다는 게 요점입니다 — 한쪽만 줄여도 절반, 양쪽 다 줄이면 제곱으로 줄어듭니다.
    - **basic block으로 256채널을 처리한다면**: 3×3 conv 두 개가 전부 256 → 256이므로 $256 \times 256 \times 9 \times 2 \approx$ **118만 개**입니다.
    - **bottleneck으로 같은 256채널을 처리하면**: 1×1 축소(256 → 64) $= 256 \times 64 = 1.6만$, 3×3(64 → 64) $= 64 \times 64 \times 9 \approx 3.7만$, 1×1 확장(64 → 256) $= 1.6만$. 합쳐서 **약 7만 개**입니다.
    - **즉 같은 입출력 폭에서 약 1/17입니다.** 가장 비싼 3×3을 1/16로 줄이는 대신 싼 1×1 두 개를 추가로 낸 결과이고, 이 절감분을 **블록 개수(깊이)로 바꿔 쓴 것**이 ResNet-50/101/152입니다. 논문이 ResNet-50과 ResNet-34의 FLOPs가 비슷하다고 적는 근거가 이 계산입니다.
    - **핵심은 "표현력을 포기했다"가 아닙니다.** 입출력은 여전히 256채널로 두껍고, 얇아지는 건 가운데 한 구간뿐입니다. 넓은 입구·좁은 허리·넓은 출구라서 이름이 bottleneck입니다.
- **stride를 어디에 두는가**: 이 논문(v1)은 3×3 conv에 stride를 둡니다. 후대 구현(torchvision의 ResNet-B 등)은 첫 1×1로 옮기기도 하는데, 이건 논문 밖의 개선입니다.

### 2. Channel Expansion

- **논문 위치**: Table 1
- **코드 좌표**: `expansion = 4`
- **비유**: 압축해서 옮긴 뒤, 목적지에서 더 큰 서랍(4배 채널)에 정리해 활용도를 높이는 것입니다.
- **수학적 근거**: `expansion = 4`는 bottleneck 출력 채널이 내부 채널의 4배가 된다는 뜻입니다. 예를 들어 내부 64채널이면 출력은 256채널입니다. shortcut과 더하려면 입력도 256이어야 하므로, 차원을 맞추기 위해 종종 projection이 필요합니다.
- **핵심**: Bottleneck 구조에서는 연산 비용을 줄이기 위해 중간 단계에서 의도적으로 채널 수를 크게 줄입니다. 하지만 이 상태로는 표현력이 부족해질 수 있기 때문에, 마지막 단계에서 채널을 다시 확장해 다음 블록에서 사용할 충분한 표현 공간을 복원합니다. 이로써 중간 단계는 **계산 효율**, 마지막 단계는 **표현력 확보**라는 역할로 분리되고, 전체 구조는 "저차원에서 계산하고 고차원으로 복원하는" 깊은 네트워크에 최적화된 효율 설계가 됩니다.
- **왜 identity shortcut이 특히 중요해지는가**: 출력이 4배로 두꺼우므로, 만약 shortcut까지 매번 projection이라면 그 1×1 conv가 고차원 ↔ 고차원 변환이 되어 비용이 급증합니다. 채널이 유지되는 대부분의 블록에서 shortcut을 identity로 두는 것이 bottleneck 설계가 성립하는 전제입니다. → [퀴즈](Week1_Quiz.md) [Q4]
- **구현 주의**: 코드에서 채널 수를 계산할 때 `planes`(내부 채널)와 `planes * expansion`(출력 채널)을 헷갈리면 shape 에러가 납니다. shortcut 쪽 목표 채널은 항상 `planes * expansion`입니다. → [쿡북](../Week%202/resnet_cookbook.md) [C4]

---

## 4) Stage 구조와 Downsampling  `[CS§4]`

> 허브: [R16]
> 대응: [C5-2] [C5-4] · [N-18]~[N-21] [N-24] [N-26] [N-27] · [Q5] / [A5]

블록을 어떻게 배열할 것인가에 대한 규칙입니다. 개별 블록이 아니라 **네트워크 전체의 뼈대**를 정합니다.

### 1. Stage-based Design

- **논문 위치**: Figure 3 / Table 1
- **코드 좌표**: `layer1 ~ layer4`
- **비유**: 책을 챕터로 나눠, 한 챕터에서는 같은 글자 크기(해상도)로 읽다가 챕터가 바뀔 때만 레이아웃을 바꾸는 것입니다.
- **수학적 근거**: stage 내부에서는 (H, W, 채널)이 일정하고, stage 경계에서만 stride와 채널이 바뀝니다. 해상도가 절반이 될 때 채널이 2배가 되므로 층당 연산량이 대략 보존됩니다. 이는 네트워크가 스케일별 특징을 안정적으로 학습하게 합니다.
- **핵심**: 네트워크가 깊어질수록 한 층에서 처리해야 할 정보의 성격은 점점 국소적인 디테일에서 추상적인 의미로 바뀝니다. Stage 구조는 해상도와 채널 수를 일정 구간마다만 바꾸도록 제한해, 각 구간이 하나의 스케일에 집중해서 특징을 학습하도록 설계된 구조입니다. 이로써 얕은 stage는 세밀한 공간 패턴을, 깊은 stage는 보다 추상적인 의미를 담당하게 되며, 멀티스케일 표현을 자연스럽게 쌓아 올리는 커리큘럼이 형성됩니다.
- **ImageNet 기준 흐름**: 224 → (stem 7×7 s2) 112 → (maxpool) 56 → layer1 56 → layer2 28 → layer3 14 → layer4 7. 채널은 64 → 128 → 256 → 512로 두 배씩 늘어납니다.
- **(풀어 쓰기) "해상도 절반 ↔ 채널 2배"는 왜 짝을 이루는가**
    - conv 한 층의 연산량은 대략 $C_{in} \times C_{out} \times k^2 \times H \times W$입니다. 여기서 **해상도는 1제곱, 채널은 2제곱으로** 들어간다는 비대칭이 핵심입니다.
    - 해상도를 절반으로 줄이면 $H \times W$가 **1/4**이 됩니다. 이때 채널을 2배로 하면 $C_{in} \times C_{out}$이 **4배**가 되어 정확히 상쇄됩니다. 그래서 stage가 넘어가도 **층 하나당 연산량이 대략 일정하게 유지**됩니다.
    - 이 설계 덕분에 "어느 stage에 블록을 더 넣을까"를 고민할 때 **연산 예산을 층 수로 바로 환산할 수 있습니다.** ResNet-34의 (3, 4, 6, 3)처럼 stage별 블록 수를 자유롭게 조정해도 총비용이 예측 가능해지는 이유입니다.
    - **채널을 2배로 늘리는 쪽의 이유는 따로 있습니다.** 해상도가 줄면 한 위치가 담아야 할 정보량이 늘어나는데(더 넓은 영역을 요약하므로), 채널이 그대로면 그 정보가 압축 손실로 사라집니다. 채널 증가는 그 손실을 보상하는 쪽이고, 연산량 보존은 거기서 따라 나오는 결과에 가깝습니다.
- **왜 stage 안에서는 해상도를 안 바꾸는가**: 같은 stage의 블록들이 전부 같은 shape이면 shortcut이 전부 identity가 되어, 파라미터를 늘리지 않고 블록을 얼마든지 더 쌓을 수 있습니다. 깊이만 바꿔 가며 비교하는 실험이 가능해지는 이유이기도 합니다.

### 2. Downsampling at Stage Start

- **논문 위치**: Table 1
- **코드 좌표**: `stride=2` (각 stage의 첫 block에만)
- **비유**: 지도에서 아무 데서나 줌 아웃하면 길을 잃으니, 챕터 시작점에서만 딱 한 번 줌 아웃하는 것입니다.
- **수학적 근거**: 첫 블록의 stride=2가 공간 해상도를 절반으로 줄이고(요약), 동시에 채널을 늘립니다(표현력 확보). 더하기를 유지하려면 shortcut도 같은 차원으로 맞춰야 하므로, 이 블록에서만 projection 또는 zero-padding이 등장합니다.
- **핵심**: 해상도를 줄이는 다운샘플링은 불가피하지만, 잘못 쓰면 중요한 공간 정보를 한꺼번에 잃을 위험이 있습니다. ResNet은 이 위험을 네트워크 전체에 흩뿌리지 않고, **스테이지가 시작되는 지점에만** 다운샘플링을 집중시켜 정보 손실이 일어나는 위치를 명확하게 관리합니다. 또한 이 구간에서도 residual 경로를 유지해, 요약 과정에서 생기는 충격을 완화하고 다음 스테이지로의 정보 흐름을 안정적으로 이어가도록 설계했습니다.
- **구현에서 가장 자주 틀리는 지점**: stride와 채널 증가가 **같은 블록에서 동시에** 일어난다는 점입니다. 코드에서 `stride != 1 or in_planes != planes * expansion` 조건 하나로 shortcut 분기를 판단하는 이유가 여기 있습니다 — 둘 중 하나만 달라도 identity로는 더할 수 없습니다. → [쿡북](../Week%202/resnet_cookbook.md) [C5]
- **layer1은 예외**: ImageNet에서는 stem의 maxpool이 이미 해상도를 줄여 놓았으므로 layer1의 stride는 1입니다. CIFAR-10에서는 stem에 pooling이 없어 첫 stage 역시 stride 1입니다.

---

## 5) CIFAR-10 코드에서 다르게 구현한 부분  `[CS§5]`

> 허브: [R15]
> 대응: [C5-1] [C6] · [N-28]~[N-30] · [Q5] / [A5]

논문 §4.2의 CIFAR-10 실험은 ImageNet 모델의 축소판이 아닙니다. **목적이 다릅니다** — ImageNet 실험이 "성능이 좋은가"를 묻는다면, CIFAR-10 실험은 "깊이가 늘어도 학습이 되는가"만을 통제된 조건에서 묻습니다. 아래 세 가지 차이는 전부 그 통제에서 나옵니다.

### 1. 6n+2 Depth Rule

- **논문 위치**: §4.2 CIFAR-10 and Analysis
- **코드 좌표**: `depth = 6n + 2`
- **비유**: 레고가 '구역당 n세트'로 고정이라, n만 바꾸면 전체 높이가 정확히 예측되는 설명서입니다.
- **수학적 근거**: (블록당 conv 2개) × (3 stage × n블록) = **6n**, 여기에 stem conv 1개 + 마지막 분류층(FC) 1개를 더해 **6n+2**가 됩니다. n=3이면 20층, n=5면 32층, n=9면 56층, n=18이면 110층입니다.
- **핵심**: 깊이를 늘린다는 것은 여러 요소를 동시에 바꾸기 쉬운 작업입니다. 그래서 CIFAR-10 실험에서는 깊이 외의 조건을 모두 고정한 채, 블록 개수 n 하나만 조절해 네트워크를 확장하도록 설계했습니다. 이 규칙은 모델을 편하게 만들기 위한 장치가 아니라, **깊이 증가 그 자체가 학습과 성능에 어떤 영향을 미치는지를 혼선 없이 관찰하기 위한 실험적 통제 구조**입니다.
- **stage가 3개인 이유**: 입력이 32×32라 32 → 16 → 8까지가 한계입니다. ImageNet의 4 stage를 그대로 쓸 수 없습니다. 채널도 16 → 32 → 64로 ImageNet(64 → 512)보다 훨씬 얇습니다.
- **(풀어 쓰기) 6n+2의 6과 2가 각각 어디서 오는가**
    - **6 = 2 × 3입니다.** 2는 basic block 하나에 든 conv 개수, 3은 stage 개수입니다. 각 stage에 블록을 n개씩 넣으므로 $2 \times 3 \times n = 6n$.
    - **2는 블록 밖의 두 층입니다.** 앞의 stem conv(3×3) 하나와 맨 끝 FC 하나. 이 둘은 n과 무관하게 **항상 정확히 1개씩**이라 상수항이 됩니다.
    - 그래서 n을 바꿔도 바뀌는 건 오직 "각 stage의 블록 개수"뿐입니다 — stage 수도, stem도, 분류기도, 채널 폭(16/32/64)도 전부 고정입니다. **깊이 하나만 변수로 남기려고** 이렇게 짠 것입니다.
    - **왜 6의 배수 + 2만 가능한가**: 세 stage에 블록을 **똑같이** n개씩 넣는다는 제약 때문입니다. 그래서 20, 32, 44, 56, 110은 되지만 그 사이 값(예: 25층)은 이 규칙으로 만들 수 없습니다. 반대로 말하면 **"20층과 56층은 깊이 말고 다른 게 없다"**는 것이 보장되고, Figure 6의 비교가 성립합니다.
    - **역산 연습**: 110층이면 $110 = 6n + 2 \Rightarrow n = 18$. stage당 블록 18개, 총 블록 54개입니다.
- **세는 법 확인**: shortcut의 1×1 conv와 BN, pooling은 깊이에 세지 않습니다. weight를 가진 **주 경로의 층**만 셉니다. → [퀴즈](Week1_Quiz.md) [Q5]

### 2. Identity Shortcut Only

- **논문 위치**: §4.2 CIFAR-10 and Analysis
- **코드 좌표**: `shortcut="zero_pad"`
- **비유**: 비교 실험인데 누군가만 어댑터(추가 부품)를 쓰면 반칙이니, 추가 부품 없이 규격만 맞추는 것입니다.
- **수학적 근거**: projection(학습되는 $W_s$)을 쓰지 않고, 필요한 경우에만 zero-pad(고정 매핑)로 차원을 맞춰 $F(x)+x$를 유지합니다. 따라서 n을 키워도 늘어나는 파라미터는 residual branch의 conv뿐입니다.
- **핵심**: CIFAR-10 실험의 목표는 성능을 최대한 끌어올리는 것이 아니라, **잔차 연결 구조 자체가 학습을 쉽게 만드는지** 확인하는 데 있었습니다. 이를 위해 projection처럼 추가 학습 파라미터가 들어가는 shortcut을 배제하고, 필요한 경우에만 zero-padding으로 차원만 맞춘 채 residual 구조를 유지했습니다. 이 설정에서 성능이 향상된다면, 그 원인은 모델 용량 증가가 아니라 **잔차 경로가 만들어낸 최적화 구조 자체의 효과**라고 보다 강하게 결론지을 수 있습니다.
- **읽는 법**: "Option A가 Option B보다 좋아서 골랐다"가 아닙니다. 논문 자체가 ImageNet에서는 B가 조금 낫다고 보고합니다. 여기서 A를 쓴 건 **성능 선택이 아니라 실험 설계**입니다.

### 3. Small Stem

- **논문 위치**: §4.2 CIFAR-10 and Analysis
- **코드 좌표**: `3×3 conv` (stride 1, maxpool 없음)
- **비유**: 32×32 미니 사진을 7×7 큰 도장으로 찍으면 디테일이 뭉개지니, 작은 도장(3×3)으로 조심히 시작하는 것입니다.
- **수학적 근거**: ImageNet stem은 `7×7 conv (stride 2) → maxpool (stride 2)`로 입력을 1/4로 줄입니다. 32×32에 그대로 적용하면 첫 stage 입력이 8×8이 되어 남은 깊이가 쓸 공간이 없습니다. CIFAR stem은 3×3 stride 1에 pooling도 없어 32×32를 그대로 유지합니다.
- **핵심**: 기존 모델에서 아무리 잔차학습으로 깊이를 확보해도, 초반 단계에서 공간적 디테일이 한 번에 사라지면 이후의 깊이는 그 정보를 되살릴 수 없습니다. 그래서 ResNet에서는 깊게 쌓는 혁신을 살리기 위해, 입력단부터 세밀한 정보를 최대한 보존하도록 입구(stem)를 더 섬세하게 설계합니다.
- **일반 원칙**: stem의 다운샘플링 강도는 입력 해상도에 맞춰야 합니다. 입력이 작으면 stem도 작아야 한다는 규칙은 CIFAR에만 해당하는 요령이 아니라 다른 소해상도 데이터셋에도 그대로 적용됩니다.

---

## 6) Global Average Pooling  `[CS§6]`

> 허브: [R17]
> 대응: [C5-3] · [N-22] · [A5]

마지막 stage의 feature map을 분류기로 넘기는 방법입니다. AlexNet/VGG가 쓰던 거대한 FC 층을 대체합니다.

### 1. Global Avg Pool

- **논문 위치**: Table 1 (마지막 행 `average pool, 1000-d fc, softmax`)
- **코드 좌표**: `nn.AdaptiveAvgPool2d((1, 1))`
- **비유**: 각 채널을 '특정 패턴을 감지하는 센서'라고 보면, Global Average Pooling은 그 센서가 이미지 전체에서 얼마나 자주, 강하게 반응했는지의 **평균 점수만** 남기는 방식입니다.
- **수학적 근거**: 각 채널의 feature map(H×W)을 전부 평균내어 채널당 하나의 값으로 만듭니다. `[N, C, H, W]` → `[N, C, 1, 1]` → (flatten) → `[N, C]`. 이렇게 하면 큰 FC 층 없이도 분류가 가능하고 파라미터 수가 크게 줄어듭니다.
- **핵심**: 합성곱 층이 깊어질수록 특징의 **위치** 정보는 점점 덜 중요해지고, 그 특징이 **존재하는지 여부** 자체가 더 중요해집니다. Global Average Pooling은 각 채널의 반응을 공간 전체에서 평균내어, 특정 패턴이 어디에 나타났는지가 아니라 얼마나 일관되게 나타났는지를 기준으로 판단하도록 만듭니다. 이 과정은 파라미터를 줄이기 위한 단순한 압축이 아니라, 모델이 위치에 집착하지 않고 **의미 자체에 집중하도록 유도하는 구조적 규제(regularization)** 역할을 합니다.
- **(풀어 쓰기) 파라미터 절감 규모를 숫자로**
    - **VGG-16 방식**: 마지막 feature map이 `[512, 7, 7]`입니다. 이걸 통째로 flatten하면 $512 \times 7 \times 7 = 25{,}088$차원 벡터가 되고, 여기에 4096짜리 FC를 붙이면 $25{,}088 \times 4096 \approx$ **1억 개**입니다. FC 한 층이 conv 전체보다 무겁습니다.
    - **GAP 방식**: 같은 `[512, 7, 7]`을 채널별로 평균내면 `[512]`가 됩니다. **이 평균 연산에는 학습 파라미터가 0개입니다.** 뒤에 붙는 분류 FC도 $512 \times 1000 \approx$ **51만 개**로 끝납니다.
    - **약 200배 차이**입니다. ResNet-34가 VGG-19보다 훨씬 깊은데도 파라미터는 더 적은 이유의 상당 부분이 여기 있습니다.
    - **왜 이렇게까지 줄여도 되는가**: flatten + FC는 "512번 채널이 **오른쪽 위 구석**에서 반응했다"까지 구분해 학습합니다. 하지만 분류에서는 고양이가 사진 어디에 있든 고양이입니다. 위치별 가중치는 **대부분 낭비이고 오히려 위치에 과적합할 여지**입니다. GAP은 그 자유도를 아예 제거해 버립니다 — 파라미터가 줄어드는 건 결과이고, 목적은 위치 불변성을 구조로 강제하는 쪽입니다.
- **부수 효과 — 입력 크기 자유**: `AdaptiveAvgPool2d((1,1))`은 H, W가 얼마든 `1×1`로 만들어 주므로, 학습 때와 다른 해상도의 이미지를 넣어도 FC의 입력 크기가 변하지 않습니다. flatten + FC 구조에서는 불가능한 일입니다.
- **구현 주의**: pooling 뒤 `torch.flatten(x, 1)`로 `[N, C, 1, 1]`을 `[N, C]`로 펴 준 다음 FC에 넣습니다. 이 flatten을 빠뜨리면 shape 에러가 납니다. → [쿡북](../Week%202/resnet_cookbook.md) [C6]


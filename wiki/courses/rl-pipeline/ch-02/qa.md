<!-- qa: rl-pipeline ch-02 reading Q&A. Companion to [[read]]. Append-only across cycles. -->

# ch-02 Q&A — The Async Loop

## Q1. "one GRPO group"은 batch인가, sample 하나인가? (2026-11-25)
**Kernel:** 둘 다 아니다. 같은 prompt(problem)에서 샘플한 G개의 rollout 묶음이 group 하나다. GRPO advantage A_i = (r_i − mean)/std는 이 G개 안에서만 계산된다. 계층은 batch ⊃ group ⊃ rollout(sample)이다. 예: Olmo 3 7B Think batch = 64 unique prompts × group size 8 = 512 rollouts ([[olmo-3-rl-pipeline]] Table 49). MAI-Thinking-1은 G = 128 (read.md L71). Rocket에서 group 하나의 owner는 problem worker이고(read.md L50, L61–63), Fig. 4는 problem 하나의 group을 그린 것이다.

## Q2. problem worker가 "한 round"의 group을 갖고, rollout worker로 N개를 만드는가? (2026-11-25)
**Kernel:** 구조는 맞다. problem worker가 group의 rollout request G개를 보내고, work 단위는 rollout 하나지만, worker process 하나는 여러 request를 동시에 처리한다("Each problem and rollout worker handles many requests concurrently", read.md L33). 단, Rocket의 group 단위는 round가 아니라 **problem**이다. rollout 하나는 그 problem의 multi-turn trajectory 전체이고(SWE median 249 turns, Fig. 2), rollout worker가 agent loop 전체(sampler call → tool call → 반복 → per-rollout grading)를 돈다. "round마다 group" 구조는 learner의 per-round 설계이며, Rocket과의 차이는 ch-02 Discuss의 parked 질문이다.

## Q3. problem worker와 rollout worker를 왜 구별하는가? (2026-11-25)
**Kernel:** post는 이유를 명시하지 않는다(아래는 Fig. 1과 MAI-Thinking-1 Sec. 3.6에서 teacher가 추론). 두 component는 state의 단위가 다르다. rollout worker는 trajectory 단위 state(대화, pending tool call, sampler version)를 갖고 sampler/tool을 기다린다(read.md §3.1). problem worker는 group 단위 state를 갖는다: G개 reward, early-exit pass-rate 판정(16개 후 abort), pairwise group grader, advantage(read.md §2). group 단위 연산은 형제 rollout이 모두 있어야 실행할 수 있고(data dependency, L73), 형제들은 여러 rollout worker에 분산된다. 그래서 group을 모으는 owner가 별도로 필요하다. 열린 질문: 합친다면(G = 128, rollout당 수백 turn) 무엇이 나빠지는가?

## Q4. sales call 예시: problem worker = domain(sales / IF / tool) 하나를 소유? rollout worker = 대화 전체? (2026-11-25)
**Kernel:** 앞부분은 틀렸다. problem 하나 = scenario 하나이고, 그 scenario의 G개 rollout이 group 하나다. problem worker는 domain이 아니라 **problem(group) 단위**로 일을 받으며, process 하나가 여러 problem을 동시에 처리한다(read.md L33). problem을 problem worker에 어떻게 배정하는지(domain별 분할 여부)는 post에 없다. domain 비율을 정하는 것은 controller다: curriculum에서 problem을 고르고(L32), mixture weights는 runtime config 항목이다([[mai-rl-infrastructure]] p. 13). 뒷부분은 맞다. rollout worker는 진행 중인 대화 하나의 전체 state를 갖는다(read.md §3.1). 끝나면 payload를 rollout store에 넣고 reference만 넘긴다(L39).

## Q5. scenario 하나 = conversation 하나 아닌가? (2026-11-25)
**Kernel:** 아니다. scenario는 problem(입력 명세)이고, conversation은 그 scenario에서 **샘플한** rollout 하나다. 같은 scenario를 G번 돌리면 policy sampling(temperature)과 customer simulator의 sampling 때문에 서로 다른 conversation G개가 나온다. 수학 문제 하나에 풀이 G개가 나오는 것과 같은 구조다. G = 1이면 A = (r − mean)/std에서 r = mean이므로 advantage가 0이 되어 GRPO 신호가 없다. 그래서 group이 필요하다. 주의: customer simulator의 randomness도 reward 차이에 섞이므로, advantage 일부가 policy 차이가 아니라 고객 차이를 반영할 수 있다(→ ch-10/11).

## Q6. Rocket도 problem 하나에 rollout 여러 개를 만드는가? (2026-11-25)
**Kernel:** 그렇다. Base 2 post: problem worker가 "a set of rollout requests"를 보내고, group 전체의 advantage를 계산한다(read.md L33, L39). Fig. 4는 group 하나 안의 slowest / median / fastest rollout을 비교한 그림이다. Rocket v1 수치([[mai-thinking-1]] Sec. 3.1.5, 3.6.2): 먼저 G_early = 16개를 샘플해 pass rate가 [0.05, 0.8] 밖이면 abort하고, 안이면 계속해서 G = 128까지 샘플한다. 그 뒤 full group pass rate [0.1, 0.8] filter를 적용한다. read.md §2는 "128 more"라고 쓰고 card 표는 G = 128이라고 써서, 16개가 128에 포함되는지는 library에서 확정되지 않는다. Base 2 post에는 G 값이 없다.

## Q7. scenario가 같으면 고객 반응도 매 round 비슷하지 않은가? (2026-11-25)
**Kernel:** 첫 고객 발화는 같을 수 있다. 그러나 customer simulator는 대화 history에 조건부로 응답하므로, round 1에서 TMR 응답이 달라지면 round 2부터 고객 반응도 갈라진다. simulator를 temperature 0으로 고정해도 이 분기는 생긴다. 반대로 stage instruction이 강해서 고객 반응이 TMR 응답과 무관하게 수렴하면 두 가지가 생긴다: (a) group 안 reward 분산이 줄어 advantage ≈ 0이 된다(early-exit pass-rate filter가 걸러내는 경우, Q6). (b) 모델이 보는 대화 state의 다양성이 줄어든다(→ ch-13). 열린 질문: learner의 per-round 설계(best-of-G prefix 공유)에서는 customer randomness가 advantage에 들어가는가?

## Q8. 연속 점수(sales reward)에서 early-exit 기준은 pass rate 대신 무엇인가? (2026-11-25)
**Kernel:** 기준은 group 안 점수의 **spread**다. 평균이 아니다. 반례: (0.5, 0.5, 0.5, 0.5)는 평균이 중간이어도 A = 0이고, (0.95, 0.90, 0.60, 0.95)는 평균이 높아도 신호가 있다. binary reward에서는 분산 = p(1 − p)라서 평균(pass rate)이 spread를 결정하므로, pass-rate 범위 filter가 사실상 분산 filter다. 연속 점수에서는 평균과 spread가 분리되므로 spread를 직접 봐야 한다. learner 제안: range (max − min)/2. 주의점 두 가지. (a) range는 outlier 하나(judge parse 오류 등)에 끌려간다. (b) GRPO는 std로 나누므로 작은 차이도 증폭된다. (0.80, 0.81, 0.79, 0.80) → A = (0, +1.41, −1.41, 0). 기준선은 judge noise(같은 응답을 반복 채점했을 때의 std)와 비교해 정해야 한다(→ ch-11).

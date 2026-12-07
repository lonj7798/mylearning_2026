<!-- qa: rl-pipeline ch-02 읽기 Q&A. [[read_kor]]의 보조 자료. 주기별 질문을 이어서 기록한다. -->

# ch-02 Q&A — Async Loop (비동기 루프)

## Q1. GRPO Group은 Batch (배치)인가, Sample (샘플) 하나인가? (2026-11-25)
**핵심 답변.** 하나의 Group은 같은 Prompt (프롬프트)에서 뽑은 Rollout (롤아웃) G개의 묶음이다. GRPO Advantage (어드밴티지) A_i = (r_i − mean)/std는 이 G개 안에서 계산한다. 계층은 batch ⊃ group ⊃ rollout(sample)이다. 예를 들어 Olmo 3 7B Think에서 Batch 하나는 고유 Prompt 64개 × Group Size (그룹 크기) 8 = Rollout 512개다. MAI-Thinking-1은 G = 128을 사용한다. Rocket에서는 Problem Worker (문제 워커)가 그룹 하나를 담당한다. Fig. 4는 문제 하나의 그룹을 보여 준다. [[olmo-3-rl-pipeline]] Table 49

## Q2. Problem Worker가 한 라운드의 Group을 갖고 Rollout Worker로 N개를 만드는가? (2026-11-25)
**핵심 답변.** Problem Worker가 그룹의 Rollout 요청 G개를 보낸다. 작업 단위는 Rollout 하나지만 Rollout Worker (롤아웃 워커) 프로세스 하나가 여러 요청을 동시에 처리한다. Rocket에서 Group은 라운드가 아니라 **Problem (문제)** 단위다. Rollout 하나는 해당 문제의 Multi-Turn Trajectory (다중 턴 궤적) 전체다. SWE의 중앙값은 249턴이다(Fig. 2). Rollout Worker는 Sampler (샘플러) 호출 → Tool Call (도구 호출) → 반복 → Rollout별 채점까지 Agent Loop (에이전트 루프)를 수행한다. ‘라운드마다 Group’은 학습자가 제안한 Per-Round (라운드 단위) 설계이며, Rocket과의 차이는 ch-02 Discuss의 남은 질문이다.

## Q3. Problem Worker와 Rollout Worker를 왜 구별하는가? (2026-11-25)
**핵심 답변.** Rocket 글에 이유는 명시되지 않았다. 교사는 Fig. 1과 MAI-Thinking-1 Sec. 3.6에서 두 구성 요소가 맡는 상태의 단위가 다르다고 추론했다. Rollout Worker는 대화 이력, 대기 중인 Tool Call, Sampler 버전 등 Trajectory 단위 상태를 유지하며 Sampler와 도구의 응답을 기다린다(§3.1). Problem Worker는 Group 단위로 G개의 Reward (보상), 16개 샘플 뒤 중단 여부를 정하는 Early-Exit Pass Rate (조기 종료 합격률), Pairwise Group Grader (쌍대 비교 그룹 채점기), Advantage를 관리한다(§2). Group 단위 연산은 여러 Rollout Worker에 흩어진 같은 그룹의 Rollout이 모두 필요한 데이터 의존성을 가지므로 결과를 모으는 담당자가 따로 필요하다. 남은 질문은 두 역할을 합쳤을 때 G = 128이고 Rollout마다 수백 턴이라면 어떤 문제가 커지는가이다.

## Q4. 영업 통화에서 Problem Worker는 하나의 Domain (도메인)을 맡고 Rollout Worker는 대화 전체를 맡는가? (2026-11-25)
**핵심 답변.** 하나의 Problem은 하나의 Scenario (시나리오)이고, 그 시나리오의 G개 Rollout이 Group 하나다. Problem Worker는 **Problem (Group)** 단위로 일을 받으며 프로세스 하나가 여러 Problem을 동시에 처리한다. Rocket 글에는 도메인별 분할을 비롯한 Problem 배정 방식이 명시되어 있지 않다. 도메인 비율을 정하는 주체는 Controller (제어기)다. Curriculum (커리큘럼)에서 문제를 고르고 Mixture Weight (혼합 비중)는 Runtime Configuration (실행 중 설정)에 속한다. Rollout Worker는 진행 중인 대화 하나의 전체 상태를 맡는다(§3.1). 완료한 데이터는 Rollout Store (롤아웃 저장소)에 넣고 Reference (참조)만 넘긴다. [[mai-rl-infrastructure]] p. 13

## Q5. Scenario 하나가 Conversation 하나와 같은가? (2026-11-25)
**핵심 답변.** Scenario는 Problem의 입력 명세이고, Conversation (대화)은 여기에 조건을 맞춰 샘플링한 Rollout 하나다. 같은 Scenario를 G번 돌려도 Temperature (샘플링 온도)를 둔 Policy Sampling (정책 샘플링)과 Customer Simulator (고객 시뮬레이터)의 샘플링 때문에 서로 다른 대화 G개가 나온다. 수학 문제 하나에 풀이 G개가 나오는 것과 같다. G = 1이면 A = (r − mean)/std에서 r = mean이므로 Advantage가 0이 되어 GRPO 학습 신호가 사라진다. 고객 시뮬레이터의 Randomness (무작위성)도 Reward 차이에 영향을 주어 Advantage 일부에 정책 차이와 함께 고객 반응 차이가 반영될 수 있다(ch-10/11).

## Q6. Rocket도 하나의 Problem에 Rollout 여러 개를 만드는가? (2026-11-25)
**핵심 답변.** 그렇다. Base 2 글에서 Problem Worker는 Rollout 요청 묶음을 보내고 Group 전체의 Advantage를 계산한다. Fig. 4는 Group 하나 안에서 가장 느린 Rollout, 중앙값에 해당하는 Rollout, 가장 빠른 Rollout을 비교한다. Rocket v1은 먼저 G_early = 16개를 샘플링해 Pass Rate (합격률)가 [0.05, 0.8] 범위 바깥이면 중단한다. 범위 안에 있으면 G = 128까지 샘플링을 이어 가고 전체 Group에 [0.1, 0.8] 합격률 필터를 적용한다. 본문 §2의 ‘128개 더’와 자료 카드의 G = 128이 달라, 첫 16개가 128에 포함되는지는 자료로 확정할 수 없다. Base 2 글에는 G 값이 나오지 않는다. [[mai-thinking-1]] Sec. 3.1.5, 3.6.2

## Q7. Scenario가 같으면 매 라운드에 고객 반응도 비슷하지 않은가? (2026-11-25)
**핵심 답변.** 첫 고객 발화는 같을 수 있다. Customer Simulator는 이전 대화에 조건부로 응답한다. 따라서 라운드 1에서 TMR의 답변이 다르면 라운드 2부터 고객 반응도 달라질 수 있다. 이는 시뮬레이터의 Temperature를 0으로 고정해도 일어난다. 반대로 Stage Instruction (단계별 지시)이 강해 고객 반응이 TMR 응답에 상관없이 수렴하면 Group 내 Reward 분산이 줄어 Advantage ≈ 0가 된다. Q6의 Early-Exit Pass Rate 필터가 이런 경우를 걸러 낸다. 모델에 들어오는 대화 상태의 다양성도 줄어든다(ch-13). 남은 질문은 학습자의 라운드 단위 설계에서 Best-of-G Prefix (G개 중 최선 응답으로 만든 접두 문맥)를 공유해도 고객 반응의 무작위성이 Advantage에 들어가는가이다.

## Q8. 연속 점수의 영업 Reward에선 Pass Rate 대신 어떤 Early-Exit 기준을 쓰는가? (2026-11-25)
**핵심 답변.** 기준은 Group 내 점수의 Spread (흩어진 정도)다. (0.5, 0.5, 0.5, 0.5)는 평균이 중간이어도 A = 0이고, (0.95, 0.90, 0.60, 0.95)는 평균이 높아도 학습 신호가 있다. Binary Reward (이진 보상)에서는 분산 = p(1 − p)로 평균인 Pass Rate가 Spread를 결정한다. 연속 보상은 평균과 Spread가 독립적으로 달라질 수 있으므로 Spread를 직접 본다. 학습자는 Range (범위)를 이용한 (max − min)/2를 제안했다. Range는 Judge (판정 모델)의 출력 파싱 오류 같은 이상치 하나에 민감하다. 또 GRPO는 표준편차로 나누므로 (0.80, 0.81, 0.79, 0.80)처럼 작은 차이도 A = (0, +1.41, −1.41, 0)으로 증폭한다. 같은 응답을 반복 채점했을 때의 표준편차인 Judge Noise (판정 잡음)와 비교해 기준을 정해야 한다(ch-11).

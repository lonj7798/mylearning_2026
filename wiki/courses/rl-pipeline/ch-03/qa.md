<!-- qa: rl-pipeline ch-03 reading Q&A. Companion to [[read]]. Append-only across cycles. -->

# ch-03 Q&A — Policy Staleness: Definition, Decomposition, and Why It Hurts

## Q1. `ch-03`에서 정의한다는 "양(quantity)"은 구체적으로 무엇인가? (2026-12-07)
**Kernel:** `ch-01` L71("ch-03 defines the quantity")에서 말하는 대상은 **Policy Staleness**라는 수치다. Rocket은 이를 **토큰별(per token)**로 $\text{staleness} = T - v$ (학습에 쓰이는 시점의 learner step $T$ − 그 토큰을 생성한 sampler의 가중치 버전 $v$)로 정의한다(read.md §1.1). 여기에는 (1) 한 rollout 안에서도 턴마다 버전이 다를 수 있음, (2) 완료 후 대기 시간도 학습 시점 기준이므로 포함됨, (3) 첫 토큰 생성 전 대기는 포함되지 않음이라는 규칙이 따른다. 이어 §2에서 이를 `Sampler lag` $(s - v)$ + `생성~학습 사이 대기 스텝` $(T - s)$으로 분해해 `ch-05`(전송)와 `ch-04`(우선순위·드롭)가 각각 어느 항을 줄이는지 연결한다.

## Q2. "첫 토큰이 step 104에서 생성되었다"는 것은 해당 rollout 끝까지 step 104 모델로 샘플링했다는 뜻인가? (2026-12-07)
**Kernel:** 아니다. 에이전트가 784턴을 도는 동안(수 시간) sampler 가중치가 4 learner step마다 새 버전으로 갱신되므로, **한 rollout 안에서도 턴마다 다른 버전의 모델로 생성된다**(read.md §3.1, L114–132). Fig. 4의 가장 느린 rollout은 첫 턴을 step 104 가중치로 생성한 뒤, 진행 도중 가중치가 `108 → 112 → 116 → 120 → 124`로 바뀌면서 총 6개 버전이 섞였다. 결국 step 127에서 학습될 때 초기 토큰의 staleness는 $127 - 104 = 23$, 후반 토큰은 $127 - 124 = 3$이 된다. 한 trajectory 안에서도 버전이 바뀌기 때문에 staleness를 rollout 전체가 아닌 토큰별(per-token)로 재야 한다.

## Q3. 매 턴 생성할 때마다 가중치가 바뀌는 건가? (2026-12-07)
**Kernel:** 아니다. 매 턴마다 바뀌는 게 아니라, **weight refresh 주기(Fig. 4에서는 4 learner step마다, L115)**가 돌아올 때만 sampler 가중치가 바뀐다. 784턴 동안 버전이 6개(`104, 108, 112, 116, 120, 124`)만 쓰였으므로 평균 100턴 이상이 같은 버전 구간에서 생성됐고, 중간에 refresh 시점을 넘어갈 때 다음 턴부터 새 버전이 적용된다. 반면 몇 분 만에 끝나는 짧은 rollout은 대개 단일 버전으로 끝난다.

## Q1. sampler가 reasoning(생성) 중일 때 weight가 update되면 어떻게 되는가? (2026-12-07)
**Kernel:** framework마다 다르다(ch-05 §4). (1) verl: in-flight request를 abort하고 cache를 비운 뒤, 이미 생성한 token과 log-prob는 유지한다. 새 weight로 prefix KV를 다시 계산(re-prefill)하고 이어서 생성한다. (2) slime: pause in place 후 continue한다. 주기적 flush 사이에는 **old weight로 계산한 KV**를 그대로 쓰며 new weight로 생성한다. (3) open-instruct, PipelineRL: 기다리지 않고 in-flight update, stale KV 유지. (4) AReaL: interrupt 후 KV를 버리고 new weight로 재계산한다. 어느 방식이든 한 sequence 안에 **여러 version의 token이 섞인다**. 그래서 Rocket은 staleness를 token 단위로 정의한다(read.md L32; Fig. 4 slowest rollout = 6 versions, 같은 trajectory 안에서 staleness 3–23, L132). Rocket이 생성 도중 무엇을 하는지는 post에 없다(ch-05 L75). learner는 token별 sampling log-prob을 store에서 읽으므로, 어느 version에서 생성됐는지와 무관하게 실제 생성 확률로 보정할 수 있다.

## Q2. Rocket은 생성 도중 weight update를 어떻게 처리하는가? (2026-12-07)
**Kernel:** post는 명시하지 않는다(PDF p. 6–7을 다시 확인함; ch-05 L32, L75). post에서 확인되는 사실은 다섯 가지다. (a) 4 step마다 refresh하므로 sampler lag는 0–3이다. (b) transfer는 15 s다. (c) sampler는 "Tokens / logprobs / versions"를 반환한다(Fig. 1). (d) Fig. 4는 version을 "at each turn"으로 색칠했고, slowest rollout은 6개 version을 사용했다. 즉 rollout 진행 중에 weight가 바뀌고 version은 기록된다. (e) MAI-Thinking-1(Rocket v1)은 transfer가 "creates inference idleness and additional staleness"라고 쓴다. 15 s 동안 pause하는지 old weight로 계속 생성하는지, turn 중간에 바꾸는지 turn 경계에서 바꾸는지는 알 수 없다. version이 turn 단위로 표시된 것은 turn 경계 교체와 일치하지만 증거는 아니다.

## Q3. sampler lag는 어떻게 계산하는가? / 식의 "time"은 무엇인가? (2026-12-07)
**Kernel:** read.md L86–92. 기호: v = token을 생성한 sampler weight의 version(그 weight를 만든 learner step), s = 생성 순간 learner가 있던 step, T = 그 token을 학습하는 learner step. staleness = T − v = (s − v) + (T − s). **sampler lag = s − v**이다. k step마다 refresh하면 0 … k−1이다(Rocket k = 4 → 0–3). 예: sampler가 step-104 weight를 들고 있는데 learner가 step 106에 있을 때 생성된 token은 lag 2다. **"time"은 wall-clock 시각**이다. t_trained = 그 token을 쓰는 learner step이 실행된 시각, t_generated = token이 샘플된 시각. Δt(step 1회의 wall-clock)로 나누어 시간을 step 수로 바꾼다. 예: 10:00 생성, 13:00 학습, Δt = 30 min이면 6 step이고, lag 2를 더해 staleness 8. Δt가 일정하지 않으면 시각 대신 step 번호 T − s를 직접 쓴다.

## Q4. async RL에서는 step마다 training sample 수가 달라지는가? (2026-12-08)
**Kernel:** 단위를 나눠서 봐야 한다. (1) **prompt/group 수**는 대부분 고정한다. 모자라면 채운 뒤에 학습한다: slime은 `rollout_batch_size` groups를 모으고 reject된 group은 warm queue에서 대체한다. verl V1은 group을 evict하고 prompt 1개로 refill한다. open-instruct는 `global_batch_size`. Olmo 3는 64 prompts × 8 (ch-02 L234–235). (2) **group 안 rollout 수**는 drop 정책에 따라 줄 수 있다. Rocket Base 2는 실패 rollout만 drop하므로 group이 G보다 작아질 수 있다(ch-04 §3 표). (3) **token 수**는 response 길이 때문에 매 step 크게 달라진다. Rocket은 controller가 "packs training segments into learner batches"하며 "batch packing"이 runtime config 항목이지만, 무엇을 기준으로 고정하는지(segment 수인지 token 수인지)는 post에 없다. step마다 token 수가 다르면 loss aggregation(token 평균 vs prompt 평균, ScaleRL)이 gradient 크기에 영향을 준다(→ ch-12). staleness 식의 Δt가 일정하지 않은 이유도 여기에 있다(Q3).

## Q5. GRPO group 안에서도 version이 서로 다를 수 있는가? (2026-12-08)
**Kernel:** 그렇다. 두 층위에서 섞인다. (a) rollout 하나 안: Fig. 4 slowest rollout은 step 104–124의 6개 version을 사용했다. (b) group 안 rollout 사이: 같이 dispatch되어 같은 version(104)으로 시작해도 길이에 따라 사용한 version 집합이 다르다. Fig. 4 원본 색상 기준으로 fastest는 104–112, median은 104–116, slowest는 104–124를 사용했다(정정: 처음 답에서 "짧은 rollout은 104로 끝"이라고 한 것은 예시였고 Fig. 4와 맞지 않는다). dispatch가 다르거나 drop 후 재시도하면 시작 version부터 다르다. token 단위 보정은 가능하다(token별 sampling log-prob → importance ratio). 열린 질문(learner에게): group의 mean이 서로 다른 policy의 reward를 섞은 값이라면 advantage A_i는 무엇을 측정하게 되는가?

## Q6. Q5에서 rollout의 "길이"는 무엇을 뜻하는가? (2026-12-08)
**Kernel:** token 수가 아니라 **wall-clock 지속 시간**이다(Fig. 4의 x축은 hours). weight refresh는 learner step 기준이라 시간에 따라 일어나므로, 오래 실행된 rollout일수록 더 많은 refresh를 건넌다. 지속 시간을 늘리는 요인: turn 수, tool latency, inference queue 대기(read.md §2.3 표).

## Q7. "token 단위로 보정할 수 있다"는 무슨 뜻인가? (2026-12-08)
**Kernel:** sampler는 token마다 그 token을 만든 version의 확률 q를 기록한다. learner는 같은 token에 대해 자기 weight로 확률 π를 다시 계산하고, ratio ρ = π / q를 그 token의 gradient 가중치로 곱한다(importance sampling). 예: token "할인"이 q = 0.20(step-104 sampler)이고 learner에서 π = 0.30이면 ρ = 1.5, π = 0.05이면 ρ = 0.25다. q가 token별로 기록되므로, rollout 안에서 version이 섞여도 token마다 자기 생성 확률로 보정된다. ρ가 너무 크면 분산이 커지므로 상한을 둔다(TIS; open-instruct/Olmo 3 상한 2.0, ch-01 §3; 상세 ch-07). 한계: 이 보정은 token의 sampling 분포만 고친다. group mean(baseline)이 여러 policy의 reward를 섞은 문제(Q5)는 고치지 않는다.

## Q8. sampler는 생성된 token의 log-prob만 저장하는가? (2026-12-08)
**Kernel:** 그렇다. 기본은 token마다 scalar 1개(샘플된 token의 log q)와 version이다. Rocket store에는 "token IDs and sampling log probabilities"가 있다(ch-02 L41). ρ = π/q는 샘플된 token의 q만 있으면 계산되므로 전체 vocab 분포는 필요 없다. 전체 분포는 크기 때문에 비현실적이다(teacher 계산: 100K token × 150K vocab × 2 byte ≈ 30 GB/trajectory, scalar만 저장하면 ≈ 0.4 MB). 추가로 저장하는 경우: MoE routing replay(token별 routed experts; verl 옵션, MAI-Thinking-1), top-p mask replay(MAI-Thinking-1, mask 없이 학습하면 "catastrophic off-policy mismatch").

## Q9. AReaL의 decoupled objective는 어떻게 작동하는가? (2026-12-08)
**Kernel:** read.md §5.3 L272–304. policy는 세 개다: π_behav(생성한 stale sampler), π_prox(이번 update 직전 learner, learner가 다시 forward해서 계산), π_θ(update 중인 policy). naive PPO는 π_θ/π_behav를 [1−ε, 1+ε]로 clip하므로 trust region의 중심이 stale policy에 놓인다. 분해: π_θ/π_behav = (π_θ/π_prox) × (π_prox/π_behav). 앞의 factor만 clip하고(중심 = 최근 policy), 뒤의 factor는 gradient 없는 importance weight로 곱한다(clamp/mask). 예: π_behav = 0.10, π_prox = 0.25, π_θ = 0.27, A > 0, ε = 0.2. naive ratio 2.7 > 1.2이므로 clip되어 gradient 0이다. decoupled는 0.27/0.25 = 1.08이라 clip 안이므로 gradient가 흐르고, weight 0.25/0.10 = 2.5를 곱한다. 결과(AReaL Table 2): η = 4에서 naive 23.3 vs decoupled 42.2. η = ∞에서는 36.9 vs oracle 42.0. tolerance가 커질 뿐 cost가 사라지지는 않는다(L213).

## Q10. 느리게 끝나는 group(가장 느린 rollout이 group 전체를 붙잡는 경우)은 어떻게 해결하는가? (2026-12-08)
**Kernel:** GRPO를 쓰는 한 group barrier는 없앨 수 없고 줄이기만 할 수 있다(ch-02 L238). 대응은 네 층위로 나뉜다. ① 느린 rollout을 빨리 끝내기: in-flight rollout 우선 처리(ch-04 §2), turn/시간 limit와 timeout, inference-bound 배치(ch-04 §4). ② 실패가 대기를 늘리지 않게 하기: retry 대신 drop(Rocket Base 2)하되 baseline 편향을 감수한다(ch-04 §3). ③ 너무 stale한 데이터를 막기: admission 시점에 제한(AReaL η, ch-03 §5.1), 소비 시점에 drop(verl `max_off_policy_threshold`, §5.2), stale token mask. ④ 남은 staleness는 loss에서 보정: decoupled PPO, TIS(§5.3). Rocket post가 명시한 것은 ①과 ②, 그리고 staleness 측정이다. ③④를 Rocket이 쓰는지는 post에 없다.

## Q11. multi-round에서 staleness > threshold인 token만 mask하고 나머지로 학습하면? (2026-12-08)
**Kernel:** AReaL `mask_stale_tokens`가 이 방식이다(read.md §5.3). 핵심 성질: 한 trajectory 안에서 staleness는 **앞쪽 turn일수록 크다**(Fig. 4 slowest: 첫 turn 23 → 마지막 turn 3, L128–132). 따라서 threshold mask는 무작위가 아니라 체계적이다. (a) 긴 rollout의 앞쪽 turn(opening, 계획, 초기 tool call)이 빠지고 뒤쪽 turn만 학습된다. (b) outcome advantage는 trajectory 전체에 같은 값으로 붙으므로, 앞쪽 결정이 만든 결과의 credit이 뒤쪽 token에만 돌아간다. (c) 짧은 rollout은 거의 다 남으므로 gradient에서 짧은 task의 비중이 커진다(mixture가 사실상 바뀜, ch-13). 이점: 분산이 큰 importance ratio를 제거해 안정성을 얻는다. 측정 항목: turn index별, task 유형별 mask 비율.

## Q12. per-round 학습의 다른 문제는? / QC를 rollout에서 빼고 teacher로 쓰면? (2026-12-08)
**Kernel:** (1) learner 결론: round를 동기화하면 step k의 batch가 round k로만 채워진다(non-i.i.d.). 그래서 다른 round에서 배운 것이 약해질 수 있다(round 순환 forgetting). 대응: scenario 시작 시점을 어긋나게 해서 한 batch에 여러 round index가 섞이게 한다. 이 경우 round barrier 대신 약간의 staleness를 다시 받아들이게 된다. (2) QC + regenerate를 rollout loop에서 빼면 turn당 시간 tail이 줄어 round barrier 대기가 줄어든다. 또한 학습 token이 모두 policy가 실제로 샘플한 것이 되어, QC 선별로 생기던 분포 왜곡(ch-01에서 남긴 선택 질문)이 사라진다. 남은 설계 선택: QC를 reward(grader)로 쓸지, teacher(on-policy distillation의 token 단위 신호)로 쓸지.

## Q13. decoupled PPO는 데이터를 생성한 모델 기준으로 clip하는가? (2026-12-08)
**Kernel:** 반대다. 생성한 모델(π_behav) 기준으로 clip하는 것이 **naive PPO**이고, decoupled는 **이번 update 직전 learner(π_prox)** 기준으로 clip한다. 이름의 뜻: 표준 PPO의 π_old는 두 역할을 동시에 한다. (1) 데이터를 만든 behavior policy, (2) trust region의 중심. sync on-policy에서는 둘이 같은 policy다. async에서는 둘이 갈라지므로(예: 생성 step 104, 직전 learner step 126) 역할을 분리(decouple)한다. 중심은 π_prox에 두고 clip(π_θ/π_prox)를 쓴다. behavior 보정은 gradient 없는 weight π_prox/π_behav로 한다. sync일 때 π_prox = π_behav이면 weight = 1이 되어 표준 PPO와 같아진다.

## Q14. 여러 version이 섞인 trajectory는 어떻게 처리하는가? (2026-12-08)
**Kernel:** read.md §5.4 L310–322. behavior 분포는 token별 factor의 곱이다: q(y|x) = Π_t q_{v(t)}(y_t | h_t). 그래서 ratio도 token마다 **그 token을 생성한 version의 log-prob**로 계산한다: p_θ(y_t|h_t) / q_{v(t)}(y_t|h_t). 하나의 sampler version으로 전체를 다시 계산하면 안 된다(slime docs). sampler가 생성할 때 token별 log-prob과 version을 저장하는 이유다(Rocket Fig. 1 "Tokens / logprobs / versions"). AReaL Proposition 1: 섞인 trajectory는 단일 behavior policy의 sample과 같으므로, decoupled objective를 그대로 쓰되 π_behav 자리에 token별 저장 log-prob를 넣는다. 예: token 3개가 v104 / v108 / v124에서 생성됐다면 weight = π_prox(y_t)/q_{v(t)}(y_t)가 token마다 다르다. 참고: old-weight KV로 new weight가 이어 생성한 경우에도 저장된 log-prob이 실제 샘플링 확률이므로 q로 그대로 쓸 수 있다.

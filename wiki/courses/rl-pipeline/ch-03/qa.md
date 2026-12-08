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

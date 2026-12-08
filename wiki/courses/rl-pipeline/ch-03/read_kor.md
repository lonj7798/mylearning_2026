<!-- chapter: ch-03
     track: rl-pipeline
     kind: content
     title: Policy Staleness (정책 버전 지연)의 정의, 분해, 학습에 미치는 영향
     deps: [ch-02]
     sources: [[mai-rl-infrastructure]], [[mai-thinking-1]], [[areal-async-rl]], [[async-rollout]], [[slime]], [[pipelinerl]], [[areal-agent-pipelines]], [[truncated-importance-sampling]], [[scalerl]], [[slime-agentic-and-mismatch-examples]], [[open-instruct-rlvr-pipeline]]
     figures: figures/staleness-timeline_kor.html
-->

# 3장 — Policy Staleness (정책 버전 지연)의 정의, 분해, 학습에 미치는 영향

> **핵심 개념.** Rocket은 토큰마다 Staleness (정책 버전 지연)를 측정한다. 해당 토큰을 생성한 Policy Version (정책 버전)과 그 토큰을 학습에 사용할 때의 Learner (학습기) 버전 사이의 차이다 ([[mai-rl-infrastructure]] 5쪽). 학습 스텝 간격이 대략 일정하면 두 항으로 나뉜다. staleness ≈ sampler lag + (t_trained − t_generated) / (time between training steps) (6쪽). 첫 항인 Sampler Lag (샘플러 지연)는 토큰 생성 시점에 Sampler (샘플러)의 가중치 버전이 Learner보다 얼마나 뒤처져 있었는지를 나타낸다. Weight Transfer (가중치 전송)를 자주 하면 이 항을 제한할 수 있다. 둘째 항은 토큰 생성부터 학습에 사용할 때까지의 실제 경과 시간을 Learner Step (학습기 스텝) 수로 환산한 값이다. Agentic GRPO (에이전트형 GRPO)에서는 둘째 항이 대부분을 차지한다. Fig. 4의 한 그룹에서 가장 느린 Rollout (롤아웃)은 784턴 동안 가중치 버전 6개 (Step 104–124)로 샘플링했다. 가장 빠른 Rollout은 이를 7.6시간 기다렸고 세 Rollout은 모두 Step 127에서 학습에 사용됐다 (6–7쪽). Staleness가 커질수록 Sampler와 Learner의 토큰 확률 차이가 커진다. Fig. 3에서 Staleness와 평균 절대 Log-Probability (로그 확률) 차이의 선형 적합 결과는 R² = 0.76이며 Staleness가 0일 때는 두 확률이 정확히 일치했다 (5쪽). Fig. 3은 상관관계를 보여 준다. Staleness가 학습 성능을 떨어뜨린다는 인과적 근거는 공개 시스템에서 설정값을 바꿔 가며 비교한 통제 실험, 특히 AReaL Table 2에서 확인할 수 있다.
>
> **적용 지침.** Rollout이 Learner Step 몇 회를 넘겨 실행된다면 첫 학습 실행부터 토큰별 Staleness를 기록한다. 기록량을 줄여야 한다면 최소한 샘플마다 사용한 가장 오래된 가중치 버전을 남긴다. Fig. 4에서 한 그룹의 첫 토큰 생성과 학습 사이에 Learner Step이 23회 진행됐다 (6쪽). slime 문서도 여러 버전이 섞인 Trajectory (궤적)에서는 지연을 나타내는 단일 수치가 진단용이라고 설명한다 (slime@79aa41a `docs/en/advanced/rl-systems.md` L41). 기본 PPO에서는 최대 Staleness를 2 이하로 유지한다. 비동기성을 더 높여야 한다면 Behaviour Policy (행동 정책)와 Proximal Policy (근접 정책)를 분리하는 Decoupled Objective (분리형 목적 함수)를 사용한다. AReaL의 AIME24 점수는 η = 4에서 기본 PPO 23.3, 분리형 목적 함수 42.2였고, 동기식 Oracle (비교 기준 실행)은 42.0이었다 ([[areal-async-rl]] Table 2, 1.5B 수학 모델, 조건당 1회 실행). 분리형 목적 함수도 η = ∞에서는 36.9였으므로 유한한 상한을 둔다. 여러 프레임워크를 비교할 때는 먼저 단위를 환산한다. MAI-Thinking-1의 Inference Update (추론 가중치 갱신) 8회는 Gradient Step (기울기 업데이트) 40회에 해당하며 (Sec. 3.1.5), slime과 verl은 가중치 갱신 버전을 센다.

---

## 이 장에서 배우는 내용

ch-02에서는 어느 구성 요소도 Global Barrier (전체 동기화 지점)에서 기다리지 않는 학습 루프를 살펴봤다. 이 장에서는 그 설계의 이점과 비용을 수치로 표현한다. ch-04와 ch-05의 각 방법은 아래 분해식에서 특정 항을 줄이므로, 상황에 맞는 방법을 고르려면 항별로 살펴봐야 한다. 공개 프레임워크마다 Staleness를 재는 단위도 다르고, 작업 접수, 학습 데이터 소비, Loss (손실 함수) 중 어디에서 보정하는지도 다르다. 그 정의를 알아야 프레임워크 설정을 서로 비교하거나 Rocket의 설정과 비교할 수 있다.

**대화형 도표.** [Staleness 타임라인](figures/staleness-timeline_kor.html)은 Fig. 4의 GRPO 그룹을 Learner Step 축에 재현한다. 슬라이더로 가장 느린 Rollout에 속한 토큰 하나의 생성 시점을 고르면 Sampler Lag, 대기 시간 항, 두 항의 합을 볼 수 있다. 두 번째 패널은 가정한 스텝 간격으로 가장 빠른 Rollout과 완료 시점이 중간인 Rollout의 대기 시간을 Learner Step 수로 환산한다. §2와 §3을 읽을 때 함께 볼 수 있다.

![Fig. 4 그룹의 Staleness 타임라인 — 인터랙티브 figure의 정적 스냅샷](images/staleness-timeline_kor.png)

---

## §1 정의와 단위

### 1.1 Rocket의 정의

Rocket은 Policy Staleness를 토큰을 생성한 정책의 버전과 그 토큰으로 학습할 때의 Learner 버전 사이의 차이로 정의한다(5쪽). 이 정의에서 세 가지 성질이 나온다.

1. **토큰마다 다르다.** 여러 가중치 갱신에 걸쳐 생성되는 다중 턴 Trajectory에서 턴마다 Staleness가 다를 수 있다. Fig. 4에서 가장 느린 Rollout은 완료될 때까지 연속된 가중치 버전 6개를 사용했다(7쪽).
2. **학습 시점에서 잰다.** 같은 토큰도 기다리는 동안 Learner가 한 스텝씩 진행할 때마다 Staleness가 늘어난다. Rollout이 완료된 뒤 대기열에 머문 시간도 포함된다.
3. **첫 토큰 생성 전의 대기는 포함하지 않는다.** Rollout의 첫 토큰이 나오기까지 오래 기다려도 아직 생성된 토큰이 없으므로 Staleness가 누적되지 않는다 (7쪽).

### 1.2 시스템마다 다른 Staleness 단위

Rocket의 Fig. 3 가로축 (0–40)과 Fig. 4에 쓰인 단위는 Learner Step (학습기 스텝)이다. 다른 시스템에서는 가중치 갱신 횟수나 모델 버전 차이를 세기도 한다.

| 시스템 | 단위 | 측정 대상 | 출처 |
|---|---|---|---|
| Rocket (Base 2) | Learner Step (학습기 스텝) | 토큰별 | [[mai-rl-infrastructure]] 5–6쪽 |
| Rocket v1 (MAI-Thinking-1) | Inference Update (추론 가중치 갱신), 갱신당 Gradient Step 5회 | Rollout별 제외 규칙 | [[mai-thinking-1]] Sec. 3.1.5. 추론 가중치 갱신 8회 초과 지연(Gradient Step 40회 뒤처짐) |
| slime | 가중치 갱신 버전 | 샘플별로 현재 버전에서 샘플 내 최소 버전을 뺀 값 | slime@79aa41a `slime/utils/staleness.py` L10–17 |
| verl V1 | 모델 버전 | Trajectory별로 사용한 버전의 범위, 현재 버전과 사용한 최신 버전의 차이, 현재 버전과 사용한 가장 오래된 버전의 차이 | verl@8357f1e `docs/advance/v1_async_trainer.md` L74–78 |
| AReaL | 정책 버전 | 샘플별 Admission (작업 접수) 한도와 선택적 토큰별 Mask (마스크) | AReaL@bcef492 `areal/infra/staleness_manager.py` L92–113, `areal/api/cli_args.py` L3312–3319 |
| open-instruct | Learner Step (`model_step`) | 결과별 | open-instruct@f020e9a `open_instruct/data_loader.py` L996–1005 |

가중치를 Learner Step k회마다 동기화하면 가중치 버전 하나는 Learner Step k회에 해당한다. 따라서 slime의 `staleness/max = 2`와 Rocket Fig. 3의 2를 직접 비교하려면 두 시스템 모두 매 스텝 동기화해야 한다.

slime은 다음 코드처럼 토큰별 Staleness를 샘플 하나의 수치로 요약한다.

```python
# slime@79aa41a slime/utils/staleness.py L10–17
def sample_staleness(sample: Sample, current_weight_version: int) -> int | None:
    versions = sample.weight_versions or []
    if not versions or any(not str(v).isascii() or not str(v).removeprefix("-").isdigit() for v in versions):
        return None
    numeric_versions = [int(v) for v in versions]
    if max(numeric_versions) > current_weight_version:
        return None
    return current_weight_version - min(numeric_versions)
```

slime은 샘플에서 사용한 가장 오래된 가중치 버전과 현재 버전의 차이를 그 샘플의 Staleness로 삼는다. 토큰별로 보면 최댓값이며 토큰 전체를 평균하면 이보다 낮다. slime 문서는 긴 Trajectory에 여러 버전이 섞일 수 있으므로 지연을 나타내는 단일 수치는 진단용이라고 설명한다 (`docs/en/advanced/rl-systems.md` L41). 그래서 verl은 세 가지를 기록한다. Trajectory 안의 버전 수 (`trajectory_spans`), 현재 버전과 사용한 최신 버전의 차이 (`trajectory_staleness`), 현재 버전과 사용한 가장 오래된 버전의 차이 (`trajectory_staleness_worst`)다 (verl `v1_async_trainer.md` L74–78).

---

## §2 Staleness의 두 항

### 2.1 분해식

Rocket 글은 Training Step (학습 스텝) 사이의 간격이 대략 일정할 때 토큰의 Staleness를 다음과 같이 근사한다.

```
staleness ≈ sampler lag + (time when token is trained on − time when token was generated) / (time between training steps)
```

6쪽은 두 항을 다음과 같이 설명한다.

- **Sampler Lag (샘플러 지연)**는 토큰이 생성될 때 Sampler의 정책 버전이 Learner보다 얼마나 뒤처져 있는지를 나타낸다.
- **둘째 항**은 생성에서 학습까지 쌓이는 Staleness다. 이 시간에는 해당 토큰의 Rollout을 끝내는 시간, 같은 GRPO 그룹의 나머지 Rollout을 기다리는 시간, 완료된 그룹이 Learner를 기다리는 시간이 들어간다(6쪽).

### 2.2 분해식의 유도

v는 토큰 생성에 사용한 Sampler의 가중치 버전, s는 그 순간의 Learner Step, T는 그 토큰을 학습에 사용한 Learner Step이다. 세 값 모두 Learner Step 단위로 나타낸다. 정의에 따라 staleness = T − v다. 우변에 s를 더하고 빼면 다음과 같다.

```
T − v = (s − v) + (T − s)
```

첫째 괄호는 Sampler Lag다. 둘째 괄호는 토큰 생성부터 학습까지 경과한 Learner Step 수다. 스텝 간격 Δt가 일정하면 T − s = (t_trained − t_generated) / Δt다. 스텝 단위로 표현한 항등식은 정확히 성립한다. Δt가 일정하다는 가정은 둘째 항을 실제 경과 시간으로 표현할 때만 필요하다. 응답이 길어져 스텝에 걸리는 시간이 늘어나는 등 Δt가 변하면 스텝 수를 직접 센다.

### 2.3 각 항이 달라지는 요인

| 항 | 결정 요인 | 한도를 정하는 요인 | 조정 방법 (관련 장) |
|---|---|---|---|
| Sampler Lag | 동기화 주기 k와 전송 시간 | 전송이 빠르면 0 … k − 1스텝 | 잦은 Weight Transfer (ch-05) |
| Rollout 진행 시간 | 턴 수, 도구 응답 시간, 추론 대기열 | Rollout Timeout (제한 시간) | 진행 중인 Rollout 우선 (ch-04) |
| 그룹 완료 대기 | 같은 그룹에서 가장 느린 Rollout, 재시도 횟수 | 실패한 Rollout 제외 (ch-04) | 실패한 결과 제거 (ch-04) |
| Learner가 데이터를 가져갈 때까지의 대기 | Controller 대기열 길이 | Learner 처리 용량 | Inference-Bound (추론 병목)가 되도록 자원 배분 (ch-04) |
| 분모 Δt | 추론 병목에서 Batch Size (배치 크기) / 추론 처리량 | 학습기 스텝 시간 | 배치 크기가 고정이면 추론 용량을 늘릴수록 Staleness가 *커진다* (ch-04) |

마지막 행에서 추론을 늘리면 오히려 Staleness가 커지는 이유를 ch-04에서 유도한다.

---

## §3 Fig. 4 — GRPO 그룹 하나의 항별 분석

Fig. 4 (6쪽)는 한 GRPO 그룹의 Rollout 3개가 작업을 전달받는 순간부터 학습에 사용되는 스텝까지를 추적한다. 각 턴의 색은 추론 서버가 샘플링에 사용한 모델 가중치 버전을 나타낸다. 아래 수치는 Fig. 4의 텍스트와 6–7쪽 본문에서 가져왔다.

| 항목 | 값 | 위치 |
|---|---|---|
| 가장 느린 Rollout에서 사용한 가중치 버전 | Learner Step 104, 108, 112, 116, 120, 124 (연속된 버전 6개) | Fig. 4 제목, 7쪽 |
| 갱신 주기 | 추론 서버의 새 가중치 갱신 주기 4스텝, Sampler Lag 0–3스텝 | Fig. 4 축, 6쪽 |
| 첫 추론 요청 전 대기 | Fig. 4의 각 Rollout은 24분 대기 | 7쪽 |
| 가장 느린 Rollout의 길이 | 모델 추론, 도구 호출, 대기를 거치며 진행한 784턴 | Fig. 4 |
| 가장 빠른 Rollout이 가장 느린 Rollout을 기다린 시간 | 7.6시간 | Fig. 4, 7쪽 |
| 중간 Rollout이 가장 느린 Rollout을 기다린 시간 | 5.6시간 | Fig. 4 |
| 그룹 완료 이후 Controller 대기열 | 12초 | Fig. 4, 7쪽 |
| 학습 | Step 127에서 함께 학습 · 3분 | Fig. 4 |
| 가로축 | 작업 전달 이후 0–12시간 | Fig. 4 |

![Rocket Fig. 4 — original](images/source/rocket-fig4.png)
*원본 figure: Microsoft AI, "RL infrastructure at Microsoft AI" (Rocket post), p. 6. 로컬 전용 파일 (저작권 때문에 commit하지 않음).*

**자료 카드와 본문의 표기 차이.** 자료 카드 [[mai-rl-infrastructure]]는 Fig. 4를 ‘가장 느린 Rollout이 Step 104 가중치에서 24분 동안 대기했다’고 요약한다. 7쪽 본문에 따르면 Rollout 3개가 모두 첫 추론 요청을 보내기까지 24분을 기다렸다. 이 장에서는 본문을 따른다.

### 3.1 가장 느린 Rollout

가장 느린 Rollout의 첫 토큰들은 Step 104 가중치에서 생성됐고, 학습에는 Step 127에서 사용됐다. Learner 버전을 그 학습 스텝의 번호로 세면 첫 토큰들의 Staleness는 127 − 104 = 23 Learner Step이다. Rocket 글에서는 Step 127에서 Learner 버전을 126으로 세는지 127로 세는지 밝히지 않았다. 그 기준에 따라 Staleness는 22 또는 23이다.

§2.2의 식을 적용해 보자. Learner가 Step 105에 있고 Sampler가 여전히 Step 104 가중치로 토큰을 생성하면 Sampler Lag는 1, 대기 시간 항은 127 − 105 = 22다. Learner가 Step 107일 때 생성한 토큰은 Sampler Lag가 3, 대기 시간 항이 20이다. Step 104 가중치로 생성한 토큰이라면 두 항의 합은 언제나 23이다. 두 항을 나누면 각 조치가 줄일 수 있는 몫을 알 수 있다. 동기화를 빠르게 해 줄일 수 있는 몫은 Sampler Lag 0–3스텝이다. 나머지 20–23스텝은 Rollout 자체에 걸린 시간과 그룹이 완료될 때까지 기다린 시간에서 생긴다.

Rollout 후반부에 Step 124 가중치로 생성한 토큰의 Staleness는 3이다. 따라서 같은 Trajectory에서도 Staleness가 약 3–23스텝에 걸쳐 분포한다. PipelineRL도 실행 중 가중치를 갱신하는 경우에 같은 현상을 보고한다. 시퀀스가 길면 앞부분 토큰의 지연이 더 크다 ([[pipelinerl]] Fig. 3a).

### 3.2 가장 빠른 Rollout과 완료 시점이 중간인 Rollout

본문에 따르면 세 Rollout은 같은 그룹으로 함께 전달됐고 각각 첫 요청을 보내기 전에 24분을 기다렸다. 따라서 첫 토큰들은 가장 느린 Rollout의 첫 토큰과 비슷한 시점에 생성됐으며, Step 104 가중치를 함께 썼을 가능성이 높다. 이는 정황에 따른 추론이다. 그림의 텍스트에는 가장 빠른 Rollout과 완료 시점이 중간인 Rollout의 막대에 가중치 버전이 표시돼 있지 않다.

두 Rollout의 Staleness가 더 늘어나는 구간은 그룹 완료를 기다리는 동안이다. 가장 빠른 Rollout의 토큰은 그룹이 끝나기까지 7.6시간을 기다렸다. 이를 스텝 수로 바꾸려면 글에 명시되지 않은 Δt가 필요하다. 그림의 가로축은 12시간이며, 처음 24분을 제외한 구간에 적어도 Step 108부터 Step 127까지의 간격 19개가 들어간다. 따라서 Δt ≤ 11.6 h / 19 ≈ 37 min이다. 그러면 같은 그룹의 가장 느린 Rollout을 기다린 7.6시간만으로 Staleness가 최소 7.6 × 60 / 37 ≈ 12 Learner Step 늘었다. 이 값들은 그림의 가로축 범위에서 유도한 추정치다.

### 3.3 그룹이 단계별로 보낸 시간

| 단계 | Staleness에 미치는 영향 | Fig. 4의 값 |
|---|---|---|
| 첫 토큰 전 대기열 | 없음 | 24분 |
| 여러 가중치 버전에 걸친 생성 | 토큰당 Sampler Lag 0–3스텝과 생성 후 경과 시간 | 784턴, 버전 6개 |
| 빠른 Rollout이 가장 느린 Rollout을 기다림 | 생성 후 경과 시간만 증가 | 7.6시간(가장 빠른 Rollout), 5.6시간(중간 Rollout) |
| 채점 | 생성 후 경과 시간만 증가 | 구간 표시, 지속 시간 미공개 |
| Controller 대기열 | 생성 후 경과 시간만 증가 | 12초 |
| 학습 스텝 | — | 3분 |

Controller 대기열의 12초는 그룹을 기다린 수 시간에 비하면 영향이 작다. Rocket은 추론이 병목이 되도록 Learner에 여유 용량을 확보해 이런 상태를 유지한다 (ch-04).

---

## §4 Staleness가 학습에 미치는 영향

### 4.1 Rocket Fig. 3의 관찰

Fig. 3 (5쪽)은 Rollout마다 점을 하나씩 찍어 Staleness (가로축 0–40)와 Sampler 및 Learner의 평균 절대 Log-Probability 차이 (세로축 0–0.05)를 비교한다. 선형 적합의 결정계수는 R² = 0.76이다. Staleness가 0인 지점에는 ‘가중치가 같으면 정확히 일치’라고 표시돼 있다. 그림 설명에 따르면 Staleness가 클수록 Learner와 Sampler의 토큰 확률 차이도 크다. 본문은 Staleness가 0일 때 두 확률이 같으며, 자세한 내용은 Numerical Parity (수치 일치) 절에 있다고 설명한다 (5쪽).

![Rocket Fig. 3 — original](images/source/rocket-fig3.png)
*원본 figure: Microsoft AI, "RL infrastructure at Microsoft AI" (Rocket post), p. 5. 로컬 전용 파일 (저작권 때문에 commit하지 않음).*

이 그림은 다음 세 가지 관점에서 해석할 수 있다.

1. **Parity (수치 일치)가 성립하면 확률 차이는 가중치 버전 차이에서만 생긴다.** slime 문서는 학습과 Rollout 사이의 Log-Probability 차이를 Parameter Staleness (파라미터 버전 지연)인 log p_{v_t} − log p_{v_s}와 Same-Version Engine Mismatch (동일 버전 엔진 불일치)인 log p_{v_s} − log q_{v_s}로 나눈다. 결정론적 Kernel (커널)로 줄일 수 있는 것은 둘째 항이다 (slime `rl-systems.md` L33–41). Rocket의 Bitwise Parity (비트 단위 일치)는 둘째 항을 0으로 만들므로 Staleness 0에서 확률이 정확히 일치한다. Fig. 3에서 0이 아닌 차이는 가중치가 달라지면서 생긴다. 두 엔진의 수치가 일치하지 않는 시스템에서는 곡선이 0보다 위에서 시작한다. 예를 들어 verl의 MXFP8 문서는 동기 학습에서도 BF16 Rollout의 `rollout_corr/kl`이 0.0006–0.0008이었다고 보고한다 (verl@8357f1e `docs/low_precision/mxfp8.md` L85–86).
2. **서로 다른 Rollout을 비교해 얻은 상관관계다.** Staleness가 큰 Rollout은 대체로 긴 Agentic Rollout이기도 하다 (Fig. 2). 짧은 Rollout과는 가중치 버전 차이 외에도 과제 유형, 길이, 토큰 분포가 다르다. 따라서 Fig. 3의 기울기에는 가중치 변화와 과제 구성의 영향이 함께 반영돼 있다. Rocket 글은 두 효과를 분리하지 않았다.
3. **확률 차이를 보여 주지만 학습 성능은 직접 측정하지 않는다.** Log-Probability 차이가 커지면 Off-Policy (오프폴리시) 목적 함수의 Importance Ratio (중요도 비율)가 1에서 더 멀어진다. 그것이 학습에 미치는 영향은 목적 함수에 따라 달라진다. Rocket 글은 Off-Policy 학습에서 두 정책의 토큰 확률과 Activation (활성값)이 달라져 학습이 불안정해질 위험이 커진다고 정성적으로 설명한다 (5쪽).

### 4.2 공개 시스템에서의 통제 실험

| 연구 | 실험 설정 | 결과 | 근거 유형 |
|---|---|---|---|
| [[areal-async-rl]] Table 2 | 1.5B 모델, 수학 과제, 250스텝, η = 최대 Staleness | AIME24 기본 PPO / Decoupled Objective. η = 1 → 41.8 / 42.1, η = 2 → 40.0 / 41.8, η = 4 → 23.3 / 42.2, η = 8 → 35.7 / 41.0, η = 16 → 35.8 / 38.7, η = ∞ → 34.0 / 36.9, Oracle (η = 0) 42.0 | η를 바꿔 가며 비교한 통제 실험, 조건당 1회 |
| [[areal-async-rl]] Fig. 5c | 동일한 설정 | Effective Throughput (유효 처리량) 128.7k tok/s (η = 0) → 371.7k (η = 8) → 396.8k (η = ∞) | 지연을 허용했을 때 처리량의 변화 |
| [[scalerl]] Fig. 4b | 8B, PipelineRL | 최대 Off-Policyness (오프폴리시 정도) k = 8이 실험한 값 중 가장 좋음 | 통제 실험, 곡선 적합 |
| [[pipelinerl]] Fig. 6 | Qwen2.5-7B, 수학 과제 | 일부 토큰의 생성 버전은 학습 버전보다 50K 샘플 넘게 뒤처졌다. 그래도 ESS (유효 표본 크기)는 기존 방식에서 G = 8일 때와 비슷했다. G = 16과 32에서는 ESS가 감소했다. | 통제 실험 |
| [[mai-thinking-1]] Sec. 3.1.5 | Rocket v1 운영 | 지연이 추론 가중치 갱신 8회(학습 스텝 40회)를 넘는 Rollout 제외. On-Policy Freshness (온폴리시 최신성)를 조금 완화해 처리량을 크게 높임. 길이가 길 때 Off-Policyness를 줄이기 위해 LR (학습률) 9e−7 적용 | 운영 사례, Ablation (제거 실험) 결과 미공개 |

![AReaL Table 2 — original](images/source/areal-async-rl-table2.png)
*원본 figure: Fu et al., AReaL (arXiv 2505.24298), p. 9. 로컬 전용 파일 (저작권 때문에 commit하지 않음).*

![AReaL Fig. 5 — original](images/source/areal-async-rl-fig5.png)
*원본 figure: Fu et al., AReaL (arXiv 2505.24298), p. 9. 로컬 전용 파일 (저작권 때문에 commit하지 않음).*

![AReaL Table 2 AIME24와 최대 Staleness — 다시 그린 chart](images/redraw-areal-table2-staleness.svg)
*다시 그린 chart (commit 대상): 위 표에 인용한 AReaL Table 2의 AIME24 값만 사용했다. 셀마다 실행 1회이며 오차 범위는 보고되지 않았다.*

AReaL의 표에서 두 가지를 확인할 수 있다.

- **기본 PPO의 성능 저하는 η에 따라 단조롭게 커지지 않았다.** η = 4에서는 23.3, η = 8에서는 35.7이었다. 조건당 1회만 실행했으므로 η의 효과와 실행마다 생기는 변동을 구분할 수 없다. 논문은 Seed (시드) 수를 보고하지 않았다 ([[areal-async-rl]] Verification).
- **Decoupled Objective (분리형 목적 함수)는 더 큰 Staleness를 견딜 수 있게 한다.** 다만 η = ∞일 때 점수는 36.9로 동기식 기준 42.0보다 낮았다. 보정을 적용하더라도 Staleness에는 비용이 따른다.

이 실험들은 모두 1.5B–8B 모델로 수학 또는 코드 과제를 풀었고 Rollout 길이는 최대 32K 토큰이었다. 한 시간 이상 걸리는 Agentic Rollout은 시험하지 않았다. 그런 환경에도 실험이 보여 준 효과의 방향은 참고할 수 있지만, 수치로 제시된 임계값을 그대로 적용하기는 어렵다.

---

## §5 공개 프레임워크가 Staleness를 제한하고 보정하는 방법

Staleness는 다음 네 지점에서 제한하거나 보정할 수 있다. 한 번의 학습 실행에서도 여러 방식을 조합할 수 있다.

### 5.1 Admission (작업 접수) 단계에서 지연이 커질 작업 제한

AReaL은 지금까지 접수한 샘플 수와 현재 실행 중인 샘플 수의 합이 앞으로 η개 버전 내에 Learner가 처리할 수 있는 범위에 있을 때만 새 Rollout을 접수한다.

```python
# AReaL@bcef492 areal/infra/staleness_manager.py L99–113
with self.lock:
    current_version = self.version_provider.get_version()
    # Calculate concurrency-based capacity
    max_concurrent_rollouts = max(1, self.max_concurrent_rollouts)
    concurrency_capacity = max_concurrent_rollouts - self.rollout_stat.running

    # Calculate staleness-based capacity
    ofp = self.max_staleness
    sample_cnt = self.rollout_stat.accepted + self.rollout_stat.running
    consumer_bs = max(1, self.consumer_batch_size)
    staleness_capacity = (ofp + current_version + 1) * consumer_bs - sample_cnt

    # Return the minimum of both constraints
    capacity = min(concurrency_capacity, staleness_capacity)
    return capacity
```

현재 버전이 i이고 Batch Size (배치 크기)가 B이면 접수됐거나 진행 중인 샘플은 최대 (η + i + 1) · B개다. 이 방식은 접수한 샘플을 접수 시점부터 η개 버전 내에 학습에 사용하는 것을 목표로 한다. 한도는 샘플 수로 계산하며 샘플이 대략 접수 순서대로 소비된다고 가정한다. 따라서 일찍 접수한 Rollout이 여러 스텝 동안 실행되다가 늦게 끝나면 실제 Staleness는 η를 초과할 수 있다. AReaL의 검색 Agent (에이전트) 설정에서는 `max_head_offpolicyness: 4`와 `max_concurrent_rollouts: 160`을 사용한다 ([[areal-agent-pipelines]] Pipeline step 2). 정책 버전 지연 한도의 기본값인 0을 적용하면 동기식으로 동작한다 (`cli_args.py` L3304–3311).

### 5.2 훈련에 사용하기 전에 지연이 큰 데이터 제거

open-instruct는 생성에 사용한 모델 스텝이 현재 학습 스텝보다 너무 오래되면 결과를 버리고 새 Prompt (프롬프트)로 대체한다.

```python
# open-instruct@f020e9a open_instruct/data_loader.py L996–1005
def result_is_stale(model_step: int | None, training_step: int | None, max_result_age_steps: int | None) -> bool:
    """Whether an async rollout result is too far behind the current training step.

    Returns False (never stale) when staleness checking is disabled or the inputs are
    unavailable. A result is stale when ``training_step - model_step`` exceeds
    ``max_result_age_steps``.
    """
    if max_result_age_steps is None or training_step is None or model_step is None:
        return False
    return training_step - model_step > max_result_age_steps
```

호출 측 코드는 지연이 한도를 넘긴 결과를 버리고 새 Prompt를 넣는다 (`data_loader.py` L1086–1105). verl V1의 `max_off_policy_threshold`는 첫 생성부터 학습에 사용할 때까지 모델 버전이 얼마나 뒤처져도 되는지를 정하며 기본값은 8이다. `max_off_policy_strategy`가 `drop`이면 한도를 넘긴 Prompt 그룹을 제거한다. GRPO에서는 Trajectory 하나라도 한도를 넘기면 샘플 전체를 버린다. `wait`이면 임계값에 도달한 진행 중 그룹이 완료될 때까지 기다린다 (verl `v1_async_trainer.md` L67–71). MAI-Thinking-1은 Gradient Step 40회를 한도로 두고 이를 넘긴 Rollout을 버렸다. Base 2 글은 Policy Staleness 한도를 Rocket의 런타임 설정 항목으로 나열하며 (13쪽), 구체적인 값은 밝히지 않았다.

학습에 사용하기 직전에 결과를 버리면 이미 생성에 쓴 연산이 낭비된다. 접수 단계에서 제한하면 그 낭비를 피할 수 있지만 Sampler가 유휴 상태에 놓일 수 있다. 결과를 기다리면 데이터를 보존할 수 있지만 Learner의 진행이 멈출 수 있다.

### 5.3 Loss (손실 함수)에서 비율 보정

Staleness가 큰 데이터까지 학습에 사용한다면 해당 데이터를 생성한 Behaviour Policy (행동 정책)를 목적 함수에 반영해야 한다.

- **Decoupled PPO (분리형 PPO, AReaL).** Clipping (클리핑)을 적용하는 비율은 π_θ / π_prox다. π_prox는 현재 업데이트 직전의 정책이다. 클리핑 바깥에 곱하는 가중치 π_prox / π_behav는 데이터를 생성한 Behaviour Policy와의 차이를 보정한다 ([[areal-async-rl]] Technical Details 3). 구현에서는 먼저 근접 정책을 분모로 둔 비율을 클리핑하고, 이후 행동 정책에 대한 보정 가중치를 곱한다.

```python
# AReaL@bcef492 areal/utils/functional/functional.py L556–579
clipped_ratio = torch.clamp(
    ratio,
    1.0 - eps_clip,
    1.0 + (eps_clip if eps_clip_higher is None else eps_clip_higher),
)

pg_loss1 = -advantages * ratio
pg_loss2 = -advantages * clipped_ratio
clip_mask = pg_loss1.detach() < pg_loss2.detach()
pg_loss = torch.max(pg_loss1, pg_loss2)
if c_clip is not None:
    assert c_clip > 1.0, c_clip
    pg_loss3 = torch.sign(advantages) * c_clip * advantages
    dual_clip_mask = pg_loss3.detach() < pg_loss.detach()
    pg_loss = torch.min(pg_loss, pg_loss3)
else:
    dual_clip_mask = torch.zeros_like(clip_mask)

# Apply behavioural importance weight from rejection sampling
if rejection_sampling is not None:
    behave_approx_kl = proximal_logprobs.detach() - old_logprobs.detach()
    behave_mask = (behave_imp_weight > 0).logical_and(loss_mask.bool())
    behave_approx_kl = torch.where(behave_mask, behave_approx_kl, 0.0)
    pg_loss = pg_loss * behave_imp_weight
```

  여기서 `ratio`는 exp(logprobs − proximal_logprobs)다 (L546–549). `behave_imp_weight`는 π_prox / π_behav이며 `apply_rejection_sampling`이 값의 범위를 제한하거나 일부 항을 마스킹한다 (L189–441). Trust Region (신뢰 영역)의 중심을 오래된 정책 대신 최근 정책에 두므로 Table 2의 Decoupled Objective는 η = 8에서도 성능을 더 잘 유지한다.
- **Truncated Importance Sampling (절단 중요도 샘플링).** PPO Clipping 바깥에서 기울기에 min(π_learner(θ_old) / π_sampler(θ_old), C)를 곱한다 ([[truncated-importance-sampling]] Key Contributions). 원래는 동일한 버전에서의 엔진 불일치를 보정하기 위한 방법이지만, Sampler의 Log-Probability가 더 오래된 버전에서 나온 경우에는 같은 항으로 Staleness를 보정할 수 있다. open-instruct는 기본적으로 ρ의 상한을 2.0으로 둔다 (`grpo_utils.py` L129–137). PipelineRL은 Importance Weight (중요도 가중치)의 상한을 5로 둔다 ([[pipelinerl]] Setup).
- **Staleness가 큰 토큰을 마스킹한다.** AReaL의 선택 옵션 `mask_stale_tokens`는 해당 정책 버전이 `max_head_offpolicyness`보다 많이 뒤처진 토큰을 Actor Loss (액터 손실)에서 마스킹한다 (`cli_args.py` L3312–3319). 이 옵션은 `ppo_update`에 전달된다 (`areal/trainer/rl_trainer.py` L1172–1177). slime의 `--mask-offpolicy-in-partial-rollout`은 중단한 Rollout을 이어서 생성할 때 기존 Prefix (앞부분)의 손실을 0으로 만든다 ([[slime-agentic-and-mismatch-examples]] Fully async staleness).

Rocket이 Base 2의 Loss에서 어떤 보정을 쓰는지는 해당 글에 명시돼 있지 않다. MAI-Thinking-1은 Importance Weight (중요도 가중치)를 적용한 GRPO 목적 함수에서 모든 분기의 바깥쪽 비율에 clip(r, r_min, r_max)를 적용하며 r_min = 0, r_max = 50으로 설정한다고 설명한다 ([[mai-thinking-1]] Sec. 3.1.1, 3.1.5). 두 엔진의 Log-Probability 차이는 Off-Policy RL의 Importance Sampling (중요도 샘플링) 보정을 불안정하게 만들 수 있다고도 지적한다 (Sec. 3.6.4).

### 5.4 여러 버전이 섞인 Trajectory (궤적)

가중치 갱신을 여러 번 거치며 생성한 Trajectory의 Behaviour Distribution (행동 정책 분포)은 각 버전에 해당하는 조건부 확률을 곱한 값이다. slime 문서는 토큰 k에서 버전이 한 번 바뀌는 경우를 다음과 같이 표현한다.

```
q(y | x) = Π_{t ≤ k} q_{v0}(y_t | x, y_<t) · Π_{t > k} q_{v1}(y_t | x, y_<t)
```

slime 문서에 따르면 토큰 수준의 Importance Ratio는 p_θ(y_t | h_t) / q_{v(t)}(y_t | h_t)를 사용해야 한다. 여러 버전이 섞인 응답 전체에 현재 Sampler 하나의 확률을 대입할 수 없다 (slime@79aa41a `docs/en/advanced/rollout-scheduling.md` L34–41). 그래서 Sampler는 토큰마다 생성에 사용한 버전을 반환해야 하고 (ch-02), Learner는 한 버전으로 Log-Probability를 재계산하는 대신 Sampler가 저장한 값을 읽어야 한다. 같은 이유에서 Rocket의 Fig. 1은 토큰과 Log-Probability 옆에 가중치 버전을 표시하며, Rollout Store (롤아웃 저장소)에 샘플링 당시의 Log-Probability를 보관한다 (3쪽).

AReaL의 Proposition 1 (명제 1)은 이를 보완한다. 서로 다른 정책 버전으로 생성한 여러 구간을 이어 붙인 Trajectory도 단일 Behaviour Policy에서 뽑은 샘플로 나타낼 수 있으므로, 이 경우에도 Decoupled Objective를 그대로 적용할 수 있다 ([[areal-async-rl]] Key Contributions).

---

## 적용 절차

1. **생성한 모든 토큰에 가중치 버전을 기록한다.** Sampler에서 생성 당시 버전을 태깅하고 토큰 ID 및 Log-Probability와 함께 저장한다.
2. **Batch (배치)마다 Staleness 통계 세 가지를 기록한다.** 토큰별 Staleness의 평균, 토큰별 최댓값 (slime처럼 가장 오래된 버전으로 계산), Trajectory당 버전 수 (verl의 `trajectory_spans`)를 남긴다.
3. **분해식의 항을 각각 기록한다.** Training Step마다 토큰 생성 시점의 평균 Sampler Lag, Rollout이 끝나고 그룹 전체가 끝날 때까지 걸린 평균 시간, Controller 대기열에서 보낸 평균 시간을 기록한다. 어느 구간이 긴지 보면 ch-04나 ch-05의 어떤 방법을 쓸지 판단할 수 있다.
4. **측정 단위를 명시한다.** 버전 단위와 스텝 단위를 서로 환산할 수 있도록 가중치 동기화 주기 k를 기록한다.
5. **어느 시점에 한도를 적용할지 정한다.** 긴 Agentic Rollout처럼 생성 후 버릴 때 비용이 크다면 작업을 접수할 때 제한한다 (AReaL). 상한을 반드시 지켜야 한다면 학습에 사용하기 직전에 넘치는 결과를 버린다 (open-instruct, verl `drop`, MAI-Thinking-1). 데이터가 부족하고 Learner가 기다려도 된다면 `wait`를 쓴다.
6. **상한이 2보다 크다면 Decoupled Objective 또는 Truncated IS (절단 중요도 샘플링)를 함께 적용한다.** AReaL Table 2를 참고해 상한은 유한하게 유지한다.
7. **토큰마다 생성에 사용한 버전의 Log-Probability로 중요도 비율을 계산한다.** 여러 버전이 섞인 Trajectory에는 토큰별로 저장한 값을 사용한다.
8. **학습 초기에 Fig. 3과 같은 그래프를 직접 그린다.** Staleness에 따른 평균 |Δ log-prob|을 표시한다. Staleness = 0에서의 절편은 동일 버전 엔진 불일치를 나타내며 (ch-07), 기울기는 가중치가 바뀔 때 스텝당 Log-Probability가 얼마나 달라지는지 추정하는 데 쓸 수 있다.

---

## 흔한 실수와 확인 방법

| 실수 | 관찰되는 징후 | 확인 방법 |
|---|---|---|
| 첫 토큰 생성 전의 큐 대기도 Staleness로 센다 | 잘못된 수치로 Timeout 또는 Admission을 조정한다 | Rocket 7쪽에 따르면 첫 토큰 전의 대기는 Staleness를 높이지 않는다. 첫 토큰을 샘플링할 때부터 센다 |
| 단위를 환산하지 않고 프레임워크의 Staleness를 비교한다 | 버전 단위를 쓰는 verl의 ‘Staleness 8’을 스텝 단위 시스템에 그대로 적용한다 | 가중치 버전에 동기화 주기 k를 곱한다(MAI-Thinking-1은 갱신 8회 = 40스텝) |
| Trajectory 하나의 Staleness를 토큰별 Staleness처럼 사용한다 | 평균은 작지만 초반 토큰의 Staleness가 크다 | 가장 지연이 큰 토큰과 버전 범위를 기록한다(slime `staleness/max`, verl `trajectory_staleness_worst`) |
| 여러 버전이 섞인 Trajectory의 Behaviour Log-Probability (행동 정책 로그 확률)를 현재 Sampler로 모두 다시 계산한다 | 초기 턴의 Importance Ratio (중요도 비율)가 틀린다 | 저장한 토큰별 Sampler의 Log-Probability와 버전별 재계산 값을 비교한다 |
| Fig. 3의 기울기를 Staleness가 학습에 미치는 인과 효과로 해석한다 | Staleness 제어에 너무 많이 또는 적게 투자한다 | Fig. 3은 서로 다른 과제 유형을 섞은 상관관계다. 통제 실험을 확인한다(AReaL Table 2) |
| 기본 PPO에서 η를 높인다 | 학습 손실은 정상인데 벤치마크 성능이 하락한다(AReaL η = 4의 23.3과 동기식 42.0) | Held-Out Accuracy (별도 평가 정확도)를 η별로 추적하고 Decoupled Objective (분리형 목적 함수)로 전환한다 |
| 보정할 수 있다고 Staleness를 무제한으로 허용한다 | 성능이 서서히 나빠진다(AReaL η = ∞의 36.9와 동기식 42.0) | 상한을 유한하게 유지하고 제외하거나 마스킹한 데이터의 비율을 기록한다 |

---

## 이해도 점검

1. Rocket에 따르면 Rollout의 첫 토큰이 생성되기 전에 대기한 시간은 Staleness에 포함되지 않는다. 정의를 사용해 그 이유를 설명하고, 같은 대기 시간이 Rollout Timeout (제한 시간)과 자원 점유에는 왜 여전히 중요한지 설명하라.
2. T − v = (s − v) + (T − s)를 유도하고 어떤 부분에 스텝 간격이 일정하다는 가정이 필요한지 설명하라. 학습 중 스텝 간격이 늘어나면 실제 시간을 사용한 식을 어떻게 해석해야 하는가?
3. Fig. 4에서 가장 느린 Rollout이 Step 104 가중치로 생성한 모든 토큰의 총 Staleness는 23이다. 토큰이 Step 104–107 중 어느 시점에 생성됐는지와 관계없이 값이 같은 이유와, 합이 같아도 두 항으로 나누면 어떤 점이 유용한지 설명하라.
4. Fig. 3은 Staleness = 0에서 토큰 확률이 정확히 일치하는 모습을 보여 준다. Bitwise Parity가 없는 시스템에서는 왜 이 결과가 그대로 성립하지 않는가? 그 시스템의 곡선에서 세로축 절편은 무엇을 나타내는가?
5. Fig. 3은 서로 다른 유형의 과제에서 얻은 Rollout을 합쳐 선형 적합한 결과다. 그 기울기를 ‘Learner Step당 Log-Probability 변화량’으로 해석할 때 생기는 Confound (교란 요인)를 설명하고, 이를 제거할 측정 방법을 설계하라.
6. AReaL에서 η = 4일 때 Decoupled Objective의 점수는 42.2이고 기본 PPO는 23.3이다. 두 목적 함수가 각각 어느 정책을 Trust Region의 중심에 두는지 비교하고, 그 차이가 분리형 목적 함수의 Staleness 허용 범위를 넓히는 이유를 설명하라.
7. 여러 버전이 섞인 Trajectory에서 토큰마다 해당 토큰을 생성한 버전의 Behaviour Log-Probability를 써야 하는 이유는 무엇인가? 한 버전으로 행동 정책 분포를 모두 다시 계산하면 어떤 값이 잘못되는가?

---

## 다른 장과의 연결

- **이전 장 ch-02** — 비동기 루프의 어느 구간에서 각 Staleness 항이 생기는지 설명한다.
- **다음 장 ch-04** — 우선순위, 실패한 Rollout 제거, 추론을 병목으로 유지하는 자원 배분, 배치 크기를 고정한 채 추론 용량을 늘릴 때 대기 시간 항에 생기는 변화를 다룬다.
- **ch-05** — Sampler Lag를 줄이는 Weight Transfer 방식을 다룬다.
- **ch-07** — Fig. 3의 세로축 절편을 0으로 만드는 Bitwise Parity를 설명한다.
- **ch-08** — Staleness의 둘째 항이 몇 시간에 달하는 Agentic Rollout을 다룬다.
- **ch-18** — 도메인별 알고리즘 선택 기준과 목적 함수마다 허용할 수 있는 Off-Policyness 범위를 살펴본다.
- **llm-training ch-40** — GRPO와 Decoupled Objective가 변형하는 Clipped Objective (클리핑을 적용한 목적 함수)를 설명한다.
- **llm-training ch-43** — Entropy (엔트로피)와 KL 제어를 다룬다. Staleness는 Importance Ratio를 통해 두 요소와 상호작용한다.
- **llm-training ch-54** — 비동기 RL에서의 Off-Policy 데이터 처리를 먼저 소개한다.

---

## 출처

- [[mai-rl-infrastructure]] — 정의 (5쪽), 분해식과 각 항의 정의 (6쪽), Fig. 3 (R² = 0.76), Fig. 4의 그룹 타임라인, 첫 토큰 생성 전 24분 대기 (7쪽).
- [[mai-thinking-1]] — Rocket v1의 Staleness 한도 (갱신 8회 = 40스텝), 바깥쪽 비율의 Clipping, Off-Policyness를 줄이기 위한 Learning Rate (학습률) 감소.
- [[areal-async-rl]] — η를 사용한 Admission 규칙, Decoupled Objective, Table 2에서 한도를 바꿔 가며 수행한 Staleness 실험, Fig. 5c의 처리량.
- [[areal-agent-pipelines]] — AReaL@bcef492의 `StalenessManager` 코드와 `mask_stale_tokens`.
- [[slime]] — slime@79aa41a의 Staleness 측정 코드와, Log-Probability 차이를 파라미터 버전 지연과 엔진 불일치로 나누는 분석.
- [[slime-agentic-and-mismatch-examples]] — 완전 비동기 학습에서의 Staleness 기록과 `--mask-offpolicy-in-partial-rollout`.
- [[open-instruct-rlvr-pipeline]] — open-instruct@f020e9a의 `result_is_stale` 판정과 ρ의 상한 적용.
- [[pipelinerl]] — 긴 시퀀스 안에서 토큰별로 다른 지연, ESS (유효 표본 크기), Importance Weight 상한 5.
- [[scalerl]] — 비교한 설정 중 최대 Off-Policyness k = 8의 결과가 가장 좋았다.
- [[truncated-importance-sampling]] — PPO Clipping 바깥에 적용하는 절단 중요도 비율.
- [[async-rollout]] — 대기열 크기를 제한하는 OpenRLHF 비동기 Trainer (학습 프로세스). 정책 버전을 기록하는 필드는 없다.

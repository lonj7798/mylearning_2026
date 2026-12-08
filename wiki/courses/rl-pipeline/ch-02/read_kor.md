<!-- chapter: ch-02
     track: rl-pipeline
     kind: content
     title: Async Loop (비동기 루프)의 구조 — Controller (제어기), Worker (워커), Sampler (샘플러), Learner (학습기)
     deps: [ch-01]
     sources: [[mai-rl-infrastructure]], [[mai-thinking-1]], [[slime]], [[verl-rollout]], [[areal-async-rl]], [[async-rollout]], [[olmo-3-rl-pipeline]], [[open-instruct-rlvr-pipeline]], [[pipelinerl]], [[slime-agentic-and-mismatch-examples]], [[areal-agent-pipelines]]
     figures: figures/async-loop_kor.html
-->

# 2장 — Async Loop (비동기 루프)의 구조: Controller, Worker, Sampler, Learner

> **핵심 개념.** Rocket은 GRPO Step (학습 단계) 하나를 여러 구성 요소로 나눠 동시에 실행한다. Controller (제어기)는 Curriculum (커리큘럼)에서 문제를 고르고 Batch (배치)를 구성한다. Problem Worker (문제 워커)는 GRPO Group (그룹) 하나를, Rollout Worker (롤아웃 워커)는 Trajectory (궤적) 하나와 그 Agent Loop (에이전트 루프)를 맡는다. Sampler (샘플러, Router와 SGLang으로 구성)는 토큰을 생성하고 Learner (학습기)는 Policy (정책)를 갱신한다 ([[mai-rl-infrastructure]] Fig. 1, 2–4쪽). 제어 메시지와 학습 데이터는 서로 다른 경로를 따른다. Trajectory의 Payload (실제 데이터)는 Rollout Store (롤아웃 저장소)에 넣고, 점수와 저장 위치를 가리키는 Reference (참조)는 Problem Worker에 돌려준다. Controller가 Learner에게 보내는 Batch에는 Segment Reference (학습 구간 참조)와 Advantage (어드밴티지)만 들어 있다. Learner는 저장소에서 해당 Token ID (토큰 ID)와 Sampling Log-probability (샘플링 로그 확률)를 가져온다 (3쪽). 모든 작업의 완료를 기다리는 Global Barrier (전역 동기화 지점)가 없으므로 길이가 크게 다른 Rollout을 동시에 처리해도 GPU의 유휴 시간을 줄일 수 있다. 대신 Staleness (정책 버전 지연)가 발생한다 (ch-03). 오픈 프레임워크는 같은 구성 요소를 다르게 배치한다. verl의 HYBRID 모드와 slime의 `--colocate`는 시간대를 나눠 같은 GPU를 쓰고 Step마다 가중치를 동기화한다. slime의 완전 비동기 Rollout, AReaL, PipelineRL과 open-instruct는 Rocket처럼 생성과 학습을 분리한다.
>
> **적용 지침.** Rocket의 유형별 중앙값 (Fig. 2에서 2~93분)처럼 한 Batch에 포함되는 Rollout의 길이가 10배 넘게 차이 난다면, 생성을 끝낸 뒤 학습하는 루프 대신 Disaggregated Generation (분리형 생성)을 사용하고 진행 중인 Rollout 풀을 유지한다. 같은 노드 4개에서 verl V1은 동기식으로 150 Step을 실행하는 데 22.79시간, 별도 비동기 Rollout을 사용했을 때는 14.10시간이 걸렸다 (verl@8357f1e `docs/advance/v1_async_trainer.md` L288–292). AReaL에서는 같은 AIME24 정확도에 도달하는 데 각각 41.0시간과 14.8시간이 걸렸다 ([[areal-async-rl]] Table 1). Judge가 여러 Rollout을 동시에 봐야 하는 경우(예: LLM을 이용한 Pairwise Comparison (쌍대 비교))에는 그룹을 모으는 Problem Worker에 Grader (채점기)를 둔다. 개별 Rollout만 보면 되는 채점기는 해당 Trajectory를 가진 Rollout Worker에 둔다. MAI-Thinking-1이 이 기준을 적용했다 ([[mai-thinking-1]] Sec. 3.6.3). Trajectory가 길다면 제어 경로로 Token Tensor (토큰 텐서)를 직접 보내는 대신 저장해 둔 Payload의 참조를 보낸다. Rocket의 Controller(3쪽)와 Ray Object Reference (Ray 객체 참조)를 사용하는 slime의 Trainer가 같은 원칙을 따른다 (slime@79aa41a `train.py` L51).

---

## 이 장을 읽는 이유

ch-03부터 ch-08까지는 Fig. 1의 각 구성 요소를 하나씩 살펴본다. Staleness는 Rollout이 어디서 대기하는지에 따라 달라지고, Weight Transfer (가중치 전송)를 시작하는 주체도 정해져 있다. Numerical Precision (수치 정밀도)과 Parity (수치 일치)는 Sampler와 Learner의 문제다. Agent가 사용하는 도구는 Rollout Worker가 호출한다. Fault Tolerance (장애 복구 능력)는 어느 구성 요소를 독립적으로 재시작할 수 있는지에 달려 있다. 각 장을 이해하려면 먼저 데이터가 전체 시스템을 어떻게 흐르는지 알아야 한다.

오픈 프레임워크에서는 비슷한 역할에 Rollout Manager, Data Buffer, Agent Loop, DataPreparationActor, Rollout Controller, Replay Buffer처럼 서로 다른 이름을 쓴다. 이 구성 요소를 Fig. 1에 대응시켜 놓으면 코드와 설정 옵션을 같은 기준으로 이해할 수 있다.

**대화형 그림.** [Async Loop (비동기 루프) 그림](figures/async-loop_kor.html)에서 Fig. 1의 메시지를 한 단계씩 따라갈 수 있다. 같은 GPU를 공유하는 동기식 루프도 비교할 수 있다. §1을 읽기 전에 그림을 열어 두면 좋다.

![Async Loop 단계별 흐름 — 인터랙티브 figure의 정적 스냅샷](images/async-loop_kor.png)

---

## §1 루프의 실행 순서

원문은 Fig. 1에서 구성 요소에 (1)부터 (6)까지 번호를 붙이고, 이들이 주고받는 메시지를 설명한다 (2–4쪽). 실행 순서는 다음과 같다.

1. **Controller (1)가 문제를 선택한다.** Curriculum에서 문제를 골라 Problem Worker에 보낸다. Fig. 1의 Controller 상자에는 ‘문제 선택’, ‘작업 승인’, ‘필터링 및 배치 구성’ 기능이 표시되어 있다. Controller는 CPU 풀에서 실행된다.
2. **Problem Worker (2)가 Rollout 요청을 보낸다.** Rollout Worker 풀에 요청 묶음을 보낸다. Problem Worker와 Rollout Worker는 각각 여러 요청을 동시에 처리한다 (2쪽).
3. **Rollout Worker (3)가 Agent Loop를 실행한다.** 각 Rollout Worker는 자신이 맡은 진행 중 Rollout의 상태를 추적한다 (3쪽).
4. **Sampler (4)에 모델 응답을 요청한다.** Agentic Task (에이전트형 과제)에서는 Agent Loop가 Sampler에 모델 응답을 요청한다. Fig. 1에서 Sampler는 CPU Router 뒤에 Prefill (입력 토큰 처리)과 Decode (응답 토큰 생성)를 수행하는 SGLang GPU 서버가 있는 구조다. Sampler로 들어가는 화살표에는 ‘Context (문맥) + 설정’, 돌아오는 화살표에는 ‘토큰, 로그 확률, 버전’이라고 적혀 있다.
5. **실행 환경 (5)을 대상으로 Tool Call (도구 호출)을 실행한다.** Agent Loop는 Tool Dispatcher (도구 호출 분배기)를 거쳐 작업 환경에 도구 호출을 보낸다. Agent는 SEE (Sandbox Execution Environment, 샌드박스 실행 환경)에서 명령을 실행하고, 검색 서비스를 조회하고, MCP 서버가 제공하는 도구를 호출할 수 있다. 도구의 실행 결과는 다음 모델 호출의 Context에 포함된다. Agent가 작업을 마치거나 설정된 한도에 도달할 때까지 루프가 반복된다 (3쪽).
6. **Rollout별로 채점한다.** 개별 Rollout을 맡은 Grader가 Trajectory를 평가하고, 필요한 경우 환경 상태도 확인한다 (3쪽).
7. **Payload를 저장하고 참조를 반환한다.** Rollout Worker (3)는 Trajectory Payload를 저장하고, 점수와 저장된 Rollout의 참조를 Problem Worker (2)에 돌려준다 (3쪽).
8. **그룹을 채점하고 Advantage를 계산한다.** Problem Worker는 문제 하나에 해당하는 Rollout을 모으고, 설정된 Group Grader (그룹 채점기)를 모든 Rollout에 함께 적용한다. 이어서 GRPO Group에 속한 각 Rollout의 Advantage를 계산한다 (3쪽).
9. **필터링하고 Batch를 구성한다.** Problem Worker가 결과를 Controller (1)에 돌려준다. Controller는 학습에 쓸 수 있는 데이터를 선별하고 Training Segment (학습 구간)를 묶어 Learner용 Batch를 구성한다 (3쪽).
10. **Learner (6)가 데이터를 가져온다.** Batch에는 Segment Reference와 Advantage가 담겨 있다. Learner (6)는 Rollout Store에서 해당 Token ID와 샘플링 로그 확률을 읽는다 (3쪽).
11. **Policy를 갱신하고 새 가중치를 배포한다.** Learner가 Policy를 갱신하며, Controller는 주기적으로 Weight Transfer를 시작해 Sampler에 최신 가중치를 전달한다 (4쪽).
12. **실행 상태를 감독한다.** Recovery Checkpoint (복구 체크포인트)는 Learner와 Controller의 상태를 모두 보존한다. 실행 관리 기능은 워커의 상태를 모니터링하고 장애 복구와 자원 할당을 조율한다 (4쪽).

![Rocket Fig. 1 — original](images/source/rocket-fig1.png)
*원본 figure: Microsoft AI, "RL infrastructure at Microsoft AI" (Rocket post), p. 3. 로컬 전용 파일 (저작권 때문에 commit하지 않음).*

Fig. 1에서 각 구성 요소가 배치되는 위치와 주고받는 데이터는 다음과 같다.

| 구성 요소 | 하드웨어 또는 실행 환경 | 유지하는 상태 또는 데이터 | 받는 데이터 | 보내는 데이터 또는 신호 |
|---|---|---|---|---|
| Controller (1) | CPU | Curriculum, 작업 승인 상태, 학습에 쓸 수 있는 결과 | 데이터 Mixture (혼합 구성)에서 뽑은 문제, 결과와 Advantage | 문제, Segment Reference와 Advantage, Weight Transfer 시작 신호 |
| Problem Worker (2) | CPU | 문제마다 GRPO Group 하나 | 문제 하나, 점수와 Rollout 참조 | Rollout 요청, 결과와 Advantage |
| Rollout Worker (3) | CPU | Trajectory별 Agent 상태 | Rollout 요청, 토큰, Observation (관측값) | Sampler 요청, Tool Action (도구 실행 명령), Payload, 점수와 참조 |
| Router + SGLang (4) | CPU Router, GPU 서버 | 가중치, KV Cache (키·값 캐시) | Context와 설정 | 토큰, 로그 확률, 버전 |
| 실행 환경 (5) | Sandbox (샌드박스), 외부 도구 서비스 | 도구 상태 | 실행 명령과 상태 확인 요청 | Observation |
| Rollout Store | 원문에 명시되지 않음 | 토큰, 로그 확률, 모델 턴 Payload | Rollout Worker가 보내는 Payload | Learner가 읽는 Payload |
| Learner (6) | GPU | Policy와 Optimizer State (옵티마이저 상태) | Segment Reference와 Advantage | 갱신한 가중치 |

원문에는 Rollout Store가 어느 하드웨어에서 실행되는지 명시되어 있지 않다. Fig. 1에서도 CPU 풀이나 GPU 풀에 배치되어 있지 않다.

---

## §2 GRPO Group을 관리하는 Problem Worker

GRPO Advantage를 계산하려면 그룹에 속한 모든 Rollout의 Reward (보상)가 필요하다. Rocket에서는 Problem Worker가 이 보상을 한곳에 모으므로, GRPO Group 하나마다 담당 Problem Worker가 정해져 있다.

MAI-Thinking-1은 Rocket v1에서 문제 하나를 처리하는 흐름을 다음과 같이 설명한다 ([[mai-thinking-1]] Sec. 3.6.2, 50–51쪽).

1. **Early-Exit Rollout (조기 종료 판정용 롤아웃).** Rollout Worker에 요청 16개를 보내고 필요에 따라 실패한 요청을 재시도한다. Pass Rate (통과율)가 설정한 구간에 들면 다음 단계로 넘어가고, 범위를 벗어나면 해당 문제의 처리를 중단한다.
2. **Full Rollout (전체 롤아웃).** 요청을 128개 더 보내고, 실패한 요청은 이 단계에서도 재시도한다. 통과율이 설정한 구간에 들면 다음 단계로 넘어가고, 범위를 벗어나면 중단한다.
3. **Postprocessing (후처리).** 정규화된 Advantage를 계산한다. 이때 긴 Rollout에 대한 Length Penalty (길이 패널티), GRPO Reward Normalization (보상 정규화), 기타 휴리스틱을 적용할 수 있다.

이에 해당하는 Hyperparameter (하이퍼파라미터)는 G = 128, G_early = 16, 조기 판정 범위 [0.05, 0.8], 전체 판정 범위 [0.1, 0.8]이다 (Sec. 3.1.5). Pass Rate Filter (통과율 필터)는 그룹 전체의 채점 결과가 필요하므로, Rollout을 모으는 곳에서 실행해야 한다.

Base 2 글에서 후속 장과 관련된 변화는 두 가지다. 첫째, 실패한 Rollout은 재시도하지 않고 버린다 (7쪽, ch-04). 둘째, Group Grader는 Problem Worker에서 그룹의 모든 Rollout을 함께 평가한다 (3쪽). MAI-Thinking-1은 개별 Rollout을 독립적으로 평가할 수 있으면 Rollout Worker에서 채점하고, LLM을 이용한 쌍대 비교처럼 여러 Rollout의 답을 동시에 보아야 하는 Grader는 Problem Worker에서 실행한다고 설명한다 (Sec. 3.6.3). Grader 설계는 ch-11에서 다룬다. 이 배치의 기준은 Data Dependency (데이터 의존성)다. 쌍대 비교 채점은 비교할 Rollout 두 개가 모두 준비되어야 가능하다.

**오픈 프레임워크에서의 대응 구조.** slime은 Rollout 함수에서 그룹을 모은다. Prompt (프롬프트)를 제출하고 `asyncio.FIRST_COMPLETED`로 먼저 완료되는 작업을 기다린다. 완료된 그룹마다 샘플이 `n_samples_per_prompt`개인지 확인한 뒤 Dynamic Filter (동적 필터)를 그룹 단위로 적용한다 (slime@79aa41a `slime/rollout/sglang_rollout.py` L530–571). verl V1의 Replay Buffer (리플레이 버퍼)는 같은 Prompt의 Rollout 그룹 하나를 버퍼에 다시 채우는 단위로 삼는다 (verl@8357f1e `docs/advance/v1_async_trainer.md` L82). 두 프레임워크 모두 그룹을 통째로 받아들이거나 필터링하거나 버린다.

---

## §3 Rollout Worker와 Sampler

### 3.1 Rollout Worker (롤아웃 워커)

MAI-Thinking-1에서 Rollout Worker는 첫 Prompt를 구성해 추론 서버에 보내고, 받은 응답을 파싱한다. 응답에 Tool Call이 있으면 실행하고 그 결과를 다음 요청에 담는다. 모델이 도구 호출을 멈추고 최종 답변을 출력하거나, 미리 설정한 단계 수나 실행 시간 한도를 넘을 때까지 이 과정을 반복한다 ([[mai-thinking-1]] Sec. 3.6.3, 51쪽).

워커 하나가 여러 Trajectory를 동시에 맡으므로 (2쪽), 워커의 상태는 진행 중인 Rollout 목록으로 볼 수 있다. 각 항목에는 지금까지의 대화, 응답을 기다리는 Tool Call, 지금까지 사용된 Sampler 버전이 담긴다. Software Engineering (소프트웨어 엔지니어링)의 턴 수 중앙값은 249이고 (Fig. 2), Fig. 4에서 가장 느린 Rollout은 784턴까지 간다. 따라서 워커가 쓰는 실제 시간의 대부분은 Sampler나 도구의 응답을 기다리는 데 든다. Rollout Worker를 CPU 풀에 두는 이유다.

### 3.2 Sampler (샘플러)

Sampler는 토큰, 로그 확률, 버전을 반환한다 (Fig. 1). 이 버전으로 토큰별 Staleness를 측정할 수 있다 (ch-03). Learner는 나중에 저장소에서 이 로그 확률을 읽어 Sampler의 토큰 확률을 자신의 확률과 비교한다.

Rocket v1은 추론 서빙 구조를 다음과 같이 설명한다 ([[mai-thinking-1]] Sec. 3.6.4, 51–52쪽).

- SGLang Router 뒤에 SGLang Worker를 둔다. Router는 Load Balancing (부하 분산), 트래픽 제어, Prefix Caching (공통 접두부 캐싱)을 담당한다.
- 단일 턴 작업에서는 긴 응답을 생성할 때 Sliding-Window Attention (슬라이딩 윈도 어텐션)의 범위를 벗어난 토큰을 캐시에서 완전히 제거할 수 있도록 Prefix Caching을 끈다. 다중 턴 작업에서는 운영 RL 실행의 Prefix Cache Hit Rate (접두부 캐시 적중률)가 97–98%에 이른다.
- Rollout Worker가 추론 서버에 보낸 요청이 처리 중 실패하면 다른 Replica (복제본)에 재시도한다. 개별 Replica의 장애는 추론 풀의 Throughput (처리량)을 떨어뜨리지만 해당 Rollout을 유실시키지는 않는다.

이 마지막 항목은 장애의 범위를 구분한다. Sampler에서 추론 요청 하나가 실패하면 해당 요청을 재시도하므로 Rollout은 계속된다. Base 2에서는 Rollout 자체가 실패하면 버린다 (ch-04).

**오픈 프레임워크에서의 대응 구조.** verl의 비동기 vLLM 서버는 Token-in/Token-out (토큰 단위 입출력) 방식이다. Prompt의 Token ID를 받아 생성된 Token ID, 토큰별 로그 확률, 선택적으로 라우팅된 MoE Expert (전문가)를 반환한다 ([[verl-rollout]] Key Contributions). `LLMServerClient`는 진행 중인 요청이 가장 적은 서버를 고르는 방식으로 부하를 분산하고 Sticky Session (세션 고정)도 사용한다. 같은 세션의 후속 턴을 같은 서버로 보내 Prefix Cache를 활용할 수 있다 ([[verl-rollout]] Findings). 다중 턴 Agent Loop는 `verl/experimental/agent_loop/`에 있다. slime의 코딩 에이전트 예제는 Agent CLI마다 HTTP Adapter (어댑터)를 두어 CLI의 모델 호출을 SGLang의 토큰 호출로 바꾸고 Trajectory를 기록한다 ([[slime-agentic-and-mismatch-examples]] Pipeline step 3). AReaL에서 Agent는 OpenAI 호환 클라이언트로 Policy를 호출할 수 있고, 시스템은 상호작용을 Loss Mask (손실 계산 마스크)와 함께 내보낸다 ([[areal-agent-pipelines]] Guideline). 모두 Rocket의 Rollout Worker처럼 Agent와 Inference Engine (추론 엔진) 사이에 기록 계층을 둔다.

---

## §4 Rollout Store와 참조만 전달하는 Batch

Rocket에서 Learner가 받는 Batch에는 Segment Reference와 Advantage가 담기며, 토큰 데이터는 Rollout Store에 저장되어 있다 (3쪽). Learner는 저장소에서 Token ID와 샘플링 로그 확률을 가져온다.

**원문은 이 구조를 택한 이유를 설명하지 않는다.** 원문에 기술된 구조에서 두 가지 결과를 도출할 수 있다.

1. **Controller의 부담이 작게 유지된다.** Controller는 CPU Actor (CPU에서 실행되는 액터)다 (Fig. 1). 모든 Trajectory의 토큰이 이 구성 요소를 통과하면 메모리 사용량과 네트워크 트래픽이 전체 생성 토큰 수에 비례해 늘어난다. 참조만 보내면 부하가 Segment 수에 비례한다.
2. **Learner가 Sampler에서 나온 데이터를 그대로 읽는다.** 저장된 값은 Sampler가 반환한 Token ID와 로그 확률이다. Learner가 텍스트를 다시 토큰화하는 과정이 없으며, Sampler 측의 로그 확률을 Loss (손실 함수)의 확률 비율이나 보정 항에 쓸 수 있다. verl의 Agent Loop 문서에는 최종 메시지에 Chat Template (채팅 템플릿)을 다시 적용한 결과 단일 턴에서도 PPO 학습이 수렴하지 않은 사례가 기록되어 있다 ([[verl-rollout]] Findings, verl `docs/advance/agent_loop.rst`).

이 두 가지는 공개된 설계에서 따라오는 결과다. 저자가 그 구조의 채택 이유로 밝힌 내용은 아니다.

**오픈 프레임워크에서의 대응 구조.** slime도 참조를 전달한다. Rollout Manager가 Ray Object Reference를 반환하면 Actor가 그 참조로 학습한다.

```python
# slime@79aa41a train.py L51, L67
rollout_data_ref = ray.get(rollout_manager.generate.remote(rollout_id))
...
ray.get(actor_model.async_train(rollout_id, rollout_data_ref))
```

verl V1의 비동기 Trainer는 비동기 Replay Buffer와 `TransferQueue`를 통해 샘플을 전달한다 (verl@8357f1e `docs/advance/v1_async_trainer.md` L10). AReaL의 Trainer는 Rollout Worker가 채운 Replay Buffer에서 읽는다 ([[areal-async-rl]] §4.1). open-instruct의 `DataPreparationActor`는 점수를 매기고 필터링한 뒤 Batch를 구성해 Learner에 넘긴다 ([[open-instruct-rlvr-pipeline]] Summary). 공통점은 CPU 측 구성 요소가 학습 대상을 결정하고, 텐서는 별도 경로로 전달된다는 것이다.

---

## §5 Training Segment (학습 구간)

Segment 하나는 모델 턴이 하나 이상 들어 있는 Training Example (학습 예제)이다 (3쪽). Trajectory 하나가 학습 예제 하나에 꼭 대응하는 것은 아니다. 예를 들어 249턴짜리 Software Engineering Rollout을 여러 Segment로 나눌 수 있다.

원문은 Segment를 어디서, 어떤 이유로 자르는지 설명하지 않는다. 오픈 프레임워크에는 구간을 나눌 때 고려해야 할 제약 두 가지가 나타난다.

- **Token Alignment (토큰 정렬).** AReaL의 Concat Exporter (이어 붙여 내보내는 모듈)는 Trajectory마다 Sequence (시퀀스) 하나를 만든다. 자식 턴의 Prompt가 부모 턴에서 샘플링한 토큰 접두부를 보존하지 않으면 두 턴을 합치지 않는다 ([[areal-agent-pipelines]] Guideline, AReaL@bcef492 `areal/experimental/openai/types.py` L190–232). 문맥 관리 단계에서 이전 턴을 다시 쓰는 등 접두부가 달라지면 턴을 별도의 학습 예제로 만들어야 한다.
- **Loss Mask (손실 계산 마스크).** verl의 `ToolAgentLoop`에서는 모델이 생성한 토큰의 response_mask 값이 1이고, 도구나 템플릿에서 온 토큰의 값은 0이다 ([[verl-rollout]] Core Insight). 각 Segment에는 자신이 포함하는 범위의 마스크도 함께 담겨야 한다.

slime의 완전 비동기 Rollout도 여러 Segment로 나눈 Agent Trajectory를 구분한다. 이 경우 Agent 실행이 실패하면 원래 입력으로 다시 시도한다. 종료된 Sandbox 세션은 토큰으로 복구할 수 없기 때문이다 (slime@79aa41a `slime/rollout/fully_async_rollout.py` L24–25). ch-08에서 다중 턴 Segment와 마스킹을 다시 살펴보고, llm-training ch-45b에서 마스킹 방식 자체를 설명한다.

---

## §6 오픈 프레임워크의 세 가지 배치 방식

Rocket의 구조는 두 기준으로 비교할 수 있다. 첫째는 Learner와 Sampler가 GPU를 공유하는지다. 둘째는 각 학습 Step이 현재 가중치로 정해진 Batch의 생성이 끝나기를 기다리는지다.

### 6.1 Colocated Synchronous (GPU 공유 동기식)

verl의 `HYBRID` 모드는 Rollout과 학습을 같은 프로세스에 두고 GPU를 공유한다. 가중치를 동기화하면서 실행 문맥을 전환하며, 용도는 On-Policy Training (현재 정책 기반 학습)이다 (verl@8357f1e `verl/workers/rollout/replica.py` L68–72, 전체 열거형은 ch-01). slime의 `--colocate`는 Rollout Engine (롤아웃 엔진)을 Actor가 쓰는 GPU에 배치하고, 기본적으로 양쪽 모두에 Offload (GPU 메모리에서 데이터 이동)를 적용한다 (slime@79aa41a `slime/utils/arguments.py` L2141–2154). 한 Step은 생성 → (Rollout Offload) → 학습 → 새 작업 승인 일시 중지 → 가중치 갱신 → 승인 재개 순서로 실행된다 (`train.py` L47–93).

slime 문서의 시간 모형에서 직렬 실행은 한 라운드에 `t_sync = t_R + t_T + t_W`가 걸린다. 세 항은 각각 Rollout과 보상 계산, 학습, 가중치 갱신에 걸리는 시간이다. 비동기 실행의 낙관적 하한은 `max(t_R, t_T) + t_W`다. 문서는 샘플 길이가 제각각이면 동기화 지점에서 기다리는 비용이 특히 크다고 설명한다 (slime@79aa41a `docs/en/advanced/rl-systems.md` L21–31). 이 식은 이론적 하한이며 실측한 성능 향상 폭을 뜻하지 않는다.

### 6.2 Disaggregated (분리형) 배치와 상한이 있는 비동기 실행

생성은 별도 GPU에서 실행되며, 학습보다 얼마나 앞서갈 수 있는지에 상한을 둔다. open-instruct의 데이터 준비 루프가 이 구조의 간단한 예다.

```python
# open-instruct@f020e9a open_instruct/data_loader.py L1412–1431
num_initial_prompts = self.config.async_steps * self.global_batch_size
logger.info(f"[DataPreparationActor] Pushing {num_initial_prompts} initial prompts to param_prompt_Q")
for _ in range(num_initial_prompts):
    add_prompt_to_generator(
        next(self.iter_dataloader),
        self.iter_dataloader._epoch,
        self.param_prompt_Q,
        self.generation_config,
        is_eval=False,
        base_env_config=self.base_env_config,
        ground_truth_overrides=self.ground_truth_overrides,
    )

while self.training_step < self.num_training_steps:
    generation_wait_start_time = time.perf_counter()
    while self.training_step - self._last_consumed_step > self.config.async_steps:
        logger.info(
            f"[DataPreparationActor] Step {self.training_step}: waiting for step {self._last_consumed_step + self.config.async_steps} to be consumed. Consider increasing training compute."
        )
        time.sleep(0.1)
```

큐에는 처음에 `async_steps × global_batch_size`개의 Prompt를 채운다. 생성이 학습보다 `async_steps`를 초과해 앞서면 데이터 생산을 멈춘다 (기본값 8, `data_loader.py` L415). 로그의 메시지 ‘Consider increasing training compute’(학습 연산 자원을 늘리는 것을 고려하라)는 Rocket이 Inference-Bound (추론이 병목인 상태)를 유지하라고 권하는 것과 같은 취지다 (ch-04). Olmo 3의 7B Think 실행은 `async_steps 1`을 썼고, 표의 나머지 열은 8을 썼다 ([[olmo-3-rl-pipeline]] Table 49).

AReaL은 새 작업을 승인할 때 Staleness 매개변수 η로 비동기 실행의 범위를 제한한다. η = 0이면 동기식이며, 기본값은 코딩에서 4, 수학에서 8이다 ([[areal-async-rl]] Technical Details 1–2). ch-03에 작업 승인 용량을 계산하는 코드가 나온다.

### 6.3 진행 중인 Rollout 풀을 계속 유지하는 완전 비동기 실행

slime의 완전 비동기 Rollout은 학습 Step이 끝나도 진행 중인 Trajectory 풀을 유지한다.

```python
# slime@79aa41a slime/rollout/fully_async_rollout.py L1–8, L20–29
"""Fully-async rollout for slime.

Decouples ``max_concurrent_tasks`` from ``rollout_batch_size``: a background
asyncio worker keeps a fixed pool of in-flight trajectories across rollout
boundaries, so the next training step doesn't have to wait for the slowest
in-flight sample to finish.

Use with ``--rollout-function-path slime.rollout.fully_async_rollout.generate_rollout_fully_async``.
...
Admission pause leaves in-flight tasks alive across training rounds. Agent
adapters with ``--partial-rollout`` continue interrupted model turns within
those tasks, retaining the live sandbox and CLI. A generator that does return
an ABORTED/PENDING result is requeued instead of sent to training. Flat samples
retain their partial response; segmented agent failures retry their original
inputs because their closed sandbox sessions cannot be restored from tokens.
Completed trajectories in the same group retain their results across retries.

``--dynamic-sampling-filter-path`` is honoured DAPO-style: rejected groups do
not count toward ``rollout_batch_size`` and are replaced from the warm queue.
"""
```

이 방식은 오픈 프레임워크 가운데 Rocket의 루프에 가장 가깝다. 풀에서 진행 중인 Trajectory를 관리하는 것은 Rocket이 진행 중 Rollout을 관리하는 것과 같다. 가중치를 갱신하는 동안 새 Rollout 승인을 멈추는 것은 Rocket의 Admission Control (작업 승인 제어)에 해당한다. 학습은 여전히 그룹이 끝날 때까지 기다려야 한다. PipelineRL은 한 단계 더 나아가 학습을 위해 생성을 멈추지 않는다. 생성 중인 Sequence를 버리지 않고 Decode Step (디코딩 단계) 사이에 새 가중치를 불러온다 ([[pipelinerl]] Core Insight, ch-05).

### 6.4 생성과 학습을 분리한 효과의 실측

| 시스템 | 실험 설정 | 동기식 | 비동기식 또는 분리형 | 정확도 또는 품질 | 출처 |
|---|---|---|---|---|---|
| verl V1 | Qwen3.5-35B-A3B, DAPO-Math-17k, 노드 4개, 150 Step | 22.79시간 (sync) | 14.72시간 (colocate_async), 14.10시간 (separate_async) | Step별 품질은 그래프로만 제시 | verl@8357f1e `docs/advance/v1_async_trainer.md` L280–292 |
| AReaL | 1.5B 수학 모델, 노드 16개, 250 Step | 41.0시간 | 14.8시간 | AIME24 42.0 대 42.2 | [[areal-async-rl]] Table 1 |
| AReaL | 7B 수학 모델, 노드 24개 | 57.7시간 | 25.4시간 | 63.0 대 63.1 | [[areal-async-rl]] Table 1 |
| PipelineRL | Qwen2.5-7B 수학 모델, GPU 128개 | 기존 방식, G = 32 | 진행 중 Rollout 유지 | 같은 Reward에 약 2배 빠르게 도달 | [[pipelinerl]] §5, Fig. 5 |
| Olmo 3 인프라 | 노드 2개로 고정한 벤치마크 | 881 tok/s (OLMo 2) | 2,949 tok/s (Continuous Batching (연속 배치 처리), 스레딩, 생성 중 가중치 갱신 적용) | 처리량만 측정 | [[olmo-3-rl-pipeline]] Table 23 |

![AReaL Table 1 — original](images/source/areal-async-rl-table1.png)
*원본 figure: Fu et al., AReaL (arXiv 2505.24298), p. 8. 로컬 전용 파일 (저작권 때문에 commit하지 않음).*

![PipelineRL Fig. 5 — original](images/source/pipelinerl-fig5.png)
*원본 figure: Piché et al., PipelineRL (arXiv 2509.19128), p. 7. 로컬 전용 파일 (저작권 때문에 commit하지 않음).*

이 수치는 최대 32K 토큰의 Rollout을 쓴 수학·코딩 RL 실험에서 나왔다. Rocket처럼 에이전트형 Rollout 중 유난히 긴 것들이 몇 시간씩 걸리는 실험은 포함되어 있지 않다. 시스템마다 성능 향상의 방향은 같았으나, 개선 폭은 Rollout 길이가 얼마나 고르지 않은지에 따라 달라진다. PipelineRL의 저자들은 생성 길이가 균일하면 얻는 이점이 작아진다고 설명한다 ([[pipelinerl]] Limitations).

**상관관계와 인과관계.** AReaL과 verl의 비교는 하드웨어와 데이터를 고정하고 설계 변수 하나를 바꾼 통제 실험이다. 설정마다 실행은 한 번씩이다. AReaL은 사용한 Seed (난수 시드) 수를 보고하지 않는다 ([[areal-async-rl]] Verification).

---

## §7 비동기 실행에도 남는 동기화 지점

비동기 루프에는 학습 Step 전체를 막는 Global Barrier가 없다. 다만 더 작은 범위의 동기화 지점 세 곳은 남는다. 각 지점에서 기다린 시간이 ch-03에서 다루는 Staleness의 요인이 된다.

| 동기화 지점 | Rocket | slime 완전 비동기 | AReaL | verl V1 separate_async |
|---|---|---|---|---|
| 그룹 완료 | Problem Worker가 모든 Rollout을 기다림 | 그룹이 완료되어야 하며, 필터에서 탈락한 그룹은 교체 | `n_samples`개로 구성된 그룹 | Prompt 그룹 하나가 버퍼 보충 단위 |
| Batch 구성 | Controller가 조건에 맞는 Segment를 묶음 | Rollout 함수가 `rollout_batch_size`개 그룹을 모음 | Trainer가 Prompt B개로 구성한 Batch를 기다림 | PPO Mini-batch (미니배치) 하나씩 처리 (문서 L39) |
| Weight Transfer | Controller가 주기적으로 시작, 전송에 15초 | 작업 승인 일시 중지 → 갱신 → 승인 재개 | 실행 중단 → KV Cache 폐기 → 재계산 | `parameter_sync_step` (기본값 4) |

GRPO를 쓰는 한 그룹이 끝날 때까지 기다리는 지점을 없앨 수 없다. 한 Rollout의 Advantage가 같은 그룹에 속한 다른 모든 Rollout에 의존하기 때문이다 (llm-training ch-40). 대기 시간은 줄일 수 있다. ch-04에서는 실패한 Rollout을 버리고 진행 중인 Rollout을 우선 처리하는 방법을 다룬다.

---

## 설계 절차

1. **자신의 Fig. 1을 그린다.** 문제 선택, 그룹 구성, Trajectory 상태 관리, 생성, 도구 실행, 개별 Rollout 채점, 그룹 채점, Advantage 계산, Batch 구성, Policy 갱신, Weight Transfer 시작을 각각 어느 구성 요소가 담당하는지 적는다.
2. **그룹마다 담당 구성 요소를 하나로 정한다.** Advantage를 계산하기 전에 한 곳에 그룹의 Reward를 모두 모아야 한다. Pass Rate Filter와 Group Grader도 여기에 둔다.
3. **Grader를 필요한 데이터가 있는 곳에 둔다.** 개별 Trajectory를 채점하는 Grader는 Rollout Worker에, 여러 Trajectory를 함께 채점하는 Group Grader는 Problem Worker에 둔다.
4. **Sampler 출력을 그대로 저장한다.** Sampler의 Token ID와 토큰별 로그 확률, 각 턴에서 사용한 가중치 버전을 기록한다. 학습용 토큰을 만들기 위해 생성 텍스트를 다시 토큰화하지 않는다.
5. **제어 경로와 데이터 경로를 분리한다.** Controller에는 Ray Object Reference나 저장소 키만 보낸다. Token Tensor는 저장소에서 Learner로 직접 보낸다.
6. **Rollout 길이의 편차에 따라 배치 방식을 고른다.** 길이가 비슷하면 같은 GPU를 공유하는 동기식 구성(verl `HYBRID`, slime `--colocate`)이 간단하고 엄밀한 On-Policy 학습을 유지한다. 길이 차이가 크면 별도의 GPU 풀을 사용하고 진행 중 Rollout 풀을 유지한다 (slime 완전 비동기, verl `separate_async`, AReaL).
7. **비동기 실행 범위에 상한을 둔다.** open-instruct의 `async_steps`, AReaL의 η, verl의 `max_off_policy_threshold`가 그 예다. 첫 실행부터 상한을 적용한 결과를 기록한다 (ch-03).
8. **Controller 상태를 Learner 상태와 함께 Checkpoint에 저장한다.** 복구된 Learner가 어느 작업이 대기 중인지 아는 Controller에 다시 연결할 수 있어야 한다 (Rocket 4쪽, ch-20).

---

## 흔한 실수와 확인 방법

| 실수 | 관찰할 수 있는 증상 | 확인 방법 |
|---|---|---|
| 최종 메시지에 Chat Template을 다시 적용해 학습 Sequence를 만듦 | θ = θ_old인데도 확률 비율이 1과 크게 다르며, 학습이 수렴하지 않음 | 저장한 Sampler Token ID와 재토큰화한 Token ID를 비교한다. verl에서 단일 턴조차 수렴하지 않은 사례가 보고되었다 ([[verl-rollout]]). |
| Pairwise Grader나 Group Grader를 Rollout Worker에서 실행함 | Grader가 같은 그룹의 다른 Rollout을 기다리며 멈추거나, 그룹 일부만 본 채 채점함 | 채점에 필요한 데이터를 기준으로 Grader를 배치한다 (Sec. 3.6.3). |
| Token Tensor를 CPU Controller에 전달함 | Rollout이 길어질수록 Controller의 메모리가 늘고, Controller가 처리량의 병목이 됨 | Controller의 RSS (실제 메모리 점유량)와 Batch당 메시지 크기를 측정하고 참조를 전달하는 방식으로 바꾼다. |
| 비동기 실행은 대기를 모두 없앤다고 가정함 | 먼저 끝난 Rollout이 같은 그룹의 늦은 Rollout을 계속 기다려 Staleness가 커짐 | 각 Rollout이 완료된 시점부터 그룹 전체가 완료될 때까지 걸린 시간을 기록한다 (Fig. 4의 7.6시간). |
| 턴별 버전 정보를 함께 저장하지 않음 | 토큰별 Staleness를 계산할 수 없고, 여러 버전으로 생성된 Trajectory를 보정할 수 없음 | 저장된 모든 턴에 Sampler의 가중치 버전이 있는지 확인한다 (Fig. 1의 ‘versions’, slime의 `weight_versions`). |
| 유난히 긴 에이전트형 Rollout이 있는 작업에 Colocated 모드를 씀 | 가장 느린 Trajectory가 Step 시간을 결정하며, 도구를 기다리는 동안 GPU가 쉼 | Step별 `timing_s/gen`과 학습 시간을 비교한다 (verl V1 지표, 문서 L243). |

---

## 이해 확인

1. Rocket의 Learner Batch는 토큰을 직접 담지 않고 참조와 Advantage를 담는다. 글은 이유를 설명하지 않는다. 구성 요소의 하드웨어 배치와 Fig. 2의 턴 수를 근거로 이유를 설명하고, 이 설계 때문에 계속 사용 가능한 상태로 유지해야 하는 구성 요소 하나를 들어 비용을 설명하라.
2. Pairwise LLM Grader를 Rollout Worker 대신 Problem Worker에서 실행해야 하는 이유는 무엇인가? Group Grader가 느리면 Staleness는 어떻게 달라지는가?
3. MAI-Thinking-1의 Problem Worker는 조기 요청 16개를 보낸 다음 요청 128개를 더 보낸다. Pass Rate에 따른 결정을 왜 그룹 담당자가 내려야 하는가? 각 Rollout Worker가 독립적으로 결정한다면 무엇이 잘못되는가?
4. open-instruct의 데이터 준비 루프는 생성이 앞서면 ‘Consider increasing training compute’를 로그에 남긴다. 이때 어느 구성 요소가 병목인가? Learner의 GPU를 추가하는 대신 `async_steps` 상한을 높이면 Staleness가 어떻게 변하는가?
5. slime은 분할된 Agent Rollout이 실패하면 원래 입력으로 재시도하고, 분할되지 않은 샘플은 이미 생성된 부분 응답에 이어 나머지를 생성한다. 토큰만으로 어떤 상태를 복원할 수 있는지에 근거해 이 차이를 설명하라.
6. §7의 모든 설계에 그룹 단위 동기화가 남는다. GRPO에서는 GPU 등의 배치 방식을 어떻게 바꾸어도 이 동기화를 없앨 수 없는 이유를 설명하라. 이를 없앨 수 있는 알고리즘 변경 하나와 그 비용을 들어라.
7. AReaL과 verl은 최대 32K 토큰의 수학·코딩 Rollout에서 성능 향상을 측정했다. Rocket처럼 여러 에이전트형 과제가 섞인 데이터에서 개선 폭이 더 클 수 있는 이유와 더 작을 수 있는 이유를 각각 하나씩 들어라.

---

## 관련 장

- **이전 장 ch-01**에서 어떤 학습 방식에 이 루프가 필요한지 설명한다.
- **다음 장 ch-03**에서 이 루프의 토큰별 Staleness를 측정하는 방법을 설명한다.
- **ch-04**에서 §7의 대기 요인을 줄이는 세 가지 조치(우선순위, 실패한 Rollout 제외, 추론을 병목으로 유지하는 자원 배분)를 다룬다.
- **ch-05**에서 Controller가 시작하는 Weight Transfer를 설명한다.
- **ch-08**에서 Rollout Worker가 실행하는 Agent Loop, Tool Dispatcher, Grader를 설명한다.
- **ch-11**에서 Grader 설계를 살펴본다. 이 장에서는 Grader의 실행 위치를 정했다.
- **ch-20**에서 Learner 복구 후 실행 중인 Controller에 다시 연결하는 과정을 설명한다.
- **llm-training ch-40**에서 GRPO가 그룹의 Advantage를 계산하는 이유와 방식을 설명한다.
- **llm-training ch-45b**에서 다중 턴 Segment의 Response Mask (응답 마스크)와 Observation Masking (관측값 마스킹)을 다룬다.
- **llm-training ch-54**에서 비동기 Rollout 시스템을 개괄하고, **ch-55**에서 verl 내부 구조를 설명한다.
- **llm-training ch-16**에서 Controller의 Curriculum이 문제를 추출하는 Prompt 분포를 설명한다.

---

## 출처

- Fig. 1의 구성 요소와 번호를 붙인 실행 흐름(2–4쪽), Fig. 2의 소요 시간. [[mai-rl-infrastructure]]
- Rocket v1 Controller, Problem Worker(요청 16 + 128개와 재시도), Rollout Worker와 Grader의 배치, Router와 추론 구조(Sec. 3.6.1–3.6.4). [[mai-thinking-1]]
- 학습 루프, GPU 공유 설정의 기본 동작, 비동기 실행 시간 모형. 인용 코드는 slime@79aa41a. [[slime]]
- 완전 비동기 Rollout, Trajectory를 기록하는 Agent Adapter. [[slime-agentic-and-mismatch-examples]]
- Rollout 모드, 토큰 단위 입출력 서버, Agent Loop 마스크. V1 비동기 벤치마크는 verl@8357f1e 문서를 따름. [[verl-rollout]]
- 작업 승인 시 비동기 실행 범위를 제한하는 방식, 41.0시간과 14.8시간의 비교. [[areal-async-rl]]
- Concat Exporter와 접두부 보존 규칙. [[areal-agent-pipelines]]
- `DataPreparationActor`와 `async_steps` 상한. 인용 코드는 open-instruct@f020e9a. [[open-instruct-rlvr-pipeline]]
- 실행별 비동기 설정(Table 49), 인프라 처리량(Table 23). [[olmo-3-rl-pipeline]]
- 생성 중 Weight Transfer. 생성 길이가 균일할 때 개선 폭이 작아진다는 설명. [[pipelinerl]]
- 비교 대상인 OpenRLHF의 큐로 비동기 실행 범위를 제한하는 Trainer. [[async-rollout]]

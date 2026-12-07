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

## Q9. `controller`와 `curriculum`은 무엇이고, `controller`는 어떻게 문제를 고르는가? (2026-11-25, 2026-12-07)
**Kernel:** `curriculum`은 출제할 문제 풀과 도메인 혼합 분포(data mixture)이고, `controller`는 CPU에서 `curriculum`으로부터 문제를 골라 `problem worker`로 보내고 완료된 결과를 선별·배치 패킹(payload 대신 segment reference + advantage 전달)하며 가중치 전송을 트리거한다(read.md L12, L32–49). 문제 선택은 `mixture weights`(런타임 변경 가능)와 `admission state`에 따르지만, 도메인 내부에서 특정 문제를 고르는 세부 알고리즘은 Rocket 글에 명시되지 않았다(뽑힌 뒤 `problem worker`에서 early-exit pass-rate 필터로 걸러짐, L67–71; [[ch-17]] §4).

## Q10. Pass rate가 낮아서 abort(탈락)된 문제는 나중에 다시 푸는가? (2026-12-07)
**Kernel:** 당장 그 배치에서는 학습에 쓰지 않고 버린다(abort/drop). Early-exit(16개 중 `[0.05, 0.8]` 밖)나 full group(128개 중 `[0.1, 0.8]` 밖)에 걸리면 GRPO advantage가 0에 가까워 신호가 없으므로, 추론 자원을 더 쓰지 않고 중단한 뒤 다른 문제로 배치를 채운다(read.md L67–71, DAPO/slime L205–206). Abort된 문제를 영구 제외하는지 다음 epoch·순환에서 다시 뽑는지는 MAI 보고서에 명시되지 않았다. 다만 다른 레시피에서는 모델 성장에 맞춰 stage 사이에 pass rate로 데이터를 다시 필터링·재가중치 부여하는 패턴(MiniMax-M1 run 2, [[ch-17]] L130)이 보고된다.

## Q11. Curriculum에 들어가는 문제 풀(pool)은 어디서 확보하나? (2026-12-07)
**Kernel:** 도메인별로 기존 아카이브, 실제 리포지토리, 벤더/크라우드 소싱, 합성(synthetic) 생성기에서 모은 뒤 엄격한 검증·정제 필터를 거친다([[ch-09]], [[mai-thinking-1]] Sec. 3.2–3.4). 예: STEM(교과서·논문·경시대회·포럼 → 객관식/증명 재작성 및 정답 합의 필터), 코딩(벤더 문제 + 테스트 케이스), SWE(공개 GitHub PR/이슈 빌드 + F2P 테스트 + SWE-Smith류 합성), 도구·IF(인간 큐레이션 + 합성 환경·제약 taxonomy + 레드팀). 수집 후 오염 제거, 정답 검증, 형식 정규화, 초기 pass-rate 측정을 거쳐 학습 풀에 편입한다([[ch-09]]).

## Q12. `problem worker`, `rollout worker`, `sampler`의 차이와 주요 특징은? (2026-12-07)
**Kernel:** 세 컴포넌트는 계층과 하드웨어가 다르다(read.md L12, L47–55, §2–3). (1) **Problem worker (CPU):** **GRPO 그룹 1개** 소유. Rollout 요청 묶음을 뿌리고 결과를 모아 pass-rate 필터, 그룹 채점(pairwise 등), advantage 계산을 수행한다. (2) **Rollout worker (CPU):** **단일 trajectory 1개** 소유. Sampler 호출과 외부 도구/샌드박스 실행을 번갈아 돌리는 멀티턴 에이전트 루프, 개별 채점, rollout store 저장(참조키만 상위 반환)을 담당한다. (3) **Sampler (CPU router + GPU SGLang):** **토큰 생성과 가중치/KV 캐시** 소유. 에이전트 루프나 GRPO 그룹은 모른 채 `Context + settings`를 받아 `Tokens / logprobs / weight versions`를 반환하며(멀티턴 prefix cache 97–98%), 개별 추론 실패 시 다른 replica로 재시도한다.

## Q13. 문제 1개당 problem worker 1개, rollout 여러 개당 rollout worker 여러 개를 할당(allocate)하는 구조인가? (2026-12-07)
**Kernel:** 작업 요청 흐름은 맞지만 프로세스를 1:1로 전용 할당하는 것은 아니다. Controller는 문제 1개를 `problem worker` 하나에 배정해 그룹 owner로 삼고, 그 `problem worker`는 `rollout worker pool`에 G개의 rollout 요청을 분산해 결과를 모은다. 다만 이미 떠 있는 워커 풀 위에서 **한 `problem worker`가 여러 문제를, 한 `rollout worker`가 여러 trajectory를 동시에(concurrently)** 처리한다(read.md L33, L85; Q2–Q3 참조).

## Q14. `read_kor.md` L75의 `"One prompt 그룹"을 치료합니다`는 무슨 뜻인가? (2026-12-07)
**Kernel:** 원문 `verl V1's replay buffer treats "one prompt group" as the refill unit`([read.md](file:///Users/jaewon/mylearning_2026/wiki/courses/rl-pipeline/ch-02/read.md#L75))에서 `treat A as B`(A를 B로 취급하다)를 "치료하다"로 오역한 것이다. 실제 뜻은 replay buffer를 새로 채울(refill) 때 개별 rollout 단위가 아니라 **프롬프트 1개의 GRPO 그룹 전체를 최소 보충·수락·필터·폐기 단위로 취급한다**는 의미다.

## Q15. Eval도 rollout worker가 수행하는가? (2026-12-07)
**Kernel:** 두 의미를 구분해야 한다. (1) **개별 rollout 채점(grading):** Rocket에서 단일 trajectory와 환경 상태를 채점하는 per-rollout grader는 **rollout worker**가 수행한다(read.md L37, L73; [[ch-08]] §3). (2) **벤치마크 검증(held-out eval):** Rocket 문서에는 온라인 루프 안에서 eval을 돌리는지 별도 잡으로 빼는지 명시되어 있지 않다. 반면 오픈 프레임워크인 `slime`은 `rollout_manager.eval`이 `evaluation=True`로 **같은 rollout 경로와 추론 엔진(SGLang)을 공유해** 주기적으로 eval을 실행하고(`slime/train.py` L90–99, `slime/ray/rollout.py` L392–403), `open-instruct`도 같은 생성기에 `is_eval` 플래그로 구분해 태운다(read.md L164).

## Q16. Sampler가 반환·저장하는 `log-probs`는 전체 vocab 분포인가, 아니면 top-20인가? (2026-12-07)
**Kernel:** 둘 다 아니다. **실제로 샘플링(생성)된 토큰 $y_t$ 단 1개에 대한 스칼라 로그 확률 $\log q_{v(t)}(y_t \mid h_t)$**만 토큰마다 1개씩 저장한다([[ch-03]] L285, [[ch-10]] L213). PPO/GRPO의 importance ratio($\pi_\theta / q$)나 sampler–learner 격차 비교에는 실제로 뽑힌 토큰의 확률만 필요하고, 전체 vocab이나 top-20을 저장하면 메모리·전송 비용이 폭증하기 때문이다. (예외: `top-p < 1` 샘플링을 쓸 경우 MAI-Thinking-1처럼 `top-p mask`를 별도로 저장해 learner에 전달하기도 한다, [[ch-10]] §2, §9.)

## Q9. controller가 problem을 고르는 problem bank(curriculum)는 어떻게 확보하는가? (2026-12-07)
**Kernel:** ch-02와 Rocket post는 다루지 않는다. controller가 "selects a problem from the curriculum"(L32)하고 mixture에서 problem을 받는다(L49)는 것까지만 나온다. 확보 방법은 ch-09 §2(sourcing), §3(reference answer), §8(pass-rate difficulty)에 있다. 출처 유형: 기존 dataset(NuminaMath 859K → Big-Math 251K), web/forum 재가공(General-Reasoner ~5M → ~230K), 문서 파이프라인(MAI-Thinking-1 STEM Mix: OCR → QA pairing → curation → 4-tier difficulty scoring, >5M samples, [[mai-thinking-1]] Sec. 3.2.1), vendor/targeted(competitive programming 160k), procedural generator. 공통으로 verifiability, 중복/contamination, difficulty filter를 거친다. sales 적용: ch-09 §10.

## Q10. GRPO advantage의 "부호"란? 실패 rollout을 지우면 무엇을 잃는가? (2026-12-07)
**Kernel:** A_i > 0이면 그 rollout token의 확률을 올리고, A_i < 0이면 내린다. 예: G = 4, banned-word reward (1, 1, 1, 0). mean 0.75, std ≈ 0.433. 깨끗한 통화 A = +0.58, banned 통화 A = −1.73. banned 통화를 지우면 (1, 1, 1)만 남는다. std = 0이므로 A = 0이 되고, negative 신호뿐 아니라 positive 신호도 사라진다. 이것이 Rocket의 "drop failed rollouts"가 감수하는 baseline 편향 비용과 같은 구조다(ch-04).

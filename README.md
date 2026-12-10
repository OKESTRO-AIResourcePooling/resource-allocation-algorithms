# resource-allocation-algorithms

AI반도체(GPU·NPU) 클러스터에서 작업을 노드에 나누어 주는 **자원할당 알고리즘 3종**입니다.
활용률 최대화(가중 스코어링), MILP 기반 배치 최적화, 우선순위 기반 선점을 실행 환경과 분리된 파이썬 라이브러리로 구현하고, 알고리즘마다 의사코드를 함께 둡니다.

[![CI](https://github.com/OKESTRO-AIResourcePooling/resource-allocation-algorithms/actions/workflows/ci.yml/badge.svg)](https://github.com/OKESTRO-AIResourcePooling/resource-allocation-algorithms/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-LGPL--3.0-blue.svg)](COPYING.LESSER)
![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)

## 과제에서의 자리

「AI반도체 컴퓨팅 자원분해 및 자원풀링 기술 개발」 과제에서 자원 풀의 AI반도체를 작업에 나누어 주는 할당 결정 부분입니다.
과제 성능지표 「자원할당 알고리즘 종류」(2단계 3종 이상)에 해당하는 세 알고리즘의 계산 부분만 떼어 낸 것으로,
Kubernetes 같은 제어 평면이나 시뮬레이터, 다른 스케줄러에 붙여 쓸 수 있도록 입력(노드·작업)과 출력(배치·선점·대기)만 정해 두었습니다.

이 저장소는 과제 컨소시엄(주관 오케스트로 AGI와 참여기관)의 공동 연구개발 성과물입니다. 참여기관과 역할은 [조직 소개](https://github.com/OKESTRO-AIResourcePooling)에 정리되어 있습니다.

## 알고리즘 한눈에 보기

| 키 | 알고리즘 | 할당 방식 | 알맞은 곳 |
|---|---|---|---|
| `util` | 활용률 최대화 (가중 스코어링) | 작업을 제출 순서대로 하나씩, 놓은 뒤 사용률 점수가 가장 높은 노드에 놓는다 | 자원 조각화를 줄이고 빈 노드를 남길 때 |
| `milp` | MILP 기반 배치 최적화 | 작업 묶음 전체를 한 번에 푼다. 가장 바쁜 노드의 AI반도체 1개당 부하 + 통신 비용을 최소화 | 함께 도는 작업 묶음(분산 학습 등)을 고르게 나눌 때 |
| `priority` | 우선순위 기반 선점 | 우선순위가 높은 작업부터 여유가 가장 많은 노드에 놓고, 자리가 없으면 낮은 우선순위 작업을 선점 | 긴급 작업이 자원을 먼저 받아야 할 때 |

세 알고리즘 모두 같은 배치 가능 조건을 씁니다: 노드 준비 상태, 노드 선택자, 요청한 AI반도체 종류의 유무, 장치 1개의 메모리, 남은 CPU·메모리·AI반도체 수.
전체 의사코드와 MILP 모델의 정식 표현은 **[docs/pseudocode.md](docs/pseudocode.md)** 에 있습니다.

## 1. 활용률 최대화 (가중 스코어링)

배치할 수 있는 노드마다 "이 작업을 놓은 뒤의 사용률"을 가중합으로 점수화하고, 점수가 가장 높은(가장 꽉 차는) 노드에 놓습니다.
이미 쓰이는 노드부터 채우므로 빈 노드가 남고, 큰 작업이 들어올 자리가 생깁니다.

```text
점수(n, j) = 100 × (0.6 × AI반도체 사용률 + 0.2 × CPU 사용률 + 0.2 × 메모리 사용률)   ▷ j를 n에 놓은 뒤, 가중치는 바꿀 수 있다

for j in 대기 작업 (제출 순서) do
    C ← j를 놓을 수 있는 노드들
    if C = ∅ then j를 대기로 두고 노드별 사유를 남긴다 ; continue
    n* ← argmax_{n ∈ C} 점수(n, j)                 ▷ 같으면 이름이 앞선 노드
    j를 n*에 놓고 여유 자원을 줄인다
```

## 2. MILP 기반 배치 최적화

대기 작업 묶음 전체를 한 번에 봅니다. 작업 j를 노드 n에 놓으면 1인 변수 x[j][n]으로 아래 모델을 풉니다.

```text
최소화   L + β · Σ(통신 그룹이 같은 두 작업이 다른 노드에 놓이면 통신 비용) + M · (놓지 못한 작업 수)
제약     작업마다 노드 하나 이하                    Σn x[j][n] ≤ 1
         노드 자원 용량                             Σj 요청[j][r] · x[j][n] ≤ 여유[n][r]     (CPU, 메모리, AI반도체 수)
         배치 조건                                  노드 선택자·AI반도체 종류·장치 메모리를 못 맞추는 (j, n)은 x[j][n] = 0
         L ≥ (기존 부하[n] + Σj 크기[j] · x[j][n]) / AI반도체 수[n]
```

M은 (최대 부하 + 통신 비용)이 가질 수 있는 가장 큰 값보다 크게 잡아, 놓을 수 있는 작업은 반드시 놓게 합니다.
솔버는 Google OR-Tools(SCIP, 없으면 CBC)를 쓰고, OR-Tools가 설치되어 있지 않으면 같은 모델을 내장 분기한정법으로 풉니다.

```text
procedure MILP-ALLOCATE(노드, 대기 작업, β)
    모델 ← 배치 가능 표 F, 여유 자원, 기존 부하, 통신 쌍, β, M
    x ← OR-Tools로 최적해까지 풀기 (없으면 BRANCH-AND-BOUND)
    if 동점 해 정리 함수 h가 등록되어 있다 then          ▷ 확장 지점
        x' ← h(모델, x) ; 제약을 지키고 목적값이 같으면 x ← x'
    x[j] = 없음인 작업은 대기, 나머지는 x[j] 노드에 놓는다

procedure BRANCH-AND-BOUND
    작업을 차례로 각 노드 또는 "놓지 않음"에 배정한다
    하한 = 지금까지의 최대 부하 + M · 놓지 않은 수 ≥ 지금까지 찾은 최적값 이면 그 가지를 버린다
```

최적해가 여러 개일 때 그 가운데 하나를 고르는 함수는 `milp.set_tie_break()`로 넘길 수 있습니다(확장 지점).
기본값은 없으며, 이때는 솔버가 준 최적해를 그대로 씁니다. 이후 버전에서 공개할 예정인 기능이 이 자리에 들어갑니다.

## 3. 우선순위 기반 선점

우선순위가 높은 작업부터 놓습니다. 빈 자원이 있으면 가장 여유 있는 노드에 놓고, 없으면 그 작업보다 우선순위가 낮은 실행 중 작업을 내보낸 뒤 그 자리에 놓습니다.

```text
for j in 대기 작업 (우선순위 내림차순, 같으면 제출 순서) do
    C ← 지금 여유 자원으로 j를 놓을 수 있는 노드들
    if C ≠ ∅ then
        j를 놓은 뒤 (AI반도체 사용률, CPU·메모리 평균 사용률, 이름)이 가장 작은 노드에 놓는다 ; continue
    for n in 정적 조건을 만족하는 노드 do
        V(n) ← n에서 우선순위가 j보다 낮은 작업을 (우선순위 오름차순, 나중에 제출된 것부터) 모자란 자원이 채워질 때까지 고른다
               ▷ 모자란 자원을 쓰지 않는 작업은 건너뛴다, 채우지 못하면 V(n) = 없음
    n* ← (V의 최고 우선순위, |V|, 이름)이 가장 작은 노드
    if n* 없음 then j는 대기 ; else V(n*)를 내보내고(선점) j를 n*에 놓는다
```

같은 우선순위나 더 높은 우선순위의 작업, 선점 불가로 표시한 작업(`preemptible=False`)은 내보내지 않습니다.

## 사용법

```bash
pip install -e .             # 표준 라이브러리만 씁니다
pip install -e ".[milp]"     # MILP를 OR-Tools로 풀 때
```

```python
from okestro_allocation import Accelerator, Job, Node, allocate

nodes = [
    Node("gpu-a", cpu=64, memory=512, accelerators=[Accelerator("nvidia.com/gpu", 8, "GPU", memory_gib=80)]),
    Node("npu-a", cpu=32, memory=256, accelerators=[Accelerator("rebellions.ai/ATOM", 4, "NPU", memory_gib=16)]),
]
jobs = [
    Job("train", {"cpu": 8, "memory": 64, "nvidia.com/gpu": 2}, priority=300, size=4, gpu_memory_gib=40, comm_group="llm"),
    Job("infer", {"cpu": 4, "memory": 16, "rebellions.ai/ATOM": 1}, priority=200),
]
out = allocate("milp", nodes, jobs, config={"milp": {"commWeight": 1.0}})
print(out.to_dict())        # placements / preemptions / pending / meta (솔버, 최대 부하, 통신 비용, 풀이 시간)
```

명령줄에서는 [examples/cluster.json](examples/cluster.json) 형식의 파일을 넣으면 세 알고리즘 결과를 나란히 보여 줍니다.
같은 입력에서도 알고리즘마다 결정이 달라지는 것을 볼 수 있습니다.

```bash
python -m okestro_allocation examples/cluster.json                       # 세 알고리즘
python -m okestro_allocation examples/cluster.json -a priority --json    # 한 알고리즘, JSON 출력
```

```text
[util] 활용률 최대화 (가중 스코어링)
  llm-train-0      -> gpu-a      최고 점수 노드  (점수 60.00)
  llm-train-1      -> gpu-a      최고 점수 노드  (점수 80.00)
  vision-ft        -> gpu-b      최고 점수 노드  (점수 33.75)
  npu-infer        -> npu-a      최고 점수 노드  (점수 56.25)
  urgent-eval      대기: 배치할 수 있는 노드 없음 (gpu-a: nvidia.com/gpu 부족; gpu-b: GPU 메모리 부족(24GiB < 40GiB); npu-a: nvidia.com/gpu 없음)

[priority] 우선순위 기반 선점
  urgent-eval      -> gpu-a      여유 자원이 가장 많은 노드
  llm-train-0      -> gpu-a      낮은 우선순위 작업 선점  (선점 batch-old(우선순위 100))
  llm-train-1      -> gpu-a      여유 자원이 가장 많은 노드
  vision-ft        -> gpu-b      여유 자원이 가장 많은 노드
  npu-infer        -> npu-a      여유 자원이 가장 많은 노드
  batch-old        선점됨 (llm-train-0, 우선순위 100 < 300)
```

작업 항목: `name`, `requests`(자원 이름 → 요청량), `priority`, `size`(부하 크기), `gpu_memory_gib`(장치 1개에 필요한 메모리),
`comm_group`·`comm_cost`(통신 그룹과 비용), `order`(제출 순서), `node_selector`, `preemptible`, 그리고 실행 중 작업이면 `node`.
자원 수량의 단위는 쓰는 쪽이 정합니다(예제는 CPU 코어 수, 메모리 GiB, AI반도체 개수).

## 모듈

| 모듈 | 내용 |
|---|---|
| `okestro_allocation/model.py` | 노드·AI반도체·작업, 여유 자원을 갱신하는 작업용 상태(`ClusterState`), 결과(`Allocation`) |
| `okestro_allocation/algorithms/util.py` | 활용률 최대화 (가중 스코어링) |
| `okestro_allocation/algorithms/milp.py` | MILP 모델 구성, OR-Tools 풀이, 내장 분기한정법, 동점 해 정리 확장 지점 |
| `okestro_allocation/algorithms/priority.py` | 우선순위 기반 선점 (선점 대상 고르기 포함) |
| `okestro_allocation/algorithms/__init__.py` | 알고리즘 등록부 |
| `okestro_allocation/io.py`, `__main__.py` | JSON 입력 읽기, 명령줄 |
| `docs/pseudocode.md` | 세 알고리즘의 의사코드와 MILP 모델 |

Kubernetes 다중 스케줄러로 붙여 쓰는 구현은 [placement-optimizer](https://github.com/OKESTRO-AIResourcePooling/placement-optimizer)에 있습니다.

## 테스트

```bash
pip install -e ".[dev]"      # OR-Tools까지 확인하려면 ".[dev,milp]"
python -m pytest -q
```

배치 가능 조건, 알고리즘별 규칙(점수 계산, 대기열 순서, 통신 그룹, 장치 메모리, 선점 대상 순서, 선점 불가 작업)을 확인합니다.
MILP는 작은 무작위 문제 40개에서 내장 분기한정법의 목적값이 전수 탐색의 최솟값과 같은지, OR-Tools가 있으면 두 솔버의 목적값이 같은지 확인합니다.

## 라이선스

[GNU LGPL v3.0 이상](COPYING.LESSER) (GPL v3.0 본문은 [COPYING](COPYING)).
과제의 공개 방침은 LGPL-3.0을 바탕으로 하고, 네트워크 서비스로 쓰는 구성 요소의 조건은 AGPL-3.0으로 보완하는 것입니다.
이 저장소에는 네트워크 서비스로 동작하는 구성 요소가 없어 모든 파일에 LGPL-3.0-or-later를 적용합니다. 유료 서비스로 활용하려면 별도로 협의해 주세요.

## 사사

이 소프트웨어는 2025년도 정부(과학기술정보통신부)의 재원으로 정보통신기획평가원의 지원을 받아 수행된 연구의 결과물입니다.
(RS-2025-02220502, AI반도체 컴퓨팅 자원분해 및 자원풀링 기술 개발)

---

**English.** Three resource allocation algorithms for AI accelerator (GPU/NPU) clusters, developed in a Korean national R&D project on AI semiconductor resource disaggregation and pooling (IITP, RS-2025-02220502), as a joint result of the project consortium led by OKESTRO AGI.
The algorithms are a standard-library Python package independent of any control plane: (1) weighted utilization scoring that places each job on the node with the highest post-placement accelerator/CPU/memory utilization; (2) a MILP placement model that minimizes the per-accelerator load of the busiest node plus weighted communication cost under CPU, memory, accelerator-count and device-memory constraints, solved with OR-Tools or a built-in branch and bound; and (3) priority-based preemption that evicts the lowest-priority, most recently submitted jobs only when no free capacity exists.
Pseudocode for all three is in [docs/pseudocode.md](docs/pseudocode.md).

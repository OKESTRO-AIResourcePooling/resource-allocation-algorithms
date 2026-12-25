# resource-allocation-algorithms

AI반도체(GPU·NPU) 클러스터의 작업 배치를 위한 **자원할당 알고리즘 3종**의 구현체이다.
활용률 최대화(가중 스코어링), MILP 기반 배치 최적화, 우선순위 기반 선점 알고리즘을 실행 환경과 독립된 Python 라이브러리로 구현하였으며, 알고리즘별 의사코드를 함께 제공한다.

[![CI](https://github.com/OKESTRO-AIResourcePooling/resource-allocation-algorithms/actions/workflows/ci.yml/badge.svg)](https://github.com/OKESTRO-AIResourcePooling/resource-allocation-algorithms/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-LGPL--3.0-blue.svg)](COPYING.LESSER)
![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)

## 개요

본 저장소는 「AI반도체 컴퓨팅 자원분해 및 자원풀링 기술 개발」 과제에서 자원 풀의 AI반도체를 작업에 할당하는 의사결정 기능을 다룬다.
과제 성능지표 「자원할당 알고리즘 종류」(2단계 3종 이상)에 대응하는 세 알고리즘의 계산 로직을 독립 모듈로 분리하였다.
입력(노드·작업)과 출력(배치·선점·대기)의 형식만을 정의하여, Kubernetes 등의 제어 평면, 시뮬레이터 및 타 스케줄러와 연동할 수 있도록 구성하였다.

본 저장소는 과제 컨소시엄(주관기관 오케스트로 AGI 및 참여기관)의 공동 연구개발 성과물이다. 참여기관 및 역할은 [조직 소개](https://github.com/OKESTRO-AIResourcePooling)에 정리되어 있다.

## 알고리즘 구성

| 키 | 알고리즘 | 할당 방식 | 적용 환경 |
|---|---|---|---|
| `util` | 활용률 최대화 (가중 스코어링) | 제출 순서에 따라 작업을 순차 처리하며, 배치 후 가중 사용률 점수가 최대인 노드를 선택한다 | 자원 단편화를 억제하고 유휴 노드를 확보해야 하는 환경 |
| `milp` | MILP 기반 배치 최적화 | 대기 작업 묶음 전체를 대상으로, 최대 부하 노드의 AI반도체당 부하와 통신 비용의 합을 최소화하는 배치를 산출한다 | 분산 학습 등 연관 작업 묶음의 균형 배치가 필요한 환경 |
| `priority` | 우선순위 기반 선점 | 우선순위 순으로 여유 자원이 최대인 노드에 배치하고, 가용 자원이 없으면 하위 우선순위 작업을 선점한다 | 긴급 작업에 자원을 우선 할당해야 하는 환경 |

세 알고리즘은 동일한 배치 가능 조건을 적용한다. 배치 가능 조건은 노드 준비 상태, 노드 선택자, 요청 AI반도체 종류의 보유 여부, 장치당 메모리, 잔여 CPU·메모리·AI반도체 수량이다.
전체 의사코드와 MILP 모델의 수식은 **[docs/pseudocode.md](docs/pseudocode.md)** 에 기술하였다.

## 1. 활용률 최대화 알고리즘 (가중 스코어링)

배치 가능한 각 노드에 대해 작업 배치 후의 자원 사용률을 가중합으로 산출하고, 점수가 가장 높은 노드에 작업을 배치한다.
사용 중인 노드를 우선 채우므로 유휴 노드가 확보되며, 대규모 작업의 배치 가능성이 높아진다.

```text
점수(n, j) = 100 × (0.6 × AI반도체 사용률 + 0.2 × CPU 사용률 + 0.2 × 메모리 사용률)
             ▷ 작업 j를 노드 n에 배치한 후의 사용률, 가중치는 설정으로 변경 가능

for j in 대기 작업 (제출 순서) do
    C ← j를 배치할 수 있는 노드 집합
    if C = ∅ then j를 대기 상태로 두고 노드별 사유를 기록 ; continue
    n* ← argmax_{n ∈ C} 점수(n, j)                ▷ 동점 시 노드 이름 순
    j를 n*에 배치하고 여유 자원을 갱신
```

## 2. MILP 기반 배치 최적화 알고리즘

대기 작업 묶음 전체를 대상으로 하며, 작업 j를 노드 n에 배치하는 경우 1의 값을 갖는 이진 변수 x[j][n]으로 다음 모델을 구성한다.

```text
최소화   L + β · Σ(동일 통신 그룹 작업 쌍이 서로 다른 노드에 배치될 때의 통신 비용) + M · (미배치 작업 수)
제약     작업별 배치 노드 수        Σn x[j][n] ≤ 1
         노드 자원 용량             Σj 요청[j][r] · x[j][n] ≤ 여유[n][r]     (CPU, 메모리, AI반도체 수)
         배치 조건                  노드 선택자·AI반도체 종류·장치 메모리 조건을 충족하지 않는 (j, n)은 x[j][n] = 0
         최대 부하                  L ≥ (기존 부하[n] + Σj 크기[j] · x[j][n]) / AI반도체 수[n]
```

M은 최대 부하와 통신 비용 합의 상한보다 큰 값으로 설정하여, 배치 가능한 작업이 모두 배치되도록 한다.
풀이에는 Google OR-Tools(SCIP, 미지원 시 CBC)를 사용하며, OR-Tools가 설치되지 않은 환경에서는 동일 모델을 내장 분기한정법으로 푼다.

```text
procedure MILP-ALLOCATE(노드, 대기 작업, β)
    모델 ← (배치 가능 표 F, 여유 자원, 기존 부하, 통신 작업 쌍, β, M)
    x ← OR-Tools로 최적해 산출 (미설치 시 BRANCH-AND-BOUND)
    if 동점 해 선택 함수 h가 등록됨 then               ▷ 확장 지점
        x' ← h(모델, x) ; 제약을 충족하고 목적값이 동일하면 x ← x'
    x[j] = 없음인 작업은 대기, 그 외 작업은 노드 x[j]에 배치

procedure BRANCH-AND-BOUND
    각 작업을 순서대로 노드 또는 미배치에 할당
    하한(현재 최대 부하 + M · 미배치 수) ≥ 현재까지의 최적값이면 해당 분기를 제거
```

최적해가 복수일 때 그중 하나를 선택하는 함수는 `milp.set_tie_break()`로 등록할 수 있다(확장 지점).
기본값은 없으며, 이 경우 솔버가 산출한 최적해를 그대로 사용한다. 해당 기능은 이후 버전에서 공개할 예정이다.

## 3. 우선순위 기반 선점 알고리즘

우선순위가 높은 작업부터 처리한다. 가용 자원이 있으면 여유 자원이 가장 많은 노드에 배치하고,
가용 자원이 없으면 해당 작업보다 우선순위가 낮은 실행 중 작업을 선점(퇴출)한 후 그 자원에 배치한다.

```text
for j in 대기 작업 (우선순위 내림차순, 동일 시 제출 순서) do
    C ← 현재 여유 자원으로 j를 배치할 수 있는 노드 집합
    if C ≠ ∅ then
        배치 후 (AI반도체 사용률, CPU·메모리 평균 사용률, 노드 이름)이 최소인 노드에 j를 배치 ; continue
    for n in 정적 조건을 충족하는 노드 do
        V(n) ← n의 실행 작업 중 우선순위가 j보다 낮은 작업을 (우선순위 오름차순, 최근 제출 순으로)
               부족 자원이 충족될 때까지 선정
               ▷ 부족 자원을 사용하지 않는 작업은 제외, 충족 불가 시 V(n) = 없음
    n* ← (V의 최고 우선순위, |V|, 노드 이름)이 최소인 노드
    if n* 없음 then j는 대기 ; else V(n*)를 선점하고 j를 n*에 배치
```

우선순위가 같거나 높은 작업과 선점 불가로 지정된 작업(`preemptible=False`)은 선점 대상에서 제외한다.

## 설치 및 사용 방법

```bash
pip install -e .             # 표준 라이브러리만 사용
pip install -e ".[milp]"     # MILP 풀이에 OR-Tools 사용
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
print(out.to_dict())        # placements, preemptions, pending, meta(솔버, 최대 부하, 통신 비용, 풀이 시간)
```

명령줄 도구에 [examples/cluster.json](examples/cluster.json) 형식의 입력 파일을 지정하면 세 알고리즘의 결과를 함께 출력한다.
동일한 입력에 대해 알고리즘별로 배치 결정이 달라지는 것을 확인할 수 있다.

```bash
python -m okestro_allocation examples/cluster.json                       # 세 알고리즘 실행
python -m okestro_allocation examples/cluster.json -a priority --json    # 단일 알고리즘, JSON 출력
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

[examples/preemption.json](examples/preemption.json)은 모든 AI반도체가 사용 중인 노드 2개에 작업 3개가 제출된 상황을 다룬다.
활용률 최대화와 MILP 알고리즘에서는 세 작업이 모두 대기하며, 우선순위 기반 선점 알고리즘의 결과는 다음과 같다.

```bash
python -m okestro_allocation examples/preemption.json -a priority
```

```text
[priority] 우선순위 기반 선점
  urgent-tune      -> gpu-a      낮은 우선순위 작업 선점  (선점 batch-1(우선순위 100))
  llm-train        -> gpu-b      낮은 우선순위 작업 선점  (선점 vision-train(우선순위 200))
  batch-1          선점됨 (urgent-tune, 우선순위 100 < 800)
  vision-train     선점됨 (llm-train, 우선순위 200 < 300)
  nightly-eval     대기: 자원 부족, 선점 가능한 하위 우선순위 작업 없음 (우선순위 100)
```

- `urgent-tune`은 가장 늦게 제출되었으나 우선순위가 가장 높으므로 먼저 처리된다.
- `batch-0`과 `batch-1`은 우선순위가 같으므로 더 늦게 제출된 `batch-1`이 선점된다.
- `data-export`는 우선순위가 가장 낮으나 `preemptible`이 `false`이므로 선점되지 않는다.
- `nightly-eval`은 실행 중인 `batch-0`과 우선순위가 같으므로 선점하지 않고 대기한다.

작업 입력 항목은 다음과 같다. 자원 수량의 단위는 사용자가 정의한다(예제는 CPU 코어 수, 메모리 GiB, AI반도체 개수를 사용).

| 항목 | 설명 |
|---|---|
| `name` | 작업 이름 |
| `requests` | 자원 이름별 요청량 (`cpu`, `memory`, AI반도체 리소스 이름) |
| `priority` | 우선순위 (값이 클수록 우선) |
| `size` | 작업 부하 크기 (연산량의 상대값) |
| `gpu_memory_gib` | 장치당 필요 메모리 |
| `comm_group`, `comm_cost` | 통신 그룹 및 통신 비용 |
| `order` | 제출 순서 |
| `node_selector` | 노드 선택자 |
| `preemptible` | 선점 허용 여부 |
| `node` | 실행 중인 작업의 배치 노드 |

## 모듈 구성

| 모듈 | 내용 |
|---|---|
| `okestro_allocation/model.py` | 노드·AI반도체·작업 정의, 여유 자원을 관리하는 상태 객체(`ClusterState`), 할당 결과(`Allocation`) |
| `okestro_allocation/algorithms/util.py` | 활용률 최대화 알고리즘 (가중 스코어링) |
| `okestro_allocation/algorithms/milp.py` | MILP 모델 구성, OR-Tools 풀이, 내장 분기한정법, 동점 해 선택 확장 지점 |
| `okestro_allocation/algorithms/priority.py` | 우선순위 기반 선점 알고리즘 (선점 대상 선정 포함) |
| `okestro_allocation/algorithms/__init__.py` | 알고리즘 등록부 |
| `okestro_allocation/io.py`, `__main__.py` | JSON 입력 처리, 명령줄 도구 |
| `docs/pseudocode.md` | 알고리즘별 의사코드 및 MILP 모델 |

Kubernetes 다중 스케줄러 형태의 구현은 [placement-optimizer](https://github.com/OKESTRO-AIResourcePooling/placement-optimizer)에서 제공한다.

## 테스트

```bash
pip install -e ".[dev]"      # OR-Tools를 포함하여 검증하는 경우 ".[dev,milp]"
python -m pytest -q
```

배치 가능 조건과 알고리즘별 규칙(점수 산출, 대기열 순서, 통신 그룹, 장치 메모리, 선점 대상 순서, 선점 불가 작업)을 검증한다.
MILP에 대해서는 소규모 무작위 문제 40건에서 내장 분기한정법의 목적값이 전수 탐색 최솟값과 일치하는지, OR-Tools 설치 시 두 솔버의 목적값이 일치하는지를 검증한다.

## 라이선스

[GNU LGPL v3.0 이상](COPYING.LESSER)을 적용한다(GPL v3.0 본문은 [COPYING](COPYING) 참조).
과제의 공개 방침은 LGPL-3.0을 기본으로 하고, 네트워크 서비스로 활용되는 구성 요소에는 AGPL-3.0 조건을 보완 적용하는 것이다.
본 저장소에는 네트워크 서비스로 동작하는 구성 요소가 없으므로 모든 파일에 LGPL-3.0-or-later를 적용한다. 유료 서비스로 활용하고자 하는 경우 별도 협의가 필요하다.

## 사사

이 소프트웨어는 2025년도 정부(과학기술정보통신부)의 재원으로 정보통신기획평가원의 지원을 받아 수행된 연구임
(RS-2025-02220502, AI반도체 컴퓨팅 자원분해 및 자원풀링 기술 개발)

---

**English.** This repository provides three resource allocation algorithms for AI accelerator (GPU/NPU) clusters, developed in a Korean national R&D project on AI semiconductor resource disaggregation and pooling (IITP, RS-2025-02220502) as a joint result of the project consortium led by OKESTRO AGI.
The algorithms are implemented as a standard-library Python package independent of any control plane: (1) weighted utilization scoring, which places each job on the node with the highest post-placement accelerator, CPU and memory utilization; (2) a MILP placement model, which minimizes the per-accelerator load of the busiest node plus weighted communication cost under CPU, memory, accelerator-count and device-memory constraints, solved with OR-Tools or a built-in branch and bound; and (3) priority-based preemption, which evicts the lowest-priority, most recently submitted jobs only when no free capacity exists.
Pseudocode for all three algorithms is given in [docs/pseudocode.md](docs/pseudocode.md).

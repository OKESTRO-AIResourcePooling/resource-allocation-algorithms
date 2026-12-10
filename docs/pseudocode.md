# 자원할당 알고리즘 의사코드

본 문서는 `okestro_allocation`에 구현된 자원할당 알고리즘 3종의 의사코드를 기술한다.
의사코드의 절차와 명칭은 소스 코드와 일치하도록 작성하였으며, 각 절 끝에 대응하는 소스 파일을 명시하였다.

1. [공통 정의](#1-공통-정의)
2. [활용률 최대화 알고리즘 (가중 스코어링)](#2-활용률-최대화-알고리즘-가중-스코어링)
3. [MILP 기반 배치 최적화 알고리즘](#3-milp-기반-배치-최적화-알고리즘)
4. [우선순위 기반 선점 알고리즘](#4-우선순위-기반-선점-알고리즘)
5. [알고리즘 비교](#5-알고리즘-비교)

## 1. 공통 정의

| 기호 | 정의 |
|---|---|
| $N$ | 노드 집합 (이름순 정렬) |
| $J$ | 배치 대상 작업 집합 |
| $R$ | 자원 종류: `cpu`, `memory` 및 AI반도체 리소스 이름(예: `nvidia.com/gpu`, `rebellions.ai/ATOM`) |
| $\mathrm{cap}[n][r]$ | 노드 $n$의 자원 $r$ 용량 |
| $\mathrm{free}[n][r]$ | 노드 $n$의 자원 $r$ 여유량 (용량에서 실행 중 작업의 요청량을 뺀 값) |
| $\mathrm{req}[j][r]$ | 작업 $j$의 자원 $r$ 요청량 |
| $\mathrm{size}[j]$ | 작업 $j$의 부하 크기 (연산량의 상대값, 기본값 1) |
| $\mathrm{prio}[j]$ | 작업 $j$의 우선순위 (값이 클수록 우선) |
| $\mathrm{order}[j]$ | 작업 $j$의 제출 순서 (값이 작을수록 우선, 0은 최후순위로 처리) |
| $A[n]$ | 노드 $n$의 AI반도체 수량 합계 (0인 경우 1로 처리) |

모든 알고리즘은 다음의 배치 가능 조건과 상태 갱신 절차를 공통으로 사용한다.

```text
function STATIC-OK(j, n)                       ▷ 여유 자원과 무관한 조건
    if n이 미준비 상태이거나 배치 중지 상태 then return false
    for (k, v) in j.node_selector do
        if n.labels[k] ≠ v then return false
    for r in j가 요청한 AI반도체 리소스 do
        a ← n에 장착된 리소스 r의 AI반도체
        if a = 없음 then return false
        if j.gpu_memory > 0 and a.memory가 정의됨 and a.memory < j.gpu_memory then
            return false                         ▷ 장치당 메모리 부족
    return true

function FITS(j, n)
    return 모든 r에 대해 req[j][r] ≤ free[n][r]

function FEASIBLE(j, n)
    return STATIC-OK(j, n) and FITS(j, n)

procedure PLACE(j, n)                           ▷ REMOVE(j)는 역연산
    for r in R do free[n][r] ← free[n][r] − req[j][r]
    n의 실행 작업 목록에 j를 추가

function U(n, j)                                ▷ j 배치 후의 사용률 (0~1)
    for r in R do used[r] ← cap[n][r] − free[n][r] + req[j][r]
    U_acc ← Σ_{AI반도체 리소스 r} used[r] / Σ_{AI반도체 리소스 r} cap[n][r]
    U_cpu ← used[cpu] / cap[n][cpu]
    U_mem ← used[memory] / cap[n][memory]
    return (U_acc, U_cpu, U_mem)
```

## 2. 활용률 최대화 알고리즘 (가중 스코어링)

대기열 순서에 따라 작업을 순차 처리한다. 배치 가능한 각 노드에 대해 작업 배치 후의 사용률을 가중합으로 점수화하고,
점수가 최대인 노드에 작업을 배치한다. 사용 중인 노드를 우선 채우므로 유휴 노드가 확보되고, 대규모 작업의 배치 가능성이 높아진다.

$$\mathrm{score}(n, j) = 100 \cdot \bigl(w_{acc} \cdot U_{acc}(n, j) + w_{cpu} \cdot U_{cpu}(n, j) + w_{mem} \cdot U_{mem}(n, j)\bigr)$$

가중치의 기본값은 $w_{acc} = 0.6,\ w_{cpu} = 0.2,\ w_{mem} = 0.2$ 이다.

```text
procedure UTIL-ALLOCATE(N, J, w)
    P ← ∅ ; Q ← ∅                               ▷ P: 배치 결과, Q: 대기 목록
    for j in SORT(J, key = (order, 이름)) do
        C ← { n ∈ N | FEASIBLE(j, n) }
        if C = ∅ then
            Q ← Q ∪ {(j, 노드별 배치 불가 사유)}
            continue
        for n in C do
            (u_acc, u_cpu, u_mem) ← U(n, j)
            s[n] ← 100 · (w_acc·u_acc + w_cpu·u_cpu + w_mem·u_mem)
        n* ← argmax_{n ∈ C} s[n]                 ▷ 동점 시 노드 이름 순
        PLACE(j, n*)
        P ← P ∪ {(j, n*, s)}                     ▷ 노드별 점수를 결정 근거로 기록
    return P, Q
```

- 계산 복잡도: $O(|J| \cdot |N| \cdot |R|)$
- 특성: 작업 단위의 탐욕적 결정으로 수행 시간이 짧으며, 동일 입력에 대해 항상 동일한 결과를 산출한다.
- 소스: [`okestro_allocation/algorithms/util.py`](../okestro_allocation/algorithms/util.py)

## 3. MILP 기반 배치 최적화 알고리즘

대기 작업 묶음 전체를 대상으로 한다. 작업 크기, 통신 비용, 장치 메모리 제한을 함께 반영하여
최대 부하 노드의 AI반도체당 부하를 최소화하는 혼합 정수 계획(MILP) 모델을 구성하고 푼다.

### 3.1 모델

변수

- $x_{jn} \in \{0, 1\}$: 작업 $j$를 노드 $n$에 배치하면 1 ($\mathrm{FEASIBLE}(j, n)$이 거짓인 쌍은 변수를 생성하지 않음)
- $L \ge 0$: 노드별 AI반도체당 부하의 최댓값
- $z_{ab} \in [0, 1]$: 동일 통신 그룹의 두 작업 $a, b$가 서로 다른 노드에 배치되면 1

상수

- $B[n] = \sum_{k \in \text{실행 중}(n),\ k \text{는 AI반도체 사용}} \mathrm{size}[k]$ : 실행 중인 작업의 기존 부하
- $\mathcal{P} = \{(a, b, c_{ab})\}$ : 동일 통신 그룹의 작업 쌍과 통신 비용 $c_{ab} = \max(c_a, c_b)$
- $\beta$ : 통신 비용 가중치 (기본값 1)
- $M = \sum_j \mathrm{size}[j] + \sum_n B[n] + \beta \sum_{\mathcal{P}} c_{ab} + 1$ : 미배치 작업 1건당 벌점

```math
\begin{aligned}
\min\quad & L \;+\; \beta \sum_{(a,b,c_{ab}) \in \mathcal{P}} c_{ab}\, z_{ab} \;+\; M \sum_{j \in J} \Bigl(1 - \sum_{n} x_{jn}\Bigr) \\
\text{s.t.}\quad & \sum_{n} x_{jn} \le 1 && \forall j \\
& \sum_{j} \mathrm{req}[j][r]\, x_{jn} \le \mathrm{free}[n][r] && \forall n,\ \forall r \\
& A[n] \cdot L \;\ge\; B[n] + \sum_{j} \mathrm{size}[j]\, x_{jn} && \forall n \\
& z_{ab} \ge x_{an} - x_{bn},\quad z_{ab} \ge x_{bn} - x_{an} && \forall (a,b) \in \mathcal{P},\ \forall n
\end{aligned}
```

$M$은 최대 부하와 통신 비용 합의 상한보다 크다. 따라서 목적함수는 배치 작업 수를 최우선으로 최대화하고,
그 범위 내에서 최대 부하와 통신 비용의 합을 최소화한다. 장치 메모리 제한은 조건을 충족하지 않는 $x_{jn}$을
생성하지 않는 방식(STATIC-OK)으로 반영한다.

### 3.2 풀이 절차

```text
procedure MILP-ALLOCATE(N, J, β, solver)
    J ← SORT(J, key = (order, 이름))
    F[j][n] ← FEASIBLE(j, n)          for all j, n
    B[n] ← Σ size[k] (n에서 실행 중이며 AI반도체를 사용하는 작업 k)
    P ← { (a, b, max(c_a, c_b)) | a < b, group[a] = group[b] ≠ 없음 }
    M ← Σ_j size[j] + Σ_n B[n] + β·Σ_P c + 1
    model ← (J, N, F, free, B, A, P, β, M)

    x ← SOLVE(model, solver)
    if 동점 해 선택 함수 h가 등록됨 then                ▷ 확장 지점
        x' ← h(model, x)
        if SATISFIES(model, x') and OBJ(model, x') ≤ OBJ(model, x) + ε then
            x ← x'
    for j in J do
        if x[j] = 없음 then Q ← Q ∪ {(j, 사유)}
        else PLACE(j, N[x[j]])
    return 배치 결과, Q, (최대 부하, 통신 비용, 솔버, 풀이 시간)

function SOLVE(model, solver)
    if solver ∈ {auto, ortools} and OR-Tools 사용 가능 then
        3.1의 모델을 SCIP(미지원 시 CBC)로 상대 최적성 간격 0까지 풀이
        return 각 j에 대해 x[j][n] > 0.5인 n (없으면 없음)
    if solver = ortools then 오류
    return BRANCH-AND-BOUND(model)

function OBJ(model, x)                         ▷ 목적함수 값
    load[n] ← B[n] + Σ_{j: x[j] = n} size[j]
    L ← max_n load[n] / A[n]
    comm ← Σ_{(a,b,c) ∈ P, x[a] ≠ x[b]} c
    return L + β·comm + M·|{ j | x[j] = 없음 }|

function SATISFIES(model, x)                   ▷ 배치 가능 노드 및 자원 용량 제약 충족 여부
    for j with x[j] ≠ 없음 do
        if not F[j][x[j]] then return false
    return 모든 n, r에 대해 Σ_{j: x[j] = n} req[j][r] ≤ free[n][r]
```

내장 분기한정법은 OR-Tools가 설치되지 않은 환경에서 동일 모델을 푼다. 작업을 순서대로 노드 또는 미배치에 할당하며,
부분 배치로부터 계산한 하한이 현재까지의 최적값 이상이면 해당 분기를 제거한다.

```text
function BRANCH-AND-BOUND(model)
    best ← +∞ ; x* ← [없음] × |J|
    load ← B ; rem ← free ; x ← [없음] × |J|
    REC(0, 0)
    return x*

    procedure REC(j, u)                        ▷ j: 다음 작업 번호, u: 현재까지의 미배치 작업 수
        lb ← max_n load[n] / A[n] + M·u          ▷ 남은 작업의 배치와 무관한 목적값 하한
        if lb ≥ best − ε then return
        if j = |J| then
            v ← OBJ(model, x)
            if v < best − ε then best ← v ; x* ← x
            return
        for n in 0 .. |N|−1 do
            if F[j][n] and 모든 r에 대해 req[j][r] ≤ rem[n][r] then
                rem[n] ← rem[n] − req[j] ; load[n] ← load[n] + size[j] ; x[j] ← n
                REC(j + 1, u)
                상태 복원
        x[j] ← 없음
        REC(j + 1, u + 1)
```

하한의 타당성: 작업을 추가로 배치하면 노드 부하와 미배치 작업 수는 감소하지 않으며, 통신 비용은 항상 0 이상이다.

- 동점 해 선택 함수(`set_tie_break`): 최적해가 복수일 때 그중 하나를 선택하는 확장 지점이다. 기본값은 없으며,
  이 경우 솔버가 산출한 최적해를 그대로 사용한다. 해당 기능은 이후 버전에서 공개할 예정이다.
- 소스: [`okestro_allocation/algorithms/milp.py`](../okestro_allocation/algorithms/milp.py)

## 4. 우선순위 기반 선점 알고리즘

우선순위가 높은 작업부터 처리한다. 가용 자원이 있으면 여유 자원이 가장 많은 노드에 배치하여 부하를 분산하고,
가용 자원이 없으면 해당 작업보다 우선순위가 낮은 실행 중 작업을 선점(퇴출)한 후 그 자원에 배치한다.

```text
procedure PRIORITY-ALLOCATE(N, J)
    P ← ∅ ; E ← ∅ ; Q ← ∅                        ▷ E: 선점 기록
    for j in SORT(J, key = (−prio, order, 이름)) do
        S ← { n ∈ N | STATIC-OK(j, n) }
        C ← { n ∈ S | FITS(j, n) }
        if C ≠ ∅ then                              ▷ 가용 자원 존재
            n* ← argmin_{n ∈ C} ( U_acc(n, j), (U_cpu(n, j) + U_mem(n, j)) / 2, 이름 )
            PLACE(j, n*) ; P ← P ∪ {(j, n*)}
            continue
        best ← 없음
        for n in S do                              ▷ 선점을 통해 자원 확보가 가능한 노드 탐색
            V ← VICTIMS(j, n)
            if V = 없음 then continue
            cost ← ( max_{v ∈ V} prio[v], |V|, 이름(n) )
            if best = 없음 or cost < best.cost then best ← (cost, n, V)
        if best = 없음 then
            Q ← Q ∪ {(j, "선점 가능한 하위 우선순위 작업 없음")}
            continue
        for v in best.V do
            REMOVE(v) ; E ← E ∪ {(v, j)}
        PLACE(j, best.n) ; P ← P ∪ {(j, best.n)}
    return P, E, Q

function VICTIMS(j, n)                          ▷ n에 j를 배치하기 위해 선점할 작업 집합
    K ← { v ∈ 실행 중(n) | v는 선점 허용이며 prio[v] < prio[j] }
    K ← SORT(K, key = (prio[v] 오름차순, order[v] 내림차순, 이름))   ▷ 하위 우선순위, 최근 제출 작업 우선
    need ← { r : req[j][r] − free[n][r] | 해당 값 > 0 }
    V ← []
    for v in K do
        if need = ∅ then break
        if 모든 r ∈ need 에 대해 req[v][r] = 0 then continue           ▷ 부족 자원을 사용하지 않는 작업 제외
        V.append(v)
        for r in need do need[r] ← need[r] − req[v][r]
        need에서 0 이하가 된 r을 제거
    if need = ∅ then return V else return 없음
```

- 우선순위가 같거나 높은 작업 및 선점 불가로 지정된 작업은 선점하지 않는다.
- 선점 노드는 선점 작업 중 최고 우선순위가 가장 낮은 노드를 우선 선택하고, 동일하면 선점 작업 수가 적은 노드를 선택한다.
- 계산 복잡도: 작업당 $O(|N| \cdot (k \log k + k \cdot |R|))$, $k$는 노드당 실행 작업 수
- 소스: [`okestro_allocation/algorithms/priority.py`](../okestro_allocation/algorithms/priority.py)

## 5. 알고리즘 비교

| 구분 | 활용률 최대화 | MILP 기반 배치 최적화 | 우선순위 기반 선점 |
|---|---|---|---|
| 결정 단위 | 작업 단위 (대기열 순서) | 대기 작업 묶음 전체 | 작업 단위 (우선순위 순서) |
| 노드 선택 기준 | 배치 후 사용률 가중합 최대 | 최대 부하 + β·통신 비용 최소 | 배치 후 사용률 최소, 가용 자원 부족 시 선점 |
| 반영 요소 | AI반도체·CPU·메모리 사용률, 가중치 | 작업 크기, 통신 그룹·비용, 장치 메모리, 기존 부하 | 우선순위, 제출 순서, 선점 허용 여부 |
| 실행 중 작업 처리 | 유지 | 유지 (부하로만 반영) | 하위 우선순위 작업 선점 가능 |
| 계산 비용 | 낮음 | 작업 묶음 규모에 따라 증가 | 낮음 |
| 적용 환경 | 자원 단편화 억제 및 유휴 노드 확보 | 분산 학습 등 연관 작업 묶음의 균형 배치 | 긴급 작업에 대한 자원 우선 할당 |

# 자원할당 알고리즘 의사코드

이 문서는 `okestro_allocation`에 들어 있는 세 가지 자원할당 알고리즘을 의사코드로 적은 것이다.
코드와 같은 순서·같은 이름으로 적었으므로, 각 절 끝의 파일과 나란히 읽을 수 있다.

1. [공통 정의](#1-공통-정의)
2. [활용률 최대화 (가중 스코어링)](#2-활용률-최대화-가중-스코어링)
3. [MILP 기반 배치 최적화](#3-milp-기반-배치-최적화)
4. [우선순위 기반 선점](#4-우선순위-기반-선점)
5. [세 알고리즘 비교](#5-세-알고리즘-비교)

## 1. 공통 정의

| 기호 | 뜻 |
|---|---|
| $N$ | 노드 집합 (이름순으로 정렬해 둔다) |
| $J$ | 이번에 배치할 작업 집합 |
| $R$ | 자원 종류: `cpu`, `memory`, 그리고 AI반도체 리소스 이름(예: `nvidia.com/gpu`, `rebellions.ai/ATOM`) |
| $\mathrm{cap}[n][r]$ | 노드 $n$의 자원 $r$ 용량 |
| $\mathrm{free}[n][r]$ | 노드 $n$의 자원 $r$ 여유량 (용량에서 실행 중 작업의 요청을 뺀 값) |
| $\mathrm{req}[j][r]$ | 작업 $j$의 자원 $r$ 요청량 |
| $\mathrm{size}[j]$ | 작업 $j$의 부하 크기 (연산량의 상대값, 기본 1) |
| $\mathrm{prio}[j]$ | 작업 $j$의 우선순위 (클수록 먼저) |
| $\mathrm{order}[j]$ | 작업 $j$의 제출 순서 (작을수록 먼저, 0이면 맨 뒤로 본다) |
| $A[n]$ | 노드 $n$의 AI반도체 개수 합 (0이면 1로 둔다) |

모든 알고리즘은 아래 배치 가능 조건과 상태 갱신을 함께 쓴다.

```text
function STATIC-OK(j, n)                       ▷ 여유 자원과 무관한 조건
    if n이 준비되지 않았거나 배치 중지 상태 then return false
    for (k, v) in j.node_selector do
        if n.labels[k] ≠ v then return false
    for r in j가 요청한 AI반도체 리소스 do
        a ← n에서 리소스 이름이 r인 AI반도체
        if a = 없음 then return false
        if j.gpu_memory > 0 and a.memory가 알려져 있고 a.memory < j.gpu_memory then
            return false                         ▷ 장치 1개의 메모리가 모자라다
    return true

function FITS(j, n)
    return 모든 r에 대해 req[j][r] ≤ free[n][r]

function FEASIBLE(j, n)
    return STATIC-OK(j, n) and FITS(j, n)

procedure PLACE(j, n)                           ▷ REMOVE(j)는 그 반대
    for r in R do free[n][r] ← free[n][r] − req[j][r]
    j를 n의 실행 작업 목록에 넣는다

function U(n, j)                                ▷ j를 놓은 뒤의 사용률 (0~1)
    for r in R do used[r] ← cap[n][r] − free[n][r] + req[j][r]
    U_acc ← Σ_{AI반도체 리소스 r} used[r] / Σ_{AI반도체 리소스 r} cap[n][r]
    U_cpu ← used[cpu] / cap[n][cpu]
    U_mem ← used[memory] / cap[n][memory]
    return (U_acc, U_cpu, U_mem)
```

## 2. 활용률 최대화 (가중 스코어링)

대기열 순서대로 작업을 하나씩 보고, 배치할 수 있는 노드마다 "놓은 뒤의 사용률"을 가중합으로 점수화해
가장 높은 노드에 놓는다. 이미 쓰이는 노드부터 채우므로 빈 노드가 남고, 큰 작업이 들어올 자리가 생긴다.

$$\mathrm{score}(n, j) = 100 \cdot \bigl(w_{acc} \cdot U_{acc}(n, j) + w_{cpu} \cdot U_{cpu}(n, j) + w_{mem} \cdot U_{mem}(n, j)\bigr)$$

기본 가중치는 $w_{acc} = 0.6,\ w_{cpu} = 0.2,\ w_{mem} = 0.2$ 이다.

```text
procedure UTIL-ALLOCATE(N, J, w)
    P ← ∅ ; Q ← ∅                               ▷ P: 배치, Q: 대기
    for j in SORT(J, key = (order, 이름)) do
        C ← { n ∈ N | FEASIBLE(j, n) }
        if C = ∅ then
            Q ← Q ∪ {(j, 노드별 불가 사유)}
            continue
        for n in C do
            (u_acc, u_cpu, u_mem) ← U(n, j)
            s[n] ← 100 · (w_acc·u_acc + w_cpu·u_cpu + w_mem·u_mem)
        n* ← argmax_{n ∈ C} s[n]                 ▷ 점수가 같으면 이름이 앞선 노드
        PLACE(j, n*)
        P ← P ∪ {(j, n*, s)}                     ▷ 노드별 점수를 결정 근거로 남긴다
    return P, Q
```

- 계산량: $O(|J| \cdot |N| \cdot |R|)$
- 성질: 작업을 하나씩 보는 탐욕 방식이라 빠르고, 같은 입력에는 늘 같은 결과를 준다.
- 코드: [`okestro_allocation/algorithms/util.py`](../okestro_allocation/algorithms/util.py)

## 3. MILP 기반 배치 최적화

대기 중인 작업 묶음 전체를 한 번에 본다. 작업 크기·통신 비용·장치 메모리 제한을 함께 반영해
가장 바쁜 노드의 AI반도체 1개당 부하를 최소로 만드는 혼합 정수 계획(MILP) 모델을 푼다.

### 3.1 모델

변수

- $x_{jn} \in \{0, 1\}$: 작업 $j$를 노드 $n$에 놓으면 1 ($\mathrm{FEASIBLE}(j, n)$이 거짓인 쌍은 변수를 만들지 않는다)
- $L \ge 0$: 노드별 AI반도체 1개당 부하의 최댓값
- $z_{ab} \in [0, 1]$: 같은 통신 그룹의 두 작업 $a, b$가 서로 다른 노드에 놓이면 1

상수

- $B[n] = \sum_{k \in \text{실행 중}(n),\ k \text{가 AI반도체 사용}} \mathrm{size}[k]$ : 이미 실행 중인 작업의 부하
- $\mathcal{P} = \{(a, b, c_{ab})\}$ : 통신 그룹이 같은 작업 쌍과 통신 비용 $c_{ab} = \max(c_a, c_b)$
- $\beta$ : 통신 비용 가중치 (기본 1)
- $M = \sum_j \mathrm{size}[j] + \sum_n B[n] + \beta \sum_{\mathcal{P}} c_{ab} + 1$ : 작업 하나를 못 놓는 벌점

```math
\begin{aligned}
\min\quad & L \;+\; \beta \sum_{(a,b,c_{ab}) \in \mathcal{P}} c_{ab}\, z_{ab} \;+\; M \sum_{j \in J} \Bigl(1 - \sum_{n} x_{jn}\Bigr) \\
\text{s.t.}\quad & \sum_{n} x_{jn} \le 1 && \forall j \\
& \sum_{j} \mathrm{req}[j][r]\, x_{jn} \le \mathrm{free}[n][r] && \forall n,\ \forall r \\
& A[n] \cdot L \;\ge\; B[n] + \sum_{j} \mathrm{size}[j]\, x_{jn} && \forall n \\
& z_{ab} \ge x_{an} - x_{bn},\quad z_{ab} \ge x_{bn} - x_{an} && \forall (a,b) \in \mathcal{P},\ \forall n
\end{aligned}
```

$M$은 (최대 부하 + 통신 비용)이 가질 수 있는 가장 큰 값보다 크다. 따라서 목적함수는 먼저 배치하는 작업 수를
최대로 하고, 그 안에서 최대 부하와 통신 비용의 합을 최소로 한다. 장치 메모리 제한은 $x_{jn}$을 만들지 않는
방식(STATIC-OK)으로 들어간다.

### 3.2 풀이

```text
procedure MILP-ALLOCATE(N, J, β, solver)
    J ← SORT(J, key = (order, 이름))
    F[j][n] ← FEASIBLE(j, n)          for all j, n
    B[n] ← Σ size[k] (n에서 실행 중이고 AI반도체를 쓰는 작업 k)
    P ← { (a, b, max(c_a, c_b)) | a < b, group[a] = group[b] ≠ 없음 }
    M ← Σ_j size[j] + Σ_n B[n] + β·Σ_P c + 1
    model ← (J, N, F, free, B, A, P, β, M)

    x ← SOLVE(model, solver)
    if 동점 해 정리 함수 h가 등록되어 있다 then          ▷ 확장 지점
        x' ← h(model, x)
        if SATISFIES(model, x') and OBJ(model, x') ≤ OBJ(model, x) + ε then
            x ← x'
    for j in J do
        if x[j] = 없음 then Q ← Q ∪ {(j, 사유)}
        else PLACE(j, N[x[j]])
    return 배치, Q, (최대 부하, 통신 비용, 솔버, 풀이 시간)

function SOLVE(model, solver)
    if solver ∈ {auto, ortools} and OR-Tools를 쓸 수 있다 then
        3.1의 모델을 SCIP(없으면 CBC)로 상대 최적성 간격 0까지 푼다
        return 각 j에 대해 x[j][n] > 0.5 인 n (없으면 없음)
    if solver = ortools then 오류
    return BRANCH-AND-BOUND(model)

function OBJ(model, x)                         ▷ 목적함수 값
    load[n] ← B[n] + Σ_{j: x[j] = n} size[j]
    L ← max_n load[n] / A[n]
    comm ← Σ_{(a,b,c) ∈ P, x[a] ≠ x[b]} c
    return L + β·comm + M·|{ j | x[j] = 없음 }|

function SATISFIES(model, x)                   ▷ 배치 가능 노드와 자원 용량을 지키는가
    for j with x[j] ≠ 없음 do
        if not F[j][x[j]] then return false
    return 모든 n, r에 대해 Σ_{j: x[j] = n} req[j][r] ≤ free[n][r]
```

내장 분기한정법은 OR-Tools가 없을 때 같은 모델을 푼다. 작업을 순서대로 노드 또는 "놓지 않음"에 배정하며,
지금까지의 부분 배치로 구한 하한이 이미 찾은 최적값 이상이면 그 가지를 버린다.

```text
function BRANCH-AND-BOUND(model)
    best ← +∞ ; x* ← [없음] × |J|
    load ← B ; rem ← free ; x ← [없음] × |J|
    REC(0, 0)
    return x*

    procedure REC(j, u)                        ▷ j: 다음 작업, u: 지금까지 놓지 않은 작업 수
        lb ← max_n load[n] / A[n] + M·u          ▷ 남은 작업을 어떻게 놓아도 이보다 작아지지 않는다
        if lb ≥ best − ε then return
        if j = |J| then
            v ← OBJ(model, x)
            if v < best − ε then best ← v ; x* ← x
            return
        for n in 0 .. |N|−1 do
            if F[j][n] and 모든 r에 대해 req[j][r] ≤ rem[n][r] then
                rem[n] ← rem[n] − req[j] ; load[n] ← load[n] + size[j] ; x[j] ← n
                REC(j + 1, u)
                되돌린다
        x[j] ← 없음
        REC(j + 1, u + 1)
```

하한이 맞는 이유: 작업을 더 놓으면 노드 부하는 줄지 않고, 놓지 않은 작업 수도 줄지 않으며, 통신 비용은 0 이상이다.

- 동점 해 정리 함수(`set_tie_break`): 최적해가 여러 개일 때 그 가운데 하나를 고르는 자리다. 기본값은 없고,
  이때는 솔버가 준 최적해를 그대로 쓴다. 이후 버전에서 공개할 예정인 기능이 이 자리에 들어간다.
- 코드: [`okestro_allocation/algorithms/milp.py`](../okestro_allocation/algorithms/milp.py)

## 4. 우선순위 기반 선점

우선순위가 높은 작업부터 놓는다. 빈 자원이 있으면 가장 여유 있는 노드에 놓아 부하를 고르게 나누고,
없으면 그 작업보다 우선순위가 낮은 실행 중 작업을 내보낸(선점) 뒤 그 자리에 놓는다.

```text
procedure PRIORITY-ALLOCATE(N, J)
    P ← ∅ ; E ← ∅ ; Q ← ∅                        ▷ E: 선점 기록
    for j in SORT(J, key = (−prio, order, 이름)) do
        S ← { n ∈ N | STATIC-OK(j, n) }
        C ← { n ∈ S | FITS(j, n) }
        if C ≠ ∅ then                              ▷ 빈 자원이 있다
            n* ← argmin_{n ∈ C} ( U_acc(n, j), (U_cpu(n, j) + U_mem(n, j)) / 2, 이름 )
            PLACE(j, n*) ; P ← P ∪ {(j, n*)}
            continue
        best ← 없음
        for n in S do                              ▷ 선점으로 자리를 만들 수 있는 노드
            V ← VICTIMS(j, n)
            if V = 없음 then continue
            cost ← ( max_{v ∈ V} prio[v], |V|, 이름(n) )
            if best = 없음 or cost < best.cost then best ← (cost, n, V)
        if best = 없음 then
            Q ← Q ∪ {(j, "선점할 수 있는 더 낮은 우선순위 작업 없음")}
            continue
        for v in best.V do
            REMOVE(v) ; E ← E ∪ {(v, j)}
        PLACE(j, best.n) ; P ← P ∪ {(j, best.n)}
    return P, E, Q

function VICTIMS(j, n)                          ▷ n에 j를 놓으려면 내보낼 작업들
    K ← { v ∈ 실행 중(n) | v가 선점 가능하고 prio[v] < prio[j] }
    K ← SORT(K, key = (prio[v] 오름차순, order[v] 내림차순, 이름))   ▷ 낮은 우선순위, 나중에 제출된 작업부터
    need ← { r : req[j][r] − free[n][r] | 그 값 > 0 }
    V ← []
    for v in K do
        if need = ∅ then break
        if 모든 r ∈ need 에 대해 req[v][r] = 0 then continue           ▷ 모자란 자원을 내주지 못한다
        V.append(v)
        for r in need do need[r] ← need[r] − req[v][r]
        need에서 0 이하가 된 r을 지운다
    if need = ∅ then return V else return 없음
```

- 같은 우선순위나 더 높은 우선순위의 작업은 선점하지 않는다. 선점 불가로 표시한 작업도 건드리지 않는다.
- 노드를 고를 때는 내보내는 작업 중 가장 높은 우선순위가 낮은 노드, 그다음 내보내는 작업 수가 적은 노드를 고른다.
- 계산량: 작업마다 $O(|N| \cdot (k \log k + k \cdot |R|))$, $k$는 노드당 실행 작업 수
- 코드: [`okestro_allocation/algorithms/priority.py`](../okestro_allocation/algorithms/priority.py)

## 5. 세 알고리즘 비교

| | 활용률 최대화 | MILP 기반 배치 최적화 | 우선순위 기반 선점 |
|---|---|---|---|
| 보는 범위 | 작업 하나씩 (대기열 순서) | 대기 작업 묶음 전체 | 작업 하나씩 (우선순위 순서) |
| 노드 선택 | 놓은 뒤 사용률 가중합이 가장 높은 노드 | 최대 부하 + β·통신 비용이 최소인 배치 | 놓은 뒤 사용률이 가장 낮은 노드, 자리가 없으면 선점 |
| 반영 요소 | AI반도체·CPU·메모리 사용률, 가중치 | 작업 크기, 통신 그룹·비용, 장치 메모리, 기존 부하 | 우선순위, 제출 순서, 선점 가능 여부 |
| 실행 중 작업 | 그대로 둔다 | 그대로 둔다 (부하로만 반영) | 낮은 우선순위 작업을 내보낼 수 있다 |
| 계산 비용 | 낮음 | 묶음 크기에 따라 커진다 | 낮음 |
| 알맞은 곳 | 자원 조각화를 줄이고 빈 노드를 남길 때 | 분산 학습처럼 함께 도는 작업 묶음을 고르게 나눌 때 | 긴급 작업이 자원을 먼저 받아야 할 때 |

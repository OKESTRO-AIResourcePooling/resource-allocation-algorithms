# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2025-2026 OKESTRO AGI Co., Ltd. (오케스트로 AGI 주식회사)
"""MILP(혼합 정수 계획법) 기반 배치 최적화 알고리즘.

대기 작업 묶음 전체를 대상으로 한다. 작업 j를 노드 n에 배치하는 경우 1의 값을 갖는 이진 변수 x[j][n]으로
다음 모델을 구성하여 푼다.

    최소화   L + β · Σ(동일 통신 그룹 작업 쌍이 서로 다른 노드에 배치될 때의 통신 비용) + M · (미배치 작업 수)
    제약     작업별 배치 노드 수              Σn x[j][n] ≤ 1
             노드 자원 용량                   Σj 요청[j][r] · x[j][n] ≤ 여유[n][r]   (CPU, 메모리, AI반도체 수)
             배치 조건                        노드 선택자·AI반도체 종류·장치 메모리 조건을 충족하지 않는 (j, n)은 x[j][n] = 0
             최대 부하                        L ≥ (기존 부하[n] + Σj 크기[j] · x[j][n]) / AI반도체 수[n]

작업 크기, 통신 비용, 장치 메모리 제한을 함께 반영하여 최대 부하 노드의 AI반도체당 부하를 최소화한다.
M은 최대 부하와 통신 비용 합의 상한보다 큰 값으로 설정하여, 배치 가능한 작업이 모두 배치되도록 한다.

풀이에는 Google OR-Tools를 사용하며, 미설치 환경에서는 동일 모델을 내장 분기한정법으로 푼다.
최적해가 복수일 때 그중 하나를 선택하는 함수는 set_tie_break()로 등록할 수 있다(확장 지점).
기본값은 없으며, 이 경우 솔버가 산출한 최적해를 그대로 사용한다.
"""
import itertools
import time

from ..model import Allocation

KEY = "milp"
NAME = "MILP 기반 배치 최적화"
SUMMARY = "작업 크기·통신 비용·장치 메모리 제한을 반영한 혼합 정수 계획 모델로 작업 묶음 전체의 배치를 결정한다"

TOL = 1e-7     # 목적함수 값 비교 허용 오차


def build(state, jobs, cfg):
    """작업 묶음과 클러스터 상태로부터 모델 데이터를 구성한다."""
    jobs = sorted(jobs, key=lambda j: j.queue_key)
    nodes = state.nodes
    feas = [[state.feasible(j, n)[0] for n in nodes] for j in jobs]
    res = sorted({k for j in jobs for k in j.requests})
    base = [sum(r.size for r in state.on_node[n.name] if r.accelerator_requests) for n in nodes]   # 이미 실행 중인 작업의 부하
    pairs = []                                  # (a, b, 통신 비용)
    for a, b in itertools.combinations(range(len(jobs)), 2):
        if jobs[a].comm_group and jobs[a].comm_group == jobs[b].comm_group:
            pairs.append((a, b, max(jobs[a].comm_cost, jobs[b].comm_cost)))
    beta = float((cfg.get("milp") or {}).get("commWeight", 1.0))
    big = sum(j.size for j in jobs) + sum(base) + beta * sum(c for _, _, c in pairs) + 1.0
    return {"jobs": jobs, "nodes": nodes, "feas": feas, "res": res, "base": base, "pairs": pairs, "beta": beta, "M": big,
            "free": [dict(state.free[n.name]) for n in nodes], "acc": [max(1, n.accelerator_total) for n in nodes]}


def evaluate(m, assign):
    """배치(assign[j] = 노드 번호 또는 None)의 목적함수 구성값."""
    loads = list(m["base"])
    for j, n in enumerate(assign):
        if n is not None:
            loads[n] += m["jobs"][j].size
    per = [loads[n] / m["acc"][n] for n in range(len(m["nodes"]))]
    comm = sum(c for a, b, c in m["pairs"] if assign[a] != assign[b])
    un = sum(1 for n in assign if n is None)
    L = max(per) if per else 0.0
    return {"max_load": L, "comm_cost": comm, "unassigned": un, "objective": L + m["beta"] * comm + m["M"] * un, "loads": per}


def satisfies(m, assign):
    """배치가 모델의 제약(배치 가능 노드, 노드 자원 용량)을 충족하는지 확인한다."""
    if len(assign) != len(m["jobs"]):
        return False
    used = [dict() for _ in m["nodes"]]
    for j, n in enumerate(assign):
        if n is None:
            continue
        if not (0 <= n < len(m["nodes"])) or not m["feas"][j][n]:
            return False
        for k, v in m["jobs"][j].requests.items():
            used[n][k] = used[n].get(k, 0) + v
    return all(v <= m["free"][n].get(k, 0) + TOL for n, u in enumerate(used) for k, v in u.items())


_HOOK = {"tie_break": None}


def set_tie_break(fn):
    """최적해가 복수일 때 하나를 선택하는 함수를 등록한다(확장 지점). None을 지정하면 해제한다.

    fn(model, assign) -> assign. 반환된 배치가 제약을 위반하거나 목적값이 최적값보다 크면 적용하지 않고
    솔버가 산출한 배치를 사용한다. 해당 기능은 이후 버전에서 공개할 예정이다.
    """
    _HOOK["tie_break"] = fn


def _ortools():
    try:
        from ortools.linear_solver import pywraplp
        return pywraplp
    except Exception:                       # 미설치 또는 로드 실패
        return None


def solve_ortools(m):
    """OR-Tools(SCIP, 미지원 시 CBC)로 모델의 최적해를 구한다."""
    pywraplp = _ortools()
    if pywraplp is None:
        raise RuntimeError("OR-Tools 없음")
    s = backend = None
    for backend in ("SCIP", "CBC"):
        s = pywraplp.Solver.CreateSolver(backend)
        if s:
            break
    if not s:
        raise RuntimeError("OR-Tools 솔버 백엔드 없음")
    J, N = range(len(m["jobs"])), range(len(m["nodes"]))
    x = {(j, n): s.BoolVar(f"x_{j}_{n}") for j in J for n in N if m["feas"][j][n]}
    L = s.NumVar(0, s.infinity(), "L")
    obj = [L]
    for j in J:
        row = [x[j, n] for n in N if (j, n) in x]
        if row:
            s.Add(sum(row) <= 1)
            obj.append(m["M"] * (1 - sum(row)))
        else:
            obj.append(m["M"])
    for n in N:
        for k in m["res"]:
            terms = [m["jobs"][j].requests.get(k, 0) * x[j, n] for j in J if (j, n) in x and m["jobs"][j].requests.get(k, 0)]
            if terms:
                s.Add(sum(terms) <= m["free"][n].get(k, 0))
        s.Add(L * m["acc"][n] >= m["base"][n] + sum(m["jobs"][j].size * x[j, n] for j in J if (j, n) in x))
    for a, b, c in m["pairs"]:
        z = s.NumVar(0, 1, f"z_{a}_{b}")
        for n in N:
            xa, xb = x.get((a, n), 0), x.get((b, n), 0)
            s.Add(z >= xa - xb)
            s.Add(z >= xb - xa)
        obj.append(m["beta"] * c * z)
    s.Minimize(sum(obj))
    params = pywraplp.MPSolverParameters()
    params.SetDoubleParam(pywraplp.MPSolverParameters.RELATIVE_MIP_GAP, 0.0)      # 상대 최적성 간격 0까지 풀이
    if s.Solve(params) != pywraplp.Solver.OPTIMAL:
        raise RuntimeError("OR-Tools 풀이 실패")
    assign = [next((n for n in N if (j, n) in x and x[j, n].solution_value() > 0.5), None) for j in J]
    return assign, f"Google OR-Tools ({backend})"


def solve_builtin(m):
    """내장 분기한정법: 작업을 순서대로 노드 또는 미배치에 할당하며 하한을 이용해 분기를 제거한다. 소규모 묶음의 최적해를 구한다."""
    J, N = len(m["jobs"]), len(m["nodes"])
    free = [dict(f) for f in m["free"]]
    loads = list(m["base"])
    assign = [None] * J
    best = {"val": float("inf"), "assign": None}

    def rec(j, un):
        bound = max((loads[n] / m["acc"][n] for n in range(N)), default=0.0) + m["M"] * un   # 남은 작업의 배치와 무관한 목적값 하한
        if bound >= best["val"] - TOL:
            return
        if j == J:
            v = evaluate(m, assign)["objective"]
            if v < best["val"] - TOL:
                best["val"], best["assign"] = v, list(assign)
            return
        job = m["jobs"][j]
        for n in range(N):
            if not m["feas"][j][n] or any(free[n].get(k, 0) + TOL < v for k, v in job.requests.items()):
                continue
            for k, v in job.requests.items():
                free[n][k] = free[n].get(k, 0) - v
            loads[n] += job.size
            assign[j] = n
            rec(j + 1, un)
            assign[j] = None
            loads[n] -= job.size
            for k, v in job.requests.items():
                free[n][k] += v
        rec(j + 1, un + 1)

    rec(0, 0)
    return best["assign"] or [None] * J, "내장 분기한정법"


def solve(m, solver="auto"):
    """모델을 푼다. solver: auto(OR-Tools 우선, 미설치 시 내장), ortools, builtin. 동점 해 선택 함수가 등록되어 있으면 적용한다."""
    if solver not in ("auto", "ortools", "builtin"):
        raise ValueError(f"알 수 없는 solver: {solver}")
    if solver == "builtin":
        assign, name = solve_builtin(m)
    else:
        try:
            assign, name = solve_ortools(m)
        except Exception:
            if solver == "ortools":
                raise
            assign, name = solve_builtin(m)
    fn = _HOOK["tie_break"]
    if fn is not None:
        best = evaluate(m, assign)["objective"]
        alt = fn(m, list(assign))
        if alt is not None and satisfies(m, alt) and evaluate(m, alt)["objective"] <= best + TOL:
            assign = list(alt)
    return assign, name


def allocate(state, jobs, cfg):
    m = build(state, jobs, cfg)
    t0 = time.perf_counter()
    assign, solver = solve(m, (cfg.get("milp") or {}).get("solver", "auto"))
    ms = (time.perf_counter() - t0) * 1000
    e = evaluate(m, assign)
    out = Allocation(KEY, meta={"solver": solver, "solve_ms": round(ms, 2),
                                "objective": round(e["max_load"] + m["beta"] * e["comm_cost"], 4),
                                "max_load": round(e["max_load"], 4), "comm_cost": e["comm_cost"], "unassigned": e["unassigned"],
                                "loads": {m["nodes"][n].name: round(v, 4) for n, v in enumerate(e["loads"])},
                                "variables": sum(sum(1 for f in row if f) for row in m["feas"]), "jobs": len(m["jobs"])})
    for j, n in enumerate(assign):
        job = m["jobs"][j]
        if n is None:
            reasons = [f"{nd.name}: {state.feasible(job, nd)[1]}" for k, nd in enumerate(m["nodes"]) if not m["feas"][j][k]]
            out.pending.append((job, "최적해에서 배치되지 않음" + (" (" + "; ".join(reasons) + ")" if reasons else " (자원 경합)")))
            continue
        node = m["nodes"][n]
        state.place(job, node)
        out.placements.append((job, node.name, {"rule": "MILP 최적해", "objective": out.meta["objective"],
                                                "max_load": out.meta["max_load"], "comm_cost": e["comm_cost"], "solver": solver}))
    return out

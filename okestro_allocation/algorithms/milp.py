# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2025-2026 OKESTRO AGI Co., Ltd. (오케스트로 AGI 주식회사)
"""MILP(혼합 정수 계획법) 기반 배치 최적화 알고리즘.

대기 중인 작업 묶음 전체를 한 번에 본다. 작업 j를 노드 n에 놓으면 1인 변수 x[j][n]으로

    최소화   L + β · Σ(통신 그룹이 같은 두 작업이 다른 노드에 놓이면 통신 비용) + M · (배치 못 한 작업 수)
    제약     작업마다 노드 하나 이하            Σn x[j][n] ≤ 1
             노드 자원 용량                     Σj 요청[j][r] · x[j][n] ≤ 여유[n][r]   (CPU, 메모리, AI반도체 수)
             배치 조건                          노드 선택자·AI반도체 종류·장치 메모리를 못 맞추는 (j, n)은 x[j][n] = 0
             L ≥ 노드 n의 AI반도체 1개당 작업 부하 = (기존 부하[n] + Σj 크기[j] · x[j][n]) / AI반도체 수[n]

를 푼다. 작업 크기·통신 비용·장치 메모리 제한을 함께 반영해, 가장 바쁜 노드의 부하를 최소로 만든다.
M은 (최대 부하 + 통신 비용)이 가질 수 있는 가장 큰 값보다 크게 잡아, 놓을 수 있는 작업은 반드시 놓게 한다.

모델은 내장 분기한정법으로 푼다.
"""
import itertools
import time

from ..model import Allocation

KEY = "milp"
NAME = "MILP 기반 배치 최적화"
SUMMARY = "작업 크기·통신 비용·장치 메모리 제한을 반영한 혼합 정수 계획 모델을 풀어 묶음 전체를 한 번에 배치한다"

TOL = 1e-7     # 목적함수 값이 같다고 보는 허용 오차


def build(state, jobs, cfg):
    """작업 묶음과 클러스터 상태로 모델 자료를 만든다."""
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
    """배치가 모델의 제약(배치 가능 노드, 노드 자원 용량)을 지키는가."""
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


def solve_builtin(m):
    """내장 분기한정법: 작업을 차례로 노드(또는 미배치)에 놓아 보며 하한으로 가지를 친다. 작은 묶음에서 최적해를 준다."""
    J, N = len(m["jobs"]), len(m["nodes"])
    free = [dict(f) for f in m["free"]]
    loads = list(m["base"])
    assign = [None] * J
    best = {"val": float("inf"), "assign": None}

    def rec(j, un):
        bound = max((loads[n] / m["acc"][n] for n in range(N)), default=0.0) + m["M"] * un   # 남은 작업을 어떻게 놓아도 이보다 작아지지 않는다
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
    """모델을 푼다. solver: auto, builtin."""
    if solver not in ("auto", "builtin"):
        raise ValueError(f"알 수 없는 solver: {solver}")
    return solve_builtin(m)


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

# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2025-2026 OKESTRO AGI Co., Ltd. (오케스트로 AGI 주식회사)
"""우선순위 기반 선점 알고리즘.

우선순위가 높은 작업부터 처리한다. 가용 자원이 있으면 여유 자원이 가장 많은 노드에 배치하고,
가용 자원이 없으면 해당 작업보다 우선순위가 낮은 실행 중 작업을 선점(퇴출)한 후 그 자원에 배치한다.
선점 대상은 우선순위가 가장 낮은 작업부터, 동일 우선순위에서는 가장 최근에 제출된 작업부터 선정한다.
선점 가능한 노드가 복수이면 (선점 작업 중 최고 우선순위, 선점 작업 수, 노드 이름)이 최소인 노드를 선택한다.
"""
from ..model import Allocation

KEY = "priority"
NAME = "우선순위 기반 선점"
SUMMARY = "우선순위가 높은 작업부터 배치하고, 자원 부족 시 하위 우선순위 작업을 선점한다"


def _spread_key(state, job, node):
    """작업 배치 후의 (AI반도체 사용률, CPU·메모리 평균 사용률, 노드 이름). 값이 작을수록 여유 자원이 많은 노드이다."""
    u = state.utilization(node, job.requests)
    return (round(u["accelerator"], 6), round((u["cpu"] + u["memory"]) / 2, 6), node.name)


def victims(state, job, node):
    """node에 job을 배치하기 위해 선점할 작업 목록을 반환한다. 선점으로도 자원이 부족하면 None을 반환한다."""
    cands = [v for v in state.on_node[node.name] if v.preemptible and v.priority < job.priority]
    cands.sort(key=lambda v: (v.priority, -(v.order or 0), v.name))      # 우선순위 오름차순, 동일 시 최근 제출 순
    free = state.free[node.name]
    need = {k: v - free.get(k, 0) for k, v in job.requests.items()}
    need = {k: v for k, v in need.items() if v > 1e-9}
    chosen = []
    for v in cands:
        if not need:
            break
        if not any(v.requests.get(k, 0) > 0 for k in need):
            continue          # 부족 자원을 사용하지 않는 작업은 선점 대상에서 제외
        chosen.append(v)
        need = {k: n - v.requests.get(k, 0) for k, n in need.items()}
        need = {k: n for k, n in need.items() if n > 1e-9}
    return chosen if not need else None


def allocate(state, jobs, cfg):
    out = Allocation(KEY)
    order = sorted(jobs, key=lambda j: (-j.priority,) + j.queue_key)
    for rank, job in enumerate(order, 1):
        static = [n for n in state.nodes if state.static_ok(job, n)[0]]
        cands = [n for n in static if state.fits(job, n)[0]]
        if cands:
            best = min(cands, key=lambda n: _spread_key(state, job, n))
            state.place(job, best)
            out.placements.append((job, best.name, {"rule": "여유 자원이 가장 많은 노드", "priority": job.priority, "rank": rank}))
            continue
        best = None
        for n in static:
            vs = victims(state, job, n)
            if vs is None:
                continue
            cost = (max(v.priority for v in vs), len(vs), n.name)
            if best is None or cost < best[0]:
                best = (cost, n, vs)
        if best is None:
            out.pending.append((job, f"자원 부족, 선점 가능한 하위 우선순위 작업 없음 (우선순위 {job.priority})"))
            continue
        _, node, vs = best
        for v in vs:
            state.remove(v)
            out.preemptions.append((v, job, f"우선순위 {v.priority} < {job.priority}"))
        state.place(job, node)
        out.placements.append((job, node.name, {"rule": "낮은 우선순위 작업 선점", "priority": job.priority, "rank": rank,
                                                "preempted": [{"job": v.name, "priority": v.priority} for v in vs]}))
    return out

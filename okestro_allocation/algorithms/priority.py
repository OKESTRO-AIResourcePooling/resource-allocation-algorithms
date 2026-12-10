# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2025-2026 OKESTRO AGI Co., Ltd. (오케스트로 AGI 주식회사)
"""우선순위 기반 선점 알고리즘.

우선순위가 높은 작업부터 본다. 빈 자원이 있으면 가장 여유 있는 노드에 놓고,
없으면 그 작업보다 우선순위가 낮은 실행 중 작업을 골라 내보낸(선점) 뒤 그 자리에 놓는다.
선점 대상은 우선순위가 가장 낮은 작업, 같으면 가장 나중에 제출된 작업부터 고른다.
선점할 노드가 여럿이면 (내보내는 작업 중 가장 높은 우선순위, 내보내는 작업 수, 노드 이름)이 가장 작은 노드를 고른다.
"""
from ..model import Allocation

KEY = "priority"
NAME = "우선순위 기반 선점"
SUMMARY = "우선순위가 높은 작업부터 놓고, 자원이 모자라면 우선순위가 낮은 작업을 선점한다"


def _spread_key(state, job, node):
    """작업을 놓은 뒤의 (AI반도체 사용률, CPU·메모리 평균 사용률, 이름). 작을수록 여유 있는 노드."""
    u = state.utilization(node, job.requests)
    return (round(u["accelerator"], 6), round((u["cpu"] + u["memory"]) / 2, 6), node.name)


def victims(state, job, node):
    """node에서 job을 놓기 위해 내보낼 작업 목록. 내보내도 모자라면 None."""
    cands = [v for v in state.on_node[node.name] if v.preemptible and v.priority < job.priority]
    cands.sort(key=lambda v: (v.priority, -(v.order or 0), v.name))      # 우선순위 낮은 것, 같으면 나중에 제출된 것부터
    free = state.free[node.name]
    need = {k: v - free.get(k, 0) for k, v in job.requests.items()}
    need = {k: v for k, v in need.items() if v > 1e-9}
    chosen = []
    for v in cands:
        if not need:
            break
        if not any(v.requests.get(k, 0) > 0 for k in need):
            continue          # 모자란 자원을 내주지 못하는 작업은 건드리지 않는다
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
            out.pending.append((job, f"자원 부족, 선점할 수 있는 더 낮은 우선순위 작업 없음 (우선순위 {job.priority})"))
            continue
        _, node, vs = best
        for v in vs:
            state.remove(v)
            out.preemptions.append((v, job, f"우선순위 {v.priority} < {job.priority}"))
        state.place(job, node)
        out.placements.append((job, node.name, {"rule": "낮은 우선순위 작업 선점", "priority": job.priority, "rank": rank,
                                                "preempted": [{"job": v.name, "priority": v.priority} for v in vs]}))
    return out

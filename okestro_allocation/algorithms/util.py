# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2025-2026 OKESTRO AGI Co., Ltd. (오케스트로 AGI 주식회사)
"""활용률 최대화 알고리즘 (가중 스코어링).

대기열 순서대로 작업을 하나씩 본다. 배치할 수 있는 노드마다 "이 작업을 놓은 뒤의 사용률"을
AI반도체·CPU·메모리 가중합으로 점수화하고, 점수가 가장 높은(가장 꽉 차는) 노드에 놓는다.
이미 쓰이는 노드부터 채워 빈 노드를 남기므로 클러스터의 자원 조각화가 줄어든다.

    점수(n, j) = 100 × (w_acc · U_acc(n, j) + w_cpu · U_cpu(n, j) + w_mem · U_mem(n, j))
    U_r(n, j) = (용량[n][r] − 여유[n][r] + 요청[j][r]) / 용량[n][r]
"""
from ..model import Allocation

KEY = "util"
NAME = "활용률 최대화 (가중 스코어링)"
SUMMARY = "배치 후 AI반도체·CPU·메모리 사용률의 가중합이 가장 높은 노드에 작업을 놓는다"

DEFAULT_WEIGHTS = {"accelerator": 0.6, "cpu": 0.2, "memory": 0.2}


def score(state, job, node, w):
    u = state.utilization(node, job.requests)
    return 100.0 * (w["accelerator"] * u["accelerator"] + w["cpu"] * u["cpu"] + w["memory"] * u["memory"])


def allocate(state, jobs, cfg):
    w = dict(DEFAULT_WEIGHTS, **(cfg.get("weights") or {}))
    out = Allocation(KEY, meta={"weights": w})
    for job in sorted(jobs, key=lambda j: j.queue_key):
        cands, why = [], []
        for n in state.nodes:
            ok, r = state.feasible(job, n)
            if ok:
                cands.append(n)
            else:
                why.append(f"{n.name}: {r}")
        if not cands:
            out.pending.append((job, "배치할 수 있는 노드 없음 (" + "; ".join(why) + ")"))
            continue
        scores = {n.name: round(score(state, job, n, w), 4) for n in cands}
        best = max(cands, key=lambda n: scores[n.name])      # 점수가 같으면 이름이 앞선 노드 (cands는 이름순)
        state.place(job, best)
        out.placements.append((job, best.name, {"rule": "최고 점수 노드", "score": scores[best.name], "scores": scores}))
    return out

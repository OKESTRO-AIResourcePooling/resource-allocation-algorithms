# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2025-2026 OKESTRO AGI Co., Ltd. (오케스트로 AGI 주식회사)
"""AI반도체(GPU·NPU) 자원할당 알고리즘: 활용률 최대화(가중 스코어링), MILP 기반 배치 최적화, 우선순위 기반 선점."""
from .algorithms import ALGORITHMS, BY_KEY, registry
from .model import Accelerator, Allocation, ClusterState, Job, Node

__version__ = "1.0.0"
__all__ = ["Accelerator", "Allocation", "ClusterState", "Job", "Node", "ALGORITHMS", "BY_KEY", "registry", "allocate"]


def allocate(algorithm, nodes, jobs, running=None, config=None):
    """알고리즘 하나로 작업들을 배치한다.

    algorithm: "util" | "milp" | "priority"
    nodes: Node 목록, jobs: 배치할 Job 목록, running: 이미 실행 중인 Job 목록(node가 채워져 있어야 한다)
    config: {"weights": {...}, "milp": {"commWeight": β, "solver": "auto|ortools|builtin"}}
    돌려준 Allocation에 배치·선점·대기 결과와 결정 근거가 들어 있다. 입력 Job의 node 값은 결과에 맞게 바뀐다.
    """
    from .algorithms import get
    state = ClusterState(nodes, running)
    return get(algorithm).allocate(state, list(jobs), config or {})

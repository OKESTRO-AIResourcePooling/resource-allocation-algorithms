# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2025-2026 OKESTRO AGI Co., Ltd. (오케스트로 AGI 주식회사)
"""자원할당 알고리즘의 클러스터 상태 모델.

노드(AI반도체·CPU·메모리 용량), 작업(자원 요청, 우선순위, 부하 크기, 통신 그룹) 및 알고리즘 수행 중
여유 자원을 갱신하는 상태 객체(ClusterState)를 정의한다. 실행 환경(Kubernetes 등)과 독립적으로 구성되어
제어 평면의 종류와 관계없이 동일한 계산을 적용할 수 있다.

자원 수량의 단위는 호출자가 정의한다. 예제는 CPU 코어 수, 메모리 GiB, AI반도체 개수를 단위로 사용한다.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

CPU = "cpu"
MEMORY = "memory"
BASIC_RESOURCES = (CPU, MEMORY)
EPS = 1e-9          # 자원 수량 비교 허용 오차


@dataclass
class Accelerator:
    """노드에 장착된 AI반도체 한 종류. resource는 작업의 자원 요청에 사용하는 리소스 이름이다(예: nvidia.com/gpu)."""
    resource: str
    count: int
    kind: str = "GPU"                       # GPU, NPU 등 표시용 구분
    memory_gib: Optional[float] = None      # 장치당 메모리. 미상이면 None(메모리 조건 검사 생략)


@dataclass
class Node:
    name: str
    cpu: float
    memory: float
    accelerators: List[Accelerator] = field(default_factory=list)
    labels: Dict[str, str] = field(default_factory=dict)
    ready: bool = True                      # 미준비 노드에는 배치하지 않는다
    schedulable: bool = True                # 배치 중지(유지보수 등) 노드에는 배치하지 않는다

    @property
    def capacity(self) -> Dict[str, float]:
        cap = {CPU: self.cpu, MEMORY: self.memory}
        for a in self.accelerators:
            cap[a.resource] = cap.get(a.resource, 0) + a.count
        return cap

    @property
    def accelerator_total(self) -> int:
        return sum(a.count for a in self.accelerators)

    def accelerator(self, resource: str) -> Optional[Accelerator]:
        return next((a for a in self.accelerators if a.resource == resource), None)


@dataclass
class Job:
    """배치 대상 작업 또는 실행 중인 작업.

    requests: 자원 이름별 요청량 (cpu, memory, AI반도체 리소스 이름).
    size: 작업 부하 크기(연산량의 상대값). MILP 모델의 노드 부하 계산에 사용한다.
    gpu_memory_gib: 장치당 필요 메모리. 장치 메모리가 이보다 작은 노드에는 배치하지 않는다.
    comm_group·comm_cost: 동일 통신 그룹의 작업이 서로 다른 노드에 배치될 때 발생하는 통신 비용.
    order: 제출 순서(값이 작을수록 우선). 0이면 순서 정보가 없는 것으로 보고 후순위로 처리한다.
    node: 실행 중인 작업의 배치 노드 이름.
    preemptible: 우선순위 선점 대상 허용 여부.
    """
    name: str
    requests: Dict[str, float]
    priority: int = 0
    size: float = 1.0
    gpu_memory_gib: float = 0.0
    comm_group: Optional[str] = None
    comm_cost: float = 1.0
    order: int = 0
    node_selector: Dict[str, str] = field(default_factory=dict)
    node: Optional[str] = None
    preemptible: bool = True

    @property
    def accelerator_requests(self) -> Dict[str, float]:
        return {k: v for k, v in self.requests.items() if k not in BASIC_RESOURCES and v > 0}

    @property
    def queue_key(self) -> Tuple:
        """대기열 순서: 제출 순서 → 이름."""
        return (self.order or 10**9, self.name)


class ClusterState:
    """알고리즘 수행에 사용하는 상태 객체. 배치 및 회수 시 노드별 여유 자원을 갱신한다."""

    def __init__(self, nodes: List[Node], running: Optional[List[Job]] = None):
        self.nodes = sorted(nodes, key=lambda n: n.name)
        self.by_name = {n.name: n for n in self.nodes}
        if len(self.by_name) != len(self.nodes):
            raise ValueError("노드 이름이 중복된다")
        self.free = {n.name: dict(n.capacity) for n in self.nodes}
        self.on_node: Dict[str, List[Job]] = {n.name: [] for n in self.nodes}
        for job in running or []:
            if job.node not in self.by_name:
                raise ValueError(f"실행 중 작업 {job.name}의 노드 {job.node!r}가 존재하지 않는다")
            self.place(job, self.by_name[job.node])

    # ---- 배치 가능 조건 (모든 알고리즘 공통) ----
    def static_ok(self, job: Job, node: Node) -> Tuple[bool, str]:
        """노드 상태·노드 선택자·AI반도체 종류·장치 메모리 조건(여유 자원과 무관한 조건)을 확인한다. (ok, 사유)"""
        if not node.ready:
            return False, "노드 준비 안 됨"
        if not node.schedulable:
            return False, "배치 중지 노드"
        for k, v in job.node_selector.items():
            if node.labels.get(k) != v:
                return False, f"노드 선택자 {k}"
        for res in job.accelerator_requests:
            a = node.accelerator(res)
            if a is None:
                return False, f"{res} 없음"
            if job.gpu_memory_gib and a.memory_gib is not None and a.memory_gib + EPS < job.gpu_memory_gib:
                return False, f"{a.kind} 메모리 부족({a.memory_gib:g}GiB < {job.gpu_memory_gib:g}GiB)"
        return True, ""

    def fits(self, job: Job, node: Node) -> Tuple[bool, str]:
        """노드의 현재 여유 자원으로 작업 요청을 충족할 수 있는지 확인한다."""
        f = self.free[node.name]
        for k, v in job.requests.items():
            if f.get(k, 0) + EPS < v:
                return False, f"{k} 부족"
        return True, ""

    def feasible(self, job: Job, node: Node) -> Tuple[bool, str]:
        ok, why = self.static_ok(job, node)
        return (ok, why) if not ok else self.fits(job, node)

    # ---- 상태 갱신 ----
    def place(self, job: Job, node: Node) -> None:
        f = self.free[node.name]
        for k, v in job.requests.items():
            f[k] = f.get(k, 0) - v
        job.node = node.name
        self.on_node[node.name].append(job)

    def remove(self, job: Job) -> None:
        f = self.free[job.node]
        for k, v in job.requests.items():
            f[k] = f.get(k, 0) + v
        self.on_node[job.node] = [j for j in self.on_node[job.node] if j is not job]
        job.node = None

    def utilization(self, node: Node, extra: Optional[Dict[str, float]] = None) -> Dict[str, float]:
        """extra 요청을 추가 배치했을 때의 사용률(AI반도체, CPU, 메모리, 0~1)."""
        cap, f, ex = node.capacity, self.free[node.name], extra or {}
        used = lambda k: cap.get(k, 0) - f.get(k, 0) + ex.get(k, 0)
        acc_keys = [a.resource for a in node.accelerators]
        acc_total = sum(cap[k] for k in set(acc_keys))
        acc_used = sum(used(k) for k in set(acc_keys))
        return {"accelerator": acc_used / acc_total if acc_total else 0.0,
                "cpu": used(CPU) / cap[CPU] if cap.get(CPU) else 0.0,
                "memory": used(MEMORY) / cap[MEMORY] if cap.get(MEMORY) else 0.0}


@dataclass
class Allocation:
    """알고리즘 1회 수행 결과."""
    algorithm: str
    placements: List[Tuple[Job, str, dict]] = field(default_factory=list)     # (작업, 노드 이름, 결정 근거)
    preemptions: List[Tuple[Job, Job, str]] = field(default_factory=list)     # (선점된 작업, 대신 배치된 작업, 사유)
    pending: List[Tuple[Job, str]] = field(default_factory=list)              # (미배치 작업, 사유)
    meta: dict = field(default_factory=dict)

    def node_of(self, job_name: str) -> Optional[str]:
        return next((n for j, n, _ in self.placements if j.name == job_name), None)

    def to_dict(self) -> dict:
        return {"algorithm": self.algorithm,
                "placements": [{"job": j.name, "node": n, **info} for j, n, info in self.placements],
                "preemptions": [{"job": v.name, "priority": v.priority, "by": b.name, "reason": r} for v, b, r in self.preemptions],
                "pending": [{"job": j.name, "reason": r} for j, r in self.pending],
                "meta": self.meta}

# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2025-2026 OKESTRO AGI Co., Ltd. (오케스트로 AGI 주식회사)
"""JSON 입력 처리. 입력 형식은 examples/cluster.json을 참고한다."""
import json

from .model import Accelerator, Job, Node

_JOB_KEYS = {"name", "requests", "priority", "size", "gpu_memory_gib", "comm_group", "comm_cost", "order",
             "node_selector", "node", "preemptible"}


def node_from(d):
    for k in ("cpu", "memory"):
        if float(d[k]) < 0:
            raise ValueError(f"노드 {d['name']!r}의 {k} 용량이 음수이다: {d[k]}")
    for a in d.get("accelerators", []):
        if int(a["count"]) < 0:
            raise ValueError(f"노드 {d['name']!r}의 {a['resource']} 개수가 음수이다: {a['count']}")
    accs = [Accelerator(a["resource"], int(a["count"]), a.get("kind", "GPU"), a.get("memory_gib")) for a in d.get("accelerators", [])]
    return Node(d["name"], float(d["cpu"]), float(d["memory"]), accs, dict(d.get("labels", {})),
                bool(d.get("ready", True)), bool(d.get("schedulable", True)))


def job_from(d):
    unknown = set(d) - _JOB_KEYS
    if unknown:
        raise ValueError(f"작업 {d.get('name')!r}에 알 수 없는 항목: {', '.join(sorted(unknown))}")
    kw = {k: v for k, v in d.items() if k in _JOB_KEYS}
    kw["requests"] = {k: float(v) for k, v in d["requests"].items()}
    negative = sorted(k for k, v in kw["requests"].items() if v < 0)
    if negative:
        raise ValueError(f"작업 {d.get('name')!r}의 요구량이 음수이다: {', '.join(negative)}")
    return Job(**kw)


def _check_unique(kind, names):
    seen, dup = set(), []
    for n in names:
        if n in seen and n not in dup:
            dup.append(n)
        seen.add(n)
    if dup:
        raise ValueError(f"{kind} 이름이 중복된다: {', '.join(map(str, dup))}")


def load(path):
    """(nodes, running, jobs, config)

    노드·작업 이름 중복, 음수 용량·요구량, 존재하지 않는 노드를 가리키는 실행 중 작업은 ValueError로 거부한다.
    """
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    nodes = [node_from(x) for x in d["nodes"]]
    running = [job_from(x) for x in d.get("running", [])]
    jobs = [job_from(x) for x in d.get("jobs", [])]
    _check_unique("노드", [n.name for n in nodes])
    _check_unique("작업", [j.name for j in running + jobs])
    names = {n.name for n in nodes}
    for j in running:
        if j.node is None:
            raise ValueError(f"실행 중 작업 {j.name!r}에 배치 노드(node)가 없다")
        if j.node not in names:
            raise ValueError(f"실행 중 작업 {j.name!r}이 존재하지 않는 노드 {j.node!r}를 가리킨다")
    return nodes, running, jobs, d.get("config", {})

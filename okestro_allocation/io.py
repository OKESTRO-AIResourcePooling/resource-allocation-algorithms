# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2025-2026 OKESTRO AGI Co., Ltd. (오케스트로 AGI 주식회사)
"""JSON 입력 처리. 입력 형식은 examples/cluster.json을 참고한다."""
import json

from .model import Accelerator, Job, Node

_JOB_KEYS = {"name", "requests", "priority", "size", "gpu_memory_gib", "comm_group", "comm_cost", "order",
             "node_selector", "node", "preemptible"}


def node_from(d):
    accs = [Accelerator(a["resource"], int(a["count"]), a.get("kind", "GPU"), a.get("memory_gib")) for a in d.get("accelerators", [])]
    return Node(d["name"], float(d["cpu"]), float(d["memory"]), accs, dict(d.get("labels", {})),
                bool(d.get("ready", True)), bool(d.get("schedulable", True)))


def job_from(d):
    unknown = set(d) - _JOB_KEYS
    if unknown:
        raise ValueError(f"작업 {d.get('name')!r}에 알 수 없는 항목: {', '.join(sorted(unknown))}")
    kw = {k: v for k, v in d.items() if k in _JOB_KEYS}
    kw["requests"] = {k: float(v) for k, v in d["requests"].items()}
    return Job(**kw)


def load(path):
    """(nodes, running, jobs, config)"""
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    nodes = [node_from(x) for x in d["nodes"]]
    running = [job_from(x) for x in d.get("running", [])]
    jobs = [job_from(x) for x in d.get("jobs", [])]
    return nodes, running, jobs, d.get("config", {})

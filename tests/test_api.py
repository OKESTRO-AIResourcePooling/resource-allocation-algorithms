# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2025-2026 OKESTRO AGI Co., Ltd. (오케스트로 AGI 주식회사)
import copy
import json
import os
import re

import pytest

import okestro_allocation as oa
from okestro_allocation.__main__ import main
from okestro_allocation.io import load

EXAMPLE = os.path.join(os.path.dirname(__file__), os.pardir, "examples", "cluster.json")
PREEMPTION = os.path.join(os.path.dirname(EXAMPLE), "preemption.json")


def test_registry():
    assert [r["key"] for r in oa.registry()] == ["util", "milp", "priority"]
    with pytest.raises(KeyError):
        oa.allocate("nope", [], [])


def test_example_results():
    nodes, running, jobs, cfg = load(EXAMPLE)
    res = {k: oa.allocate(k, copy.deepcopy(nodes), copy.deepcopy(jobs), copy.deepcopy(running), cfg) for k in oa.BY_KEY}
    # 활용률 최대화·MILP: urgent-eval(GPU 4개, 장치 메모리 40GiB)은 배치 가능한 노드가 없어 대기한다
    assert [j.name for j, _ in res["util"].pending] == ["urgent-eval"]
    assert [j.name for j, _ in res["milp"].pending] == ["urgent-eval"]
    assert res["milp"].meta["comm_cost"] == 0
    # 우선순위 선점: urgent-eval이 우선 배치되고, 하위 우선순위의 batch-old가 선점된다
    pr = res["priority"]
    assert pr.node_of("urgent-eval") == "gpu-a" and not pr.pending
    assert [v.name for v, _, _ in pr.preemptions] == ["batch-old"]


def test_preemption_example():
    nodes, running, jobs, cfg = load(PREEMPTION)
    out = oa.allocate("priority", nodes, jobs, running, cfg)
    # 제출 순서와 무관하게 우선순위 순으로 처리한다
    assert [(j.name, n) for j, n, _ in out.placements] == [("urgent-tune", "gpu-a"), ("llm-train", "gpu-b")]
    # batch-1은 동일 우선순위의 batch-0보다 늦게 제출되었고, data-export는 우선순위가 가장 낮으나 선점 불가이다
    assert [(v.name, by.name) for v, by, _ in out.preemptions] == [("batch-1", "urgent-tune"), ("vision-train", "llm-train")]
    # 실행 중 작업과 우선순위가 같은 작업은 선점하지 않고 대기한다
    assert [j.name for j, _ in out.pending] == ["nightly-eval"]


@pytest.mark.parametrize("key", ["util", "milp"])
def test_preemption_example_without_preemption(key):
    nodes, running, jobs, cfg = load(PREEMPTION)
    out = oa.allocate(key, nodes, jobs, running, cfg)
    assert not out.placements and not out.preemptions and len(out.pending) == 3


def test_cli_text(capsys):
    assert main([EXAMPLE]) == 0
    out = capsys.readouterr().out
    assert "[util]" in out and "[milp]" in out and "[priority]" in out and "선점됨" in out


def test_cli_json(capsys):
    assert main([EXAMPLE, "-a", "milp", "-a", "priority", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert [d["algorithm"] for d in data] == ["milp", "priority"]
    assert data[1]["preemptions"][0]["job"] == "batch-old"


def test_unknown_job_field_is_rejected(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"nodes": [], "jobs": [{"name": "j", "requests": {}, "gpus": 1}]}))
    with pytest.raises(ValueError):
        load(str(p))


def _write(tmp_path, data):
    p = tmp_path / "c.json"
    p.write_text(json.dumps(data))
    return str(p)


NODE = {"name": "n1", "cpu": 8, "memory": 32, "accelerators": [{"resource": "nvidia.com/gpu", "count": 2}]}


@pytest.mark.parametrize("data, needle", [
    ({"nodes": [NODE, NODE]}, "노드 이름이 중복"),
    ({"nodes": [NODE], "running": [{"name": "a", "requests": {}, "node": "n1"}],
      "jobs": [{"name": "a", "requests": {}}]}, "작업 이름이 중복"),
    ({"nodes": [NODE], "jobs": [{"name": "j", "requests": {"cpu": -1}}]}, "요구량이 음수"),
    ({"nodes": [dict(NODE, memory=-4)]}, "memory 용량이 음수"),
    ({"nodes": [dict(NODE, accelerators=[{"resource": "nvidia.com/gpu", "count": -1}])]}, "개수가 음수"),
    ({"nodes": [NODE], "running": [{"name": "r", "requests": {}, "node": "n9"}]}, "존재하지 않는 노드 'n9'"),
    ({"nodes": [NODE], "running": [{"name": "r", "requests": {}}]}, "배치 노드(node)가 없다"),
])
def test_invalid_input_is_rejected_with_reason(tmp_path, data, needle):
    with pytest.raises(ValueError, match=re.escape(needle)):
        load(_write(tmp_path, data))


def test_zero_requests_and_capacity_are_accepted(tmp_path):
    nodes, running, jobs, _ = load(_write(tmp_path, {
        "nodes": [dict(NODE, cpu=0)], "jobs": [{"name": "j", "requests": {"cpu": 0}}]}))
    assert nodes[0].cpu == 0 and jobs[0].requests == {"cpu": 0.0}

# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2025-2026 OKESTRO AGI Co., Ltd. (오케스트로 AGI 주식회사)
import copy
import json
import os

import pytest

import okestro_allocation as oa
from okestro_allocation.__main__ import main
from okestro_allocation.io import load

EXAMPLE = os.path.join(os.path.dirname(__file__), os.pardir, "examples", "cluster.json")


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

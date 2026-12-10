# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2025-2026 OKESTRO AGI Co., Ltd. (오케스트로 AGI 주식회사)
import pytest

from okestro_allocation import ClusterState
from okestro_allocation.algorithms import util
from conftest import GPU, gpu_job, gpu_node


def run(nodes, jobs, running=None, cfg=None):
    return util.allocate(ClusterState(nodes, running), jobs, cfg or {})


def test_score_formula():
    n = gpu_node("n", count=4, cpu=10, memory=100)
    st = ClusterState([n])
    s = util.score(st, gpu_job("j", gpus=2, cpu=5, memory=25), n, util.DEFAULT_WEIGHTS)
    assert s == pytest.approx(100 * (0.6 * 0.5 + 0.2 * 0.5 + 0.2 * 0.25))


def test_prefers_the_node_that_becomes_fullest():
    # 사용 중인 노드를 우선 채워 유휴 노드를 확보한다
    nodes = [gpu_node("a"), gpu_node("b")]
    out = run(nodes, [gpu_job("new", gpus=2)], running=[gpu_job("r", gpus=4, node="b")])
    assert out.node_of("new") == "b"
    assert out.placements[0][2]["scores"]["b"] > out.placements[0][2]["scores"]["a"]


def test_ties_go_to_the_first_node_by_name():
    out = run([gpu_node("b"), gpu_node("a")], [gpu_job("j")])
    assert out.node_of("j") == "a"


def test_queue_order_and_packing():
    nodes = [gpu_node("a", count=4), gpu_node("b", count=4)]
    jobs = [gpu_job("second", gpus=2, order=2), gpu_job("first", gpus=2, order=1), gpu_job("third", gpus=2, order=3)]
    out = run(nodes, jobs)
    assert [j.name for j, _, _ in out.placements] == ["first", "second", "third"]
    assert [out.node_of(x) for x in ("first", "second", "third")] == ["a", "a", "b"]


def test_weights_change_the_choice():
    # a는 GPU 사용률, b는 CPU 사용률이 더 높아진다
    nodes = [gpu_node("a", count=2, cpu=100), gpu_node("b", count=8, cpu=10)]
    job = lambda: gpu_job("j", gpus=1, cpu=5, memory=0)
    assert run(nodes, [job()]).node_of("j") == "a"
    cpu_heavy = {"weights": {"accelerator": 0.1, "cpu": 0.8, "memory": 0.1}}
    assert run([gpu_node("a", count=2, cpu=100), gpu_node("b", count=8, cpu=10)], [job()], cfg=cpu_heavy).node_of("j") == "b"


def test_pending_lists_reasons(cluster):
    out = run(cluster, [gpu_job("big", gpus=16)])
    assert not out.placements
    job, why = out.pending[0]
    assert job.name == "big" and "gpu-a" in why and "npu-a" in why

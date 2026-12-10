# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2025-2026 OKESTRO AGI Co., Ltd. (오케스트로 AGI 주식회사)
import itertools
import random

import pytest

from okestro_allocation import ClusterState, Job
from okestro_allocation.algorithms import milp
from conftest import GPU, gpu_job, gpu_node, npu_node

HAS_ORTOOLS = milp._ortools() is not None


def model(nodes, jobs, running=None, cfg=None):
    return milp.build(ClusterState(nodes, running), jobs, cfg or {})


def brute_force_optimum(m):
    """전수 탐색으로 제약을 충족하는 배치의 최소 목적값을 구한다(소규모 묶음 검증용)."""
    choices = [list(range(len(m["nodes"]))) + [None]] * len(m["jobs"])
    return min(milp.evaluate(m, list(a))["objective"] for a in itertools.product(*choices) if milp.satisfies(m, list(a)))


def random_instance(rng):
    nodes = [gpu_node(f"n{i}", count=rng.choice([2, 4, 8]), mem_gib=rng.choice([24, 80]), cpu=rng.choice([16, 32]))
             for i in range(rng.randint(2, 3))]
    jobs = [gpu_job(f"j{k}", gpus=rng.choice([1, 2, 4]), cpu=rng.choice([2, 4, 8]), size=rng.choice([1, 2, 4]),
                    gpu_memory_gib=rng.choice([0, 0, 40]), comm_group=rng.choice([None, "g"]), comm_cost=rng.choice([1, 3]),
                    order=k + 1)
            for k in range(rng.randint(2, 5))]
    running = [gpu_job("r", gpus=1, size=2, node="n0")] if rng.random() < 0.5 else []
    return nodes, jobs, running


def test_minimises_the_busiest_node_load():
    nodes = [gpu_node("a", count=4), gpu_node("b", count=4)]
    out = milp.allocate(ClusterState(nodes), [gpu_job(f"j{i}", size=2, order=i + 1) for i in range(4)], {"milp": {"solver": "builtin"}})
    assert sorted(out.node_of(f"j{i}") for i in range(4)).count("a") == 2
    assert out.meta["max_load"] == pytest.approx(1.0)


def test_existing_load_counts_per_accelerator():
    nodes = [gpu_node("a", count=4), gpu_node("b", count=4)]
    out = milp.allocate(ClusterState(nodes, [gpu_job("r", size=8, node="a")]), [gpu_job("j", size=2)], {"milp": {"solver": "builtin"}})
    assert out.node_of("j") == "b"


def test_communication_cost_keeps_a_group_together():
    nodes = [gpu_node("a", count=4), gpu_node("b", count=4)]
    jobs = [gpu_job("w0", size=1, comm_group="g", comm_cost=5, order=1), gpu_job("w1", size=1, comm_group="g", comm_cost=5, order=2)]
    out = milp.allocate(ClusterState(nodes), jobs, {"milp": {"solver": "builtin"}})
    assert out.node_of("w0") == out.node_of("w1")
    assert out.meta["comm_cost"] == 0
    # 통신 가중치가 0이면 부하 분산 배치가 유리하다
    jobs = [gpu_job("w0", size=1, comm_group="g", comm_cost=5, order=1), gpu_job("w1", size=1, comm_group="g", comm_cost=5, order=2)]
    out = milp.allocate(ClusterState(nodes), jobs, {"milp": {"solver": "builtin", "commWeight": 0}})
    assert out.node_of("w0") != out.node_of("w1")


def test_device_memory_limit_excludes_small_gpus():
    nodes = [gpu_node("small", count=8, mem_gib=24), gpu_node("large", count=2, mem_gib=80)]
    out = milp.allocate(ClusterState(nodes), [gpu_job("big", gpu_memory_gib=40)], {"milp": {"solver": "builtin"}})
    assert out.node_of("big") == "large"


def test_places_as_many_jobs_as_possible():
    # GPU 4개 작업을 배치하면 GPU 2개 작업 두 개를 배치할 수 없으므로 후자를 선택한다
    nodes = [gpu_node("a", count=4)]
    jobs = [gpu_job("big", gpus=4, order=1), gpu_job("s0", gpus=2, order=2), gpu_job("s1", gpus=2, order=3)]
    out = milp.allocate(ClusterState(nodes), jobs, {"milp": {"solver": "builtin"}})
    assert {j.name for j, _, _ in out.placements} == {"s0", "s1"}
    assert [j.name for j, _ in out.pending] == ["big"]


def test_mixed_accelerators():
    nodes = [gpu_node("g"), npu_node("n")]
    jobs = [gpu_job("gj"), Job("nj", {"cpu": 1, "memory": 1, "rebellions.ai/ATOM": 1})]
    out = milp.allocate(ClusterState(nodes), jobs, {"milp": {"solver": "builtin"}})
    assert (out.node_of("gj"), out.node_of("nj")) == ("g", "n")


@pytest.mark.parametrize("seed", range(40))
def test_builtin_solver_reaches_the_optimum(seed):
    nodes, jobs, running = random_instance(random.Random(seed))
    m = model(nodes, jobs, running)
    assign, _ = milp.solve(m, "builtin")
    assert milp.satisfies(m, assign)
    assert milp.evaluate(m, assign)["objective"] == pytest.approx(brute_force_optimum(m))


@pytest.mark.skipif(not HAS_ORTOOLS, reason="OR-Tools 없음")
@pytest.mark.parametrize("seed", range(40))
def test_ortools_and_builtin_agree_on_the_optimum(seed):
    nodes, jobs, running = random_instance(random.Random(seed))
    m = model(nodes, jobs, running)
    a1, name = milp.solve(m, "ortools")
    a2, _ = milp.solve(m, "builtin")
    assert name.startswith("Google OR-Tools")
    assert milp.satisfies(m, a1)
    assert milp.evaluate(m, a1)["objective"] == pytest.approx(milp.evaluate(m, a2)["objective"], abs=1e-6)


def test_auto_falls_back_to_builtin(monkeypatch):
    monkeypatch.setattr(milp, "_ortools", lambda: None)
    m = model([gpu_node("a")], [gpu_job("j")])
    assert milp.solve(m, "auto")[1] == "내장 분기한정법"
    with pytest.raises(RuntimeError):
        milp.solve(m, "ortools")
    with pytest.raises(ValueError):
        milp.solve(m, "nope")

# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2025-2026 OKESTRO AGI Co., Ltd. (오케스트로 AGI 주식회사)
from okestro_allocation import ClusterState
from okestro_allocation.algorithms import priority
from conftest import GPU, gpu_job, gpu_node


def run(nodes, jobs, running=None):
    return priority.allocate(ClusterState(nodes, running), jobs, {})


def test_higher_priority_is_placed_first():
    out = run([gpu_node("a", count=2)], [gpu_job("low", gpus=2, priority=1, order=1), gpu_job("high", gpus=2, priority=9, order=2)])
    assert [j.name for j, _, _ in out.placements] == ["high"]
    assert [j.name for j, _ in out.pending] == ["low"]


def test_spreads_to_the_node_with_most_room():
    nodes = [gpu_node("a", count=4), gpu_node("b", count=4)]
    out = run(nodes, [gpu_job("j")], running=[gpu_job("r", gpus=2, node="a")])
    assert out.node_of("j") == "b"


def test_preempts_lowest_priority_then_latest_submitted():
    nodes = [gpu_node("a", count=4)]
    running = [gpu_job("p5-early", gpus=2, priority=5, order=1, node="a"),
               gpu_job("p5-late", gpus=2, priority=5, order=2, node="a")]
    out = run(nodes, [gpu_job("urgent", gpus=2, priority=10, order=3)], running)
    assert out.node_of("urgent") == "a"
    assert [v.name for v, _, _ in out.preemptions] == ["p5-late"]

    running = [gpu_job("p3", gpus=2, priority=3, order=1, node="a"), gpu_job("p5", gpus=2, priority=5, order=2, node="a")]
    out = run([gpu_node("a", count=4)], [gpu_job("urgent", gpus=2, priority=10, order=3)], running)
    assert [v.name for v, _, _ in out.preemptions] == ["p3"]


def test_never_preempts_equal_or_higher_priority():
    running = [gpu_job("same", gpus=4, priority=10, node="a")]
    out = run([gpu_node("a", count=4)], [gpu_job("new", gpus=1, priority=10)], running)
    assert not out.preemptions and out.pending[0][0].name == "new"


def test_respects_non_preemptible_jobs():
    running = [gpu_job("pinned", gpus=4, priority=1, node="a", preemptible=False)]
    out = run([gpu_node("a", count=4)], [gpu_job("new", gpus=1, priority=10)], running)
    assert not out.placements and not out.preemptions


def test_only_jobs_holding_the_missing_resource_are_preempted():
    # GPU가 부족하므로 GPU를 사용하지 않는 작업은 선점하지 않는다
    running = [gpu_job("cpu-only", gpus=0, cpu=4, priority=1, order=2, node="a"),
               gpu_job("gpu-user", gpus=4, priority=2, order=1, node="a")]
    out = run([gpu_node("a", count=4)], [gpu_job("new", gpus=2, priority=10)], running)
    assert [v.name for v, _, _ in out.preemptions] == ["gpu-user"]


def test_prefers_the_node_needing_lower_priority_victims():
    nodes = [gpu_node("a", count=2), gpu_node("b", count=2)]
    running = [gpu_job("ra", gpus=2, priority=7, node="a"), gpu_job("rb", gpus=2, priority=3, node="b")]
    out = run(nodes, [gpu_job("new", gpus=2, priority=10)], running)
    assert out.node_of("new") == "b" and out.preemptions[0][0].name == "rb"
    assert out.preemptions[0][0].node is None


def test_preempted_capacity_is_returned():
    nodes = [gpu_node("a", count=4)]
    st = ClusterState(nodes, [gpu_job("old", gpus=4, priority=1, node="a")])
    priority.allocate(st, [gpu_job("new", gpus=3, priority=5)], {})
    assert st.free["a"][GPU] == 1

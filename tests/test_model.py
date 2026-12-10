# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2025-2026 OKESTRO AGI Co., Ltd. (오케스트로 AGI 주식회사)
import pytest

from okestro_allocation import ClusterState, Job
from conftest import GPU, NPU, gpu_job, gpu_node, npu_node


def test_capacity_and_free(cluster):
    st = ClusterState(cluster)
    assert [n.name for n in st.nodes] == ["gpu-a", "gpu-b", "npu-a"]
    assert st.free["gpu-a"] == {"cpu": 64, "memory": 512, GPU: 8}
    assert st.by_name["npu-a"].accelerator_total == 4


def test_running_jobs_take_capacity(cluster):
    st = ClusterState(cluster, [gpu_job("r", gpus=3, node="gpu-a")])
    assert st.free["gpu-a"][GPU] == 5
    assert [j.name for j in st.on_node["gpu-a"]] == ["r"]


def test_running_job_on_unknown_node_is_rejected(cluster):
    with pytest.raises(ValueError):
        ClusterState(cluster, [gpu_job("r", node="nope")])


@pytest.mark.parametrize("job,node,reason", [
    (gpu_job("j"), npu_node("n"), "없음"),
    (gpu_job("j", gpu_memory_gib=40), gpu_node("n", mem_gib=24), "메모리 부족"),
    (gpu_job("j", node_selector={"zone": "a"}), gpu_node("n", labels={"zone": "b"}), "노드 선택자"),
    (gpu_job("j"), gpu_node("n", ready=False), "준비 안 됨"),
    (gpu_job("j"), gpu_node("n", schedulable=False), "배치 중지"),
])
def test_static_conditions(job, node, reason):
    ok, why = ClusterState([node]).static_ok(job, node)
    assert not ok and reason in why


def test_fits_and_feasible():
    n = gpu_node("n", count=2)
    st = ClusterState([n])
    assert st.feasible(gpu_job("a", gpus=2), n) == (True, "")
    ok, why = st.feasible(gpu_job("b", gpus=3), n)
    assert not ok and GPU in why


def test_place_remove_roundtrip(cluster):
    st = ClusterState(cluster)
    j = gpu_job("j", gpus=2, cpu=8, memory=32)
    st.place(j, st.by_name["gpu-a"])
    assert j.node == "gpu-a" and st.free["gpu-a"] == {"cpu": 56, "memory": 480, GPU: 6}
    st.remove(j)
    assert j.node is None and st.free["gpu-a"] == {"cpu": 64, "memory": 512, GPU: 8}


def test_utilization_with_extra():
    n = gpu_node("n", count=4, cpu=10, memory=100)
    st = ClusterState([n], [gpu_job("r", gpus=1, cpu=2, memory=10, node="n")])
    u = st.utilization(n, {"cpu": 3, "memory": 40, GPU: 1})
    assert u == pytest.approx({"accelerator": 0.5, "cpu": 0.5, "memory": 0.5})


def test_queue_key_puts_unordered_last():
    assert sorted([Job("b", {}), Job("a", {}, order=2), Job("c", {}, order=1)], key=lambda j: j.queue_key)[0].name == "c"
    assert Job("x", {NPU: 1, "cpu": 1}).accelerator_requests == {NPU: 1}

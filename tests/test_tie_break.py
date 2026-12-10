# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2025-2026 OKESTRO AGI Co., Ltd. (오케스트로 AGI 주식회사)
"""MILP 동점 해 선택 확장 지점 (set_tie_break)."""
import pytest

from okestro_allocation import ClusterState
from okestro_allocation.algorithms import milp
from conftest import gpu_job, gpu_node


@pytest.fixture(autouse=True)
def _reset():
    yield
    milp.set_tie_break(None)


def two_equal_nodes():
    nodes = [gpu_node("a", count=4), gpu_node("b", count=4)]
    return milp.build(ClusterState(nodes), [gpu_job("j", size=1)], {})


def test_default_keeps_the_solver_answer():
    m = two_equal_nodes()
    assign, _ = milp.solve(m, "builtin")
    assert milp.satisfies(m, assign)


def test_equal_objective_alternative_is_used():
    m = two_equal_nodes()
    first, _ = milp.solve(m, "builtin")
    other = 1 - first[0]
    milp.set_tie_break(lambda model, assign: [other])
    assert milp.solve(m, "builtin")[0] == [other]


def test_worse_alternative_is_ignored():
    nodes = [gpu_node("a", count=4), gpu_node("b", count=4)]
    m = milp.build(ClusterState(nodes, [gpu_job("r", size=8, node="a")]), [gpu_job("j", size=2)], {})
    milp.set_tie_break(lambda model, assign: [0])          # 부하가 높은 a로 이동하면 목적값이 증가한다
    assert milp.solve(m, "builtin")[0] == [1]


@pytest.mark.parametrize("bad", [[5], [None, None], None])
def test_invalid_alternative_is_ignored(bad):
    m = two_equal_nodes()
    expected, _ = milp.solve(m, "builtin")
    milp.set_tie_break(lambda model, assign: bad)
    assert milp.solve(m, "builtin")[0] == expected


def test_capacity_violation_is_rejected():
    nodes = [gpu_node("a", count=2), gpu_node("b", count=2)]
    m = milp.build(ClusterState(nodes), [gpu_job("x", gpus=2, order=1), gpu_job("y", gpus=2, order=2)], {})
    assert not milp.satisfies(m, [0, 0])
    assert milp.satisfies(m, [0, 1])

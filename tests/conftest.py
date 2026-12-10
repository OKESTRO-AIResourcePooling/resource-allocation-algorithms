# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2025-2026 OKESTRO AGI Co., Ltd. (오케스트로 AGI 주식회사)
import pytest

from okestro_allocation import Accelerator, Job, Node

GPU = "nvidia.com/gpu"
NPU = "rebellions.ai/ATOM"


def gpu_node(name, count=8, mem_gib=80, cpu=64, memory=512, **kw):
    return Node(name, cpu, memory, [Accelerator(GPU, count, "GPU", mem_gib)], **kw)


def npu_node(name, count=4, mem_gib=16, cpu=32, memory=256, **kw):
    return Node(name, cpu, memory, [Accelerator(NPU, count, "NPU", mem_gib)], **kw)


def gpu_job(name, gpus=1, cpu=4, memory=16, **kw):
    return Job(name, {"cpu": cpu, "memory": memory, GPU: gpus}, **kw)


@pytest.fixture
def cluster():
    return [gpu_node("gpu-a"), gpu_node("gpu-b", count=4, mem_gib=24), npu_node("npu-a")]

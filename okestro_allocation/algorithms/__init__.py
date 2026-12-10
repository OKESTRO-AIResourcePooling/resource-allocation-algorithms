# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2025-2026 OKESTRO AGI Co., Ltd. (오케스트로 AGI 주식회사)
"""자원할당 알고리즘 등록부."""
from . import milp, priority, util

ALGORITHMS = [util, milp, priority]
BY_KEY = {a.KEY: a for a in ALGORITHMS}


def get(key):
    try:
        return BY_KEY[key]
    except KeyError:
        raise KeyError(f"알 수 없는 알고리즘: {key} (가능한 값: {', '.join(BY_KEY)})") from None


def registry():
    return [{"key": a.KEY, "name": a.NAME, "summary": a.SUMMARY} for a in ALGORITHMS]

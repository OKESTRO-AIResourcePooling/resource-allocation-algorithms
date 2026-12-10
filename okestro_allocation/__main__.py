# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2025-2026 OKESTRO AGI Co., Ltd. (오케스트로 AGI 주식회사)
"""명령줄 도구: 클러스터·작업 JSON 입력에 대한 알고리즘별 배치 결과를 출력한다.

    python -m okestro_allocation examples/cluster.json                 # 세 알고리즘 결과 비교
    python -m okestro_allocation examples/cluster.json -a milp --json  # 단일 알고리즘, JSON 출력
"""
import argparse
import copy
import json
import sys

from . import allocate, registry
from .io import load


def _print(out):
    print(f"[{out.algorithm}] " + next(r["name"] for r in registry() if r["key"] == out.algorithm))
    for job, node, info in out.placements:
        extra = ""
        if "score" in info:
            extra = f"점수 {info['score']:.2f}"
        elif "objective" in info:
            extra = f"목적값 {info['objective']:.4f}"
        elif info.get("preempted"):
            extra = "선점 " + ", ".join(f"{p['job']}(우선순위 {p['priority']})" for p in info["preempted"])
        print(f"  {job.name:<16} -> {node:<10} {info['rule']}" + (f"  ({extra})" if extra else ""))
    for victim, by, why in out.preemptions:
        print(f"  {victim.name:<16} 선점됨 ({by.name}, {why})")
    for job, why in out.pending:
        print(f"  {job.name:<16} 대기: {why}")
    if out.algorithm == "milp":
        m = out.meta
        print(f"  솔버 {m['solver']}, 최대 부하 {m['max_load']}, 통신 비용 {m['comm_cost']}, 풀이 {m['solve_ms']} ms")
    print()


def main(argv=None):
    p = argparse.ArgumentParser(prog="okestro-allocate", description="AI반도체 자원할당 알고리즘 실행")
    p.add_argument("input", help="클러스터·작업 JSON 파일")
    p.add_argument("-a", "--algorithm", action="append", choices=[r["key"] for r in registry()],
                   help="실행할 알고리즘 (복수 지정 가능, 미지정 시 전체)")
    p.add_argument("--json", action="store_true", help="결과를 JSON으로 출력")
    a = p.parse_args(argv)
    nodes, running, jobs, cfg = load(a.input)
    results = []
    for key in a.algorithm or [r["key"] for r in registry()]:
        out = allocate(key, copy.deepcopy(nodes), copy.deepcopy(jobs), copy.deepcopy(running), cfg)
        results.append(out)
    if a.json:
        json.dump([o.to_dict() for o in results], sys.stdout, ensure_ascii=False, indent=2)
        print()
    else:
        for o in results:
            _print(o)
    return 0


if __name__ == "__main__":
    sys.exit(main())

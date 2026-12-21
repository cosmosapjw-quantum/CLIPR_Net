"""Validate release dependencies and compute readiness from user-supplied completions.

A valid graph says nothing about whether its experiments or release gates passed.
"""
import argparse
from graphlib import CycleError, TopologicalSorter
import json
from pathlib import Path

ROADMAP = Path(__file__).resolve().parents[1] / "production" / "roadmap.json"
MILESTONES = {"1.0.1": "R06", "1.1.0": "J08", "1.2.0": "A06", "1.3.0": "G07"}
TEXT = ("id", "version", "goal", "test", "pass", "fail", "evidence")


def _identifier(value):
    return isinstance(value, str) and len(value.split()) == 1 and value == value.strip()


def validate(plan):
    """Return dependencies in topological order. Raise ValueError for invalid plans."""
    if (not isinstance(plan, dict) or type(plan.get("schema")) is not int
            or plan["schema"] != 1 or plan.get("target") != "1.3.0"):
        raise ValueError("expected roadmap schema 1 with target 1.3.0")
    if not isinstance(plan.get("nodes"), list) or not plan["nodes"]:
        raise ValueError("expected a nonempty nodes list")
    versions = list(MILESTONES)
    version, deps = {}, {}
    for index, node in enumerate(plan["nodes"]):
        if not isinstance(node, dict):
            raise ValueError(f"invalid node at index {index}")
        for field in TEXT:
            if not isinstance(node.get(field), str) or not node[field].strip():
                raise ValueError(f"node {index} needs nonempty {field}")
        key = node["id"]
        if not _identifier(key) or key in deps:
            raise ValueError(f"invalid or duplicate node id {key!r}")
        if node["version"] not in versions:
            raise ValueError(f"{key} has unknown version {node['version']}")
        parents = node.get("requires")
        if not isinstance(parents, list) or not all(map(_identifier, parents)):
            raise ValueError(f"{key} needs a list of parent ids in requires")
        if len(set(parents)) != len(parents):
            raise ValueError(f"{key} has duplicate parents")
        version[key] = node["version"]
        deps[key] = tuple(parents)

    for release, gate in MILESTONES.items():
        if version.get(gate) != release:
            raise ValueError(f"{release} requires milestone {gate} in that version")
    for key, parents in deps.items():
        for parent in parents:
            if parent not in deps:
                raise ValueError(f"{key} requires unknown node {parent}")
            if versions.index(version[parent]) > versions.index(version[key]):
                raise ValueError(f"{key} requires later version node {parent}")
    try:
        order = list(TopologicalSorter(deps).static_order())
    except CycleError as exc:
        raise ValueError(f"dependency cycle {exc.args[1]}") from exc

    # Include self so a one-node milestone version is valid.
    ancestors = {}
    for key in order:
        ancestors[key] = {key}.union(*(ancestors[p] for p in deps[key]))
    previous = None
    for release, gate in MILESTONES.items():
        for key in order:
            if version[key] != release:
                continue
            if key not in ancestors[gate]:
                raise ValueError(f"orphan {key} never feeds {gate}")
            if previous is not None and previous not in ancestors[key]:
                raise ValueError(f"{key} bypasses milestone {previous}")
        previous = gate
    return {key: deps[key] for key in order}


def readiness(deps, done):
    """Report runnable nodes and unresolved immediate prerequisites, never pass status."""
    complete = set(done)
    unknown = complete.difference(deps)
    if unknown:
        raise ValueError(f"unknown completed nodes {sorted(unknown)}")
    ready, blocked = [], {}
    for key, parents in deps.items():
        missing = sorted(set(parents) - complete)
        if key in complete:
            if missing:
                raise ValueError(f"completion set is not closed, {key} still requires {missing}")
        elif missing:
            blocked[key] = missing
        else:
            ready.append(key)
    return {"ready": ready, "blocked": blocked}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roadmap", type=Path, default=ROADMAP)
    parser.add_argument("--done", nargs="*", metavar="ID",
                        help="list completed ids including all their prerequisites")
    args = parser.parse_args()
    try:
        deps = validate(json.loads(args.roadmap.read_text(encoding="utf-8")))
        result = {"scope": "dependency structure only", "nodes": len(deps),
                  "milestones": MILESTONES}
        if args.done is not None:
            result.update(readiness(deps, args.done))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

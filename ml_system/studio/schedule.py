"""Deterministic preview for the local queue. A foreground command owns its own launch."""

import math


def plan(host, jobs, cfg, now, admit, ready):
    waiting = [j for j in jobs if j["status"] == "queued" and j["kind"] == "arena"]
    place = 0
    for j in waiting:
        if not j["held"]:
            place += 1
            j["position"] = place
        j["reason"] = "Hold" if j["held"] else "Paused" if cfg["paused"] else "No sample"
    if not host or host.get("offline") or cfg["paused"]:
        return
    active = []
    for j in jobs:
        if j["status"] == "running":
            estimate = (j["started"] + j["estimate"]) if j.get("estimate") and j["started"] else None
            active.append(
                (dict(j["ask"], gpu=j.get("_gpu")), estimate if estimate and estimate > now else None)
            )
    pending = [j for j in waiting if not j["held"]]
    start, number = now, 0
    while pending:
        for j in pending.copy():
            needs = j["ask"]
            reason, gpu = admit(host, [r[0] for r in active], needs, cfg["mode"], cfg["reserve"])
            if reason:
                if start == now:
                    j["reason"] = reason
                    if reason == "Free disk reserve":
                        need = cfg["reserve"] + needs["scratch"] + sum(r[0]["scratch"] for r in active)
                        j["shortfall"] = math.ceil((need - host["free"]) * 100) / 100
                continue
            number += 1
            j["dispatch"] = number
            if start == now:
                j["reason"] = "Ready" if ready else "No worker"
            if ready:
                j["wait"] = int(math.ceil(start - now))
            active.append((dict(needs, gpu=gpu), start + j["estimate"] if j.get("estimate") else None))
            pending.remove(j)
        # A missing duration makes later placement ambiguous. Do not invent a finish time.
        if not active or any(t is None for _, t in active):
            break
        start = min(t for _, t in active)
        active = [(a, t) for a, t in active if t > start]

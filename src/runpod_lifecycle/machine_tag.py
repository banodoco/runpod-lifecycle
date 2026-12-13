"""Astrid machine tags: find this library's own pods again without the client.

A tagged pod carries ``ASTRID_MACHINE_TAG=v1:<max_lifetime_s>:<job_id>`` in
its environment. RunPod pods have no labels, but every pod listing (GraphQL
``env`` as ``KEY=VALUE`` strings, REST as a mapping) returns the environment,
so a reaper can list the account, keep only tagged pods, and judge each one
against its own declared lifetime. An untagged or malformed pod is never
reported as tagged: a reaper must never stop what it cannot identify.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any, Mapping

MACHINE_TAG_ENV = "ASTRID_MACHINE_TAG"
MAX_LIFETIME_S = 7 * 24 * 3600
_JOB_ID = re.compile(r"[A-Za-z0-9_.:@-]{1,128}")
_TAG = re.compile(r"v1:([1-9][0-9]{0,6}):([A-Za-z0-9_.:@-]{1,128})")


def normalize_machine_tag(tag: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Validate ``{"job_id", "max_lifetime_s"}`` before any provider call."""
    if tag is None:
        return None
    if not isinstance(tag, Mapping) or set(tag) != {"job_id", "max_lifetime_s"}:
        raise ValueError("machine_tag must be exactly {job_id, max_lifetime_s}")
    job_id, lifetime = tag["job_id"], tag["max_lifetime_s"]
    if not isinstance(job_id, str) or not _JOB_ID.fullmatch(job_id):
        raise ValueError("machine_tag job_id must be 1-128 characters of [A-Za-z0-9_.:@-]")
    if type(lifetime) is not int or not 1 <= lifetime <= MAX_LIFETIME_S:
        raise ValueError(f"machine_tag max_lifetime_s must be an integer from 1 to {MAX_LIFETIME_S}")
    return {"job_id": job_id, "max_lifetime_s": lifetime}


def encode_machine_tag(tag: Mapping[str, Any]) -> str:
    normalized = normalize_machine_tag(tag)
    assert normalized is not None
    return f"v1:{normalized['max_lifetime_s']}:{normalized['job_id']}"


def _env_value(env: Any, key: str) -> str | None:
    if isinstance(env, Mapping):
        value = env.get(key)
        return value if isinstance(value, str) else None
    if isinstance(env, list):
        found = [item.split("=", 1)[1] for item in env
                 if isinstance(item, str) and item.startswith(key + "=")]
        return found[0] if len(found) == 1 else None
    return None


def machine_tag_of(pod: Mapping[str, Any]) -> dict[str, Any] | None:
    """Return the pod's Astrid tag, or ``None`` if it is untagged or malformed."""
    if not isinstance(pod, Mapping):
        return None
    raw = _env_value(pod.get("env"), MACHINE_TAG_ENV)
    match = _TAG.fullmatch(raw) if raw is not None else None
    if match is None or int(match.group(1)) > MAX_LIFETIME_S:
        return None
    return {"job_id": match.group(2), "max_lifetime_s": int(match.group(1))}


def pod_age_seconds(pod: Mapping[str, Any], *, now: datetime | None = None) -> float | None:
    """Seconds since creation, else uptime; ``None`` when the pod reports neither.

    Creation time is preferred because uptime restarts with the container.
    """
    created = pod.get("createdAt") if isinstance(pod, Mapping) else None
    if isinstance(created, str) and created:
        try:
            when = datetime.fromisoformat(created.replace("Z", "+00:00"))
        except ValueError:
            when = None
        if when is not None and when.tzinfo is not None:
            return max(0.0, ((now or datetime.now(timezone.utc)) - when).total_seconds())
    runtime = pod.get("runtime") if isinstance(pod, Mapping) else None
    for value in ((runtime or {}).get("uptimeInSeconds") if isinstance(runtime, Mapping) else None,
                  pod.get("uptimeSeconds") if isinstance(pod, Mapping) else None):
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0:
            return float(value)
    return None


def list_tagged_pods(api_key: str) -> list[dict[str, Any]]:
    """Account pods that carry a valid Astrid tag, each with ``machine_tag`` and ``age_seconds``.

    ``age_seconds`` is ``None`` when the provider reports neither creation time
    nor uptime; callers must not treat that as young or old.
    """
    from . import api

    tagged = []
    for pod in api.list_pods(api_key):
        tag = machine_tag_of(pod)
        if tag is not None:
            tagged.append({**pod, "machine_tag": tag, "age_seconds": pod_age_seconds(pod)})
    return tagged

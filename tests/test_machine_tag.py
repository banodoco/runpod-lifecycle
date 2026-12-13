from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from runpod_lifecycle import api
from runpod_lifecycle import machine_tag as mt
from runpod_lifecycle.config import RunPodConfig


class FakeResponse:
    def __init__(self, status_code: int, payload: dict):
        self.status_code = status_code
        self._payload = payload
        self.text = str(payload)

    def json(self) -> dict:
        return self._payload


TAG = {"job_id": "ms2:run-1", "max_lifetime_s": 120}


@pytest.mark.parametrize("bad", [
    {"job_id": "x"},
    {"job_id": "x", "max_lifetime_s": 0},
    {"job_id": "x", "max_lifetime_s": mt.MAX_LIFETIME_S + 1},
    {"job_id": "x", "max_lifetime_s": 1.5},
    {"job_id": "x", "max_lifetime_s": True},
    {"job_id": "has space", "max_lifetime_s": 10},
    {"job_id": "", "max_lifetime_s": 10},
    {"job_id": "x", "max_lifetime_s": 10, "extra": 1},
])
def test_malformed_tag_is_refused_before_any_provider_call(monkeypatch, bad):
    monkeypatch.setattr(api.httpx, "post", lambda *a, **kw: pytest.fail("provider called"))
    with pytest.raises(ValueError):
        api.create_pod("test", None, "image", compute_type="CPU", machine_tag=bad)
    with pytest.raises(ValueError):
        RunPodConfig(api_key="k", machine_tag=bad)


def test_cpu_create_sets_tag_env_and_no_deadline(monkeypatch):
    calls = []
    monkeypatch.setattr(api.httpx, "post", lambda _u, **kw: calls.append(kw) or FakeResponse(201, {"id": "cpu-pod"}))
    api.create_pod("test", None, "image", compute_type="CPU", machine_tag=TAG)
    body = calls[0]["json"]
    assert body["env"][mt.MACHINE_TAG_ENV] == "v1:120:ms2:run-1"
    assert "terminateAfter" not in body


def test_tag_env_cannot_be_forged_through_env_vars(monkeypatch):
    monkeypatch.setattr(api.httpx, "post", lambda *a, **kw: pytest.fail("provider called"))
    with pytest.raises(ValueError, match="set by machine_tag"):
        api.create_pod("test", None, "image", compute_type="CPU", machine_tag=TAG,
                       env_vars={mt.MACHINE_TAG_ENV: "v1:999:other"})


def test_gpu_create_derives_provider_deadline_from_lifetime(monkeypatch):
    seen = {}

    def fake_create(api_key, **params):
        seen.update(params)
        return {"id": "gpu-pod", "desiredStatus": "RUNNING"}

    monkeypatch.setattr(api._gql, "create_pod", fake_create)
    before = datetime.now(timezone.utc)
    api.create_pod("test", "NVIDIA L40S", "image", machine_tag=TAG)
    deadline = datetime.fromisoformat(seen["terminate_after"].replace("Z", "+00:00"))
    assert before + timedelta(seconds=119) <= deadline <= datetime.now(timezone.utc) + timedelta(seconds=121)
    assert seen["env"][mt.MACHINE_TAG_ENV] == "v1:120:ms2:run-1"


def test_gpu_create_keeps_an_explicit_deadline(monkeypatch):
    seen = {}
    monkeypatch.setattr(api._gql, "create_pod", lambda api_key, **p: seen.update(p) or {"id": "g"})
    api.create_pod("test", "NVIDIA L40S", "image", machine_tag=TAG, terminate_after="2099-01-02T03:04:05Z")
    assert seen["terminate_after"] == "2099-01-02T03:04:05Z"


@pytest.mark.parametrize("env", [
    ["A=1", "ASTRID_MACHINE_TAG=v1:120:ms2:run-1"],
    {"A": "1", "ASTRID_MACHINE_TAG": "v1:120:ms2:run-1"},
])
def test_tag_is_read_from_graphql_and_rest_env_shapes(env):
    assert mt.machine_tag_of({"id": "p", "env": env}) == TAG


@pytest.mark.parametrize("pod", [
    {"id": "p"},
    {"id": "p", "env": None},
    {"id": "p", "env": ["ASTRID_MACHINE_TAG=v2:120:x"]},
    {"id": "p", "env": ["ASTRID_MACHINE_TAG=v1:0:x"]},
    {"id": "p", "env": ["ASTRID_MACHINE_TAG=v1:120:"]},
    {"id": "p", "env": ["ASTRID_MACHINE_TAG=v1:9999999:x"]},
    {"id": "p", "env": ["ASTRID_MACHINE_TAG=v1:1:a", "ASTRID_MACHINE_TAG=v1:1:b"]},
    {"id": "p", "name": "astrid-ms2", "env": {"OTHER": "v1:120:x"}},
])
def test_untagged_or_malformed_pods_are_never_tagged(pod):
    assert mt.machine_tag_of(pod) is None


def test_age_prefers_creation_time_then_uptime_then_none():
    now = datetime(2026, 12, 13, 17, 0, tzinfo=timezone.utc)
    assert mt.pod_age_seconds({"createdAt": "2026-12-13T16:58:00Z", "runtime": {"uptimeInSeconds": 5}}, now=now) == 120
    assert mt.pod_age_seconds({"runtime": {"uptimeInSeconds": 30}}) == 30
    assert mt.pod_age_seconds({"uptimeSeconds": 40}) == 40
    assert mt.pod_age_seconds({"runtime": None, "createdAt": "not a time"}) is None
    assert mt.pod_age_seconds({}) is None


def test_list_tagged_pods_keeps_only_tagged_and_reports_age(monkeypatch):
    pods = [
        {"id": "mine", "env": ["ASTRID_MACHINE_TAG=v1:120:ms2:run-1"], "runtime": {"uptimeInSeconds": 300}},
        {"id": "foreign", "env": ["A=1"], "runtime": {"uptimeInSeconds": 9999}},
        {"id": "ageless", "env": {"ASTRID_MACHINE_TAG": "v1:60:j2"}},
    ]
    monkeypatch.setattr(api, "list_pods", lambda key: pods)
    tagged = mt.list_tagged_pods("test")
    assert [p["id"] for p in tagged] == ["mine", "ageless"]
    assert tagged[0]["machine_tag"] == TAG and tagged[0]["age_seconds"] == 300
    assert tagged[1]["age_seconds"] is None


def test_terminate_pod_signature_is_pod_id_first():
    import inspect
    assert list(inspect.signature(api.terminate_pod).parameters)[:2] == ["pod_id", "api_key"]
    assert list(inspect.signature(api.list_pods).parameters) == ["api_key"]

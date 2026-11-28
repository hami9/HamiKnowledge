"""Regression tests for the private HamiCloud demo submission."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from typing import Any
from uuid import UUID

import httpx
import pytest

from scripts import deploy_to_hamicloud as submission

WORKSPACE_ID = "00000000-0000-0000-0000-000000000001"
APPLICATION_ID = "00000000-0000-0000-0000-000000000002"
OPERATION_ID = "00000000-0000-0000-0000-000000000003"
WORKSPACE_PATH = f"/v1/workspaces/{WORKSPACE_ID}"
APPLICATIONS_PATH = f"{WORKSPACE_PATH}/apps"
DEPLOYMENT_PATH = f"/v1/apps/{APPLICATION_ID}/deployments"
IMAGE = "registry.example/hamiknowledge:demo"


def _mock_api(
    monkeypatch: pytest.MonkeyPatch, handler: Callable[[httpx.Request], httpx.Response]
) -> None:
    monkeypatch.setenv("HAMICLOUD_API_URL", "https://api.example")
    monkeypatch.setenv("HAMICLOUD_WORKSPACE_ID", WORKSPACE_ID)
    monkeypatch.setenv("HAMICLOUD_SERVICE_TOKEN", "test-only-token")
    monkeypatch.setenv("HAMIKNOWLEDGE_API_IMAGE", IMAGE)
    client = httpx.Client

    def mocked_client(**kwargs: Any) -> httpx.Client:
        return client(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(httpx, "Client", mocked_client)


@pytest.mark.parametrize("existing", [False, True])
def test_deploy_uses_only_the_authenticated_app_flow(
    monkeypatch: pytest.MonkeyPatch, existing: bool
) -> None:
    requests: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        route = (request.method, request.url.path)
        requests.append(route)
        assert request.headers["Authorization"] == "Bearer test-only-token"
        assert "X-Dev-Subject" not in request.headers
        if route == ("GET", WORKSPACE_PATH):
            return httpx.Response(200, json={"id": WORKSPACE_ID})
        if route == ("GET", APPLICATIONS_PATH):
            if request.url.params.get("cursor") == "page-2":
                return httpx.Response(
                    200,
                    json={
                        "items": [
                            {
                                "slug": "hamiknowledge-demo",
                                "workload_type": "HTTP_SERVICE",
                                "id": APPLICATION_ID,
                            },
                        ],
                    },
                )
            return httpx.Response(
                200, json={"items": [], "next_cursor": "page-2" if existing else None}
            )
        if route == ("POST", APPLICATIONS_PATH):
            assert json.loads(request.content)["slug"] == "hamiknowledge-demo"
            return httpx.Response(201, json={"id": APPLICATION_ID})
        assert route == ("POST", DEPLOYMENT_PATH)
        assert request.headers["Idempotency-Key"] == "fixed-key"
        assert json.loads(request.content) == {
            "image_digest": IMAGE,
            "port": 8000,
            "health_path": "/healthz",
            "cpu_limit": "500m",
            "memory_limit": "512Mi",
        }
        return httpx.Response(202, json={"operation_id": OPERATION_ID})

    _mock_api(monkeypatch, handler)
    assert submission.deploy("fixed-key") == UUID(OPERATION_ID)
    assert requests == [
        ("GET", WORKSPACE_PATH),
        ("GET", APPLICATIONS_PATH),
        ("GET" if existing else "POST", APPLICATIONS_PATH),
        ("POST", DEPLOYMENT_PATH),
    ]


def test_redirect_is_rejected_and_error_contains_no_response_body(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(302, headers={"Location": "https://other.example"}, text="test body")

    _mock_api(monkeypatch, handler)
    monkeypatch.setattr(sys, "argv", ["deploy_to_hamicloud.py"])
    assert submission.main() == 1
    assert len(requests) == 1
    assert str(requests[0].url) == f"https://api.example{WORKSPACE_PATH}"
    result = capsys.readouterr()
    assert result.out == ""
    assert result.err == "Error: Read workspace failed with HTTP 302.\n"

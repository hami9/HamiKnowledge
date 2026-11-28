"""Submit the unauthenticated, in-memory demo to a private HamiCloud installation."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, cast
from urllib.parse import urlsplit
from uuid import UUID, uuid4

import httpx
import yaml

MANIFEST_PATH = Path(__file__).resolve().parents[1] / "deploy" / "hamicloud-app.yaml"


class DeploymentError(Exception):
    """Deployment could not be submitted."""


def _required_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise DeploymentError(f"Set {name} before submitting the demo.")
    return value


def _api_url(value: str) -> str:
    message = "Set HAMICLOUD_API_URL to an HTTPS origin or a loopback HTTP origin."
    if any(char.isspace() for char in value) or "\\" in value:
        raise DeploymentError(message)
    try:
        url = urlsplit(value)
        port = url.port
    except ValueError:
        raise DeploymentError(message) from None
    if (
        not url.hostname
        or url.username is not None
        or url.path not in ("", "/")
        or "?" in value
        or "#" in value
        or port == 0
        or (
            url.scheme != "https"
            and not (url.scheme == "http" and url.hostname in ("127.0.0.1", "::1", "localhost"))
        )
    ):
        raise DeploymentError(message)
    return value.rstrip("/")


def _uuid(value: object, message: str) -> UUID:
    if isinstance(value, str):
        try:
            return UUID(value)
        except ValueError:
            pass
    raise DeploymentError(message)


def _request(
    client: httpx.Client, method: str, path: str, operation: str, **kwargs: Any
) -> httpx.Response:
    try:
        return client.request(method, path, **kwargs)
    except (httpx.RequestError, httpx.InvalidURL, ValueError):
        raise DeploymentError(f"{operation} failed to reach HamiCloud.") from None


def _response_json(
    response: httpx.Response, expected_status: int, operation: str
) -> dict[str, Any]:
    if response.status_code != expected_status:
        raise DeploymentError(f"{operation} failed with HTTP {response.status_code}.")
    try:
        value = response.json()
    except ValueError:
        raise DeploymentError(f"{operation} returned invalid JSON.") from None
    if not isinstance(value, dict):
        raise DeploymentError(f"{operation} returned an unexpected response.")
    return cast(dict[str, Any], value)


def _find_app(client: httpx.Client, apps_path: str, slug: str) -> UUID | None:
    cursor = None
    seen_cursors: set[str] = set()
    while True:
        params = {"cursor": cursor} if cursor is not None else None
        operation = "List workspace applications"
        response = _request(client, "GET", apps_path, operation, params=params)
        page = _response_json(response, 200, operation)
        items = page.get("items")
        if not isinstance(items, list) or any(not isinstance(item, dict) for item in items):
            raise DeploymentError("Application list returned unexpected items.")
        for item in items:
            if item.get("slug") == slug:
                if item.get("workload_type") != "HTTP_SERVICE":
                    raise DeploymentError("The demo slug belongs to a different workload type.")
                return _uuid(item.get("id"), "Application list returned an invalid application ID.")
        cursor = page.get("next_cursor")
        if cursor is None:
            return None
        if not isinstance(cursor, str) or not cursor or cursor in seen_cursors:
            raise DeploymentError("Application list returned an invalid pagination cursor.")
        seen_cursors.add(cursor)


def deploy(idempotency_key: str) -> UUID:
    api_url = _api_url(_required_env("HAMICLOUD_API_URL"))
    workspace_id = _uuid(
        _required_env("HAMICLOUD_WORKSPACE_ID"), "Set HAMICLOUD_WORKSPACE_ID to the workspace UUID."
    )
    token = _required_env("HAMICLOUD_SERVICE_TOKEN")
    if any(not 33 <= ord(char) <= 126 for char in token):
        raise DeploymentError("Set HAMICLOUD_SERVICE_TOKEN to a single OIDC bearer token.")
    image = _required_env("HAMIKNOWLEDGE_API_IMAGE")
    if any(char.isspace() for char in image) or len(image) < 5:
        raise DeploymentError("Set HAMIKNOWLEDGE_API_IMAGE to a container image reference.")

    try:
        manifest = yaml.safe_load(MANIFEST_PATH.read_text(encoding="utf-8"))
        application = manifest["application"]
        release = {**manifest["release"], "image_digest": image}
        slug = application["slug"]
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError):
        raise DeploymentError("Cannot read the HamiKnowledge demo descriptor.") from None

    workspace_path = f"/v1/workspaces/{workspace_id}"
    apps_path = f"{workspace_path}/apps"
    with httpx.Client(
        base_url=api_url,
        headers={"Authorization": f"Bearer {token}"},
        follow_redirects=False,
        trust_env=api_url.startswith("https://"),
        timeout=10,
    ) as client:
        operation = "Read workspace"
        _response_json(_request(client, "GET", workspace_path, operation), 200, operation)

        app_id = _find_app(client, apps_path, slug)
        if app_id is None:
            operation = "Create demo application"
            response = _request(client, "POST", apps_path, operation, json=application)
            if response.status_code == 409:
                app_id = _find_app(client, apps_path, slug)
                if app_id is None:
                    raise DeploymentError("Application creation conflicted and the demo is absent.")
            else:
                created = _response_json(response, 201, operation)
                app_id = _uuid(created.get("id"), "Create application returned an invalid ID.")

        operation = "Submit deployment"
        deployment_path = f"/v1/apps/{app_id}/deployments"
        response = _request(
            client,
            "POST",
            deployment_path,
            operation,
            json=release,
            headers={"Idempotency-Key": idempotency_key},
        )
        accepted = _response_json(response, 202, operation)
        return _uuid(accepted.get("operation_id"), "HamiCloud returned an invalid operation ID.")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Submit HamiKnowledge to an isolated HamiCloud installation with private ingress. "
            "Every caller can access demo data, which is lost on restart."
        ),
    )
    parser.add_argument(
        "--idempotency-key",
        default=str(uuid4()),
        help="Reuse this key when retrying the same submission.",
    )
    key = parser.parse_args().idempotency_key
    if not 1 <= len(key) <= 255 or any(not 33 <= ord(char) <= 126 for char in key):
        parser.error(
            "--idempotency-key must contain 1 to 255 printable non-space ASCII characters."
        )

    try:
        operation_id = deploy(key)
    except DeploymentError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Deployment accepted. Check /v1/operations/{operation_id} for its rollout status.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

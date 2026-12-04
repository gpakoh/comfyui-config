"""Регрессионные тесты выбора физической GPU по UUID.

Тесты проверяют наблюдаемое поведение реального `docker compose config` и
`scripts/preflight-gpu.sh`, а не внутреннюю реализацию. Их можно направить на
другой compose-файл через COMFYUI_COMPOSE_FILE, чтобы доказать, что тест
обнаруживает исходный дефект (жёстко заданный device_ids ['1']).
"""

import json
import os
import re
import shutil
import subprocess
import tempfile
import uuid as uuidlib
from copy import deepcopy
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
COMPOSE_FILE = Path(
    os.environ.get("COMFYUI_COMPOSE_FILE", REPO_ROOT / "docker-compose.yml")
).resolve()
PREFLIGHT = REPO_ROOT / "scripts" / "preflight-gpu.sh"

UUID_RE = re.compile(
    r"^GPU-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)

_MISSING = object()


def _require_tool(name: str) -> str:
    path = shutil.which(name)
    if not path:
        pytest.skip(f"{name} недоступен в этом окружении")
    return path


def physical_gpu_uuids():
    _require_tool("nvidia-smi")
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    )
    uuids = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if result.returncode != 0 or not uuids:
        pytest.skip("nvidia-smi не вернул ни одного GPU UUID")
    return uuids


def compose_config(value=_MISSING):
    """Вернуть CompletedProcess реального docker compose config.

    Пустой --env-file нужен, чтобы локальный .env не влиял на негативные тесты.
    """
    _require_tool("docker")
    env = os.environ.copy()
    env.pop("COMFYUI_GPU_UUID", None)
    if value is not _MISSING:
        env["COMFYUI_GPU_UUID"] = value
    with tempfile.NamedTemporaryFile("w", suffix=".env") as empty_env:
        return subprocess.run(
            [
                "docker",
                "compose",
                "--env-file",
                empty_env.name,
                "-f",
                str(COMPOSE_FILE),
                "config",
                "--format",
                "json",
            ],
            cwd=COMPOSE_FILE.parent,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )


def run_preflight(value, *args):
    _require_tool("nvidia-smi")
    env = os.environ.copy()
    env.pop("COMFYUI_GPU_UUID", None)
    if value is not None:
        env["COMFYUI_GPU_UUID"] = value
    return subprocess.run(
        [str(PREFLIGHT), *args],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )


def rendered(uuid_value):
    result = compose_config(uuid_value)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def normalize_gpu(value):
    data = deepcopy(value)
    service = data["services"]["comfyui"]
    service["environment"]["NVIDIA_VISIBLE_DEVICES"] = "<GPU_UUID>"
    service["deploy"]["resources"]["reservations"]["devices"][0]["device_ids"] = [
        "<GPU_UUID>"
    ]
    return data


def test_compose_selects_each_physical_gpu_by_uuid():
    for gpu_uuid in physical_gpu_uuids():
        data = rendered(gpu_uuid)
        service = data["services"]["comfyui"]

        assert service["environment"]["NVIDIA_VISIBLE_DEVICES"] == gpu_uuid
        assert service["environment"]["CUDA_VISIBLE_DEVICES"] == "0"

        devices = service["deploy"]["resources"]["reservations"]["devices"]
        assert len(devices) == 1
        assert devices[0]["driver"] == "nvidia"
        assert devices[0]["device_ids"] == [gpu_uuid]
        assert devices[0]["capabilities"] == ["gpu"]


def test_compose_fails_when_uuid_is_missing():
    result = compose_config(_MISSING)
    assert result.returncode != 0
    assert "COMFYUI_GPU_UUID" in result.stderr


def test_compose_fails_when_uuid_is_empty():
    result = compose_config("")
    assert result.returncode != 0
    assert "COMFYUI_GPU_UUID" in result.stderr


def test_configs_for_two_gpus_differ_only_in_gpu_identity():
    uuids = physical_gpu_uuids()
    if len(uuids) < 2:
        pytest.skip("для сравнения нужны две физические GPU")

    first = rendered(uuids[0])
    second = rendered(uuids[1])
    assert first != second
    assert normalize_gpu(first) == normalize_gpu(second)


def test_preserved_runtime_parameters():
    gpu_uuid = physical_gpu_uuids()[0]
    data = rendered(gpu_uuid)
    service = data["services"]["comfyui"]

    assert data["name"] == "confyui"
    assert service["container_name"] == "comfyui"
    assert service["image"] == "comfyui:local"
    assert service["mem_limit"] == str(36 * 1024**3)
    assert service["memswap_limit"] == str(64 * 1024**3)
    assert service["cgroup_parent"] == "comfy.slice"
    assert service["shm_size"] == str(2 * 1024**3)
    assert service["restart"] == "unless-stopped"
    assert service["build"]["dockerfile"] == "Docker/Dockerfile"
    assert service["build"]["context"] == str(COMPOSE_FILE.parent.parent)
    assert service["command"][:2] == ["python3", "main.py"]
    assert service["ports"] == [
        {"mode": "ingress", "target": 8188, "published": "8188", "protocol": "tcp"}
    ]
    assert service["networks"] == {"default": None, "internal_net": None}
    assert data["networks"]["internal_net"]["external"] is True
    assert data["volumes"]["comfy-pip-cache"]["name"] == "comfy-pip-cache"

    read_only_app = [
        volume for volume in service["volumes"] if volume["target"] == "/app"
    ]
    assert len(read_only_app) == 1
    assert read_only_app[0]["read_only"] is True

    targets = {volume["target"] for volume in service["volumes"]}
    for target in ("/app/models", "/app/custom_nodes", "/app/input", "/app/output",
                   "/app/user", "/app/logs", "/app/temp-ssd"):
        assert target in targets

    assert service["environment"]["COMFYUI_PORT"] == "8188"
    assert service["environment"]["COMFY_TOTAL_RAM_MB"] == "73728"
    assert service["environment"]["NVIDIA_DRIVER_CAPABILITIES"] == "compute,utility"


def test_preflight_accepts_each_physical_gpu():
    for gpu_uuid in physical_gpu_uuids():
        result = run_preflight(gpu_uuid)
        assert result.returncode == 0, result.stderr
        assert "OK:" in result.stdout


def test_preflight_accepts_uuid_from_environment():
    gpu_uuid = physical_gpu_uuids()[0]
    result = run_preflight(gpu_uuid)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "bad_value",
    [
        None,
        "",
        "1",
        "GPU-1234",
        "fe61ade2-d2c2-6c45-824f-5fea31d2abfd",
        "GPU-fe61ade2-d2c2-6c45-824f-5fea31d2abfd-extra",
    ],
)
def test_preflight_rejects_missing_empty_or_malformed(bad_value):
    result = run_preflight(bad_value)
    assert result.returncode == 2, (result.returncode, result.stderr)


def test_preflight_rejects_unknown_uuid():
    known = set(physical_gpu_uuids())
    while True:
        unknown = f"GPU-{uuidlib.uuid4()}"
        if UUID_RE.match(unknown) and unknown not in known:
            break
    result = run_preflight(unknown)
    assert result.returncode == 4, (result.returncode, result.stderr)

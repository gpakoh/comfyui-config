"""Exercise the actual shell entrypoints with isolated fake executables.

No Docker mutation, GPU lease, or real container startup is performed.
"""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
GPU0 = "GPU-11111111-1111-1111-1111-111111111111"
GPU1 = "GPU-22222222-2222-2222-2222-222222222222"


class LaunchContract(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.capture = self.directory / "docker.json"
        self.env = {
            "PATH": str(self.directory) + ":/usr/bin:/bin",
            "COMFYUI_GPU_UUID": GPU0,
            "TEST_INVENTORY": GPU0 + "\n" + GPU1,
            "TEST_INVENTORY_EXIT": "0",
            "TEST_CAPTURE": str(self.capture),
            "COMPOSE_REMOVE_ORPHANS": "true",
            "COMPOSE_PROJECT_NAME": "wrong-project",
            "COMPOSE_FILE": "wrong.yml",
        }
        self.executable("nvidia-smi", """#!/bin/sh
printf '%s\n' "$TEST_INVENTORY"
exit "$TEST_INVENTORY_EXIT"
""")
        self.executable("docker", """#!/usr/bin/python3
import json, os, sys
with open(os.environ["TEST_CAPTURE"], "w") as f:
    json.dump({"argv": sys.argv[1:], "cwd": os.getcwd(),
               "uuid": os.environ["COMFYUI_GPU_UUID"],
               "remove_orphans": os.environ["COMPOSE_REMOVE_ORPHANS"]}, f)
""")

    def executable(self, name, content):
        path = self.directory / name
        path.write_text(content)
        path.chmod(0o700)

    def run_script(self, name, *args, **changes):
        env = self.env | changes
        return subprocess.run(
            ["bash", str(ROOT / "scripts" / name), *args],
            cwd=self.directory, env=env, capture_output=True, text=True, timeout=10,
        )

    def test_exact_allowed_launch_argv(self):
        for gpu in (GPU0, GPU1):
            for args, extra_files, force in (
                ((), [], []),
                (("-f", "docker-compose.minimax.yml"), ["-f", "docker-compose.minimax.yml"], []),
                (("--", "--force-recreate"), [], ["--force-recreate"]),
                (("-f", "docker-compose.minimax.yml", "--", "--force-recreate"),
                 ["-f", "docker-compose.minimax.yml"], ["--force-recreate"]),
            ):
                with self.subTest(gpu=gpu, args=args):
                    result = self.run_script("compose-up.sh", *args, COMFYUI_GPU_UUID=gpu)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    observed = json.loads(self.capture.read_text())
                    self.assertEqual(observed, {
                        "argv": ["compose", "--env-file", "/dev/null", "-p", "confyui",
                                 "-f", "docker-compose.yml", *extra_files, "up", "-d",
                                 "--no-build", "--pull", "never", "--no-deps", *force, "comfyui"],
                        "cwd": str(ROOT), "uuid": gpu, "remove_orphans": "false",
                    })

    def test_reject_arbitrary_compose_and_up_options(self):
        for args in (
            ("-f", "other.yml"), ("-p", "other"), ("--context", "other"),
            ("--env-file", "other.env"), ("--", "--build"), ("--", "--pull", "always"),
            ("--", "--remove-orphans"), ("--", "--scale", "comfyui=2"),
            ("-f", "docker-compose.minimax.yml", "-f", "other.yml"),
            ("--", "--force-recreate", "other"), ("--",), ("-f",),
        ):
            with self.subTest(args=args):
                result = self.run_script("compose-up.sh", *args)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertFalse(self.capture.exists())

    def test_preflight_invalid_full_value(self):
        for value in ("", "1", GPU0+"\ninvalid", "invalid\n"+GPU0, GPU0+"\n", GPU0+" "):
            with self.subTest(value=value):
                result = self.run_script("compose-up.sh", COMFYUI_GPU_UUID=value)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertFalse(self.capture.exists())
        self.assertEqual(self.run_script("preflight-gpu.sh", "").returncode, 2)
        self.assertEqual(self.run_script("preflight-gpu.sh", GPU0, GPU1).returncode, 2)

    def test_failed_or_invalid_inventory_refuses_launch(self):
        for inventory, code, expected in (
            (GPU0, "1", 3), ("", "0", 3), (GPU0+"\nbad", "0", 3),
            (GPU0+"\n"+GPU0, "0", 3), (GPU1, "0", 4),
        ):
            with self.subTest(inventory=inventory, code=code):
                result = self.run_script("compose-up.sh", TEST_INVENTORY=inventory,
                                         TEST_INVENTORY_EXIT=code)
                self.assertEqual(result.returncode, expected, result.stderr)
                self.assertFalse(self.capture.exists())

    def test_uuid_explicit_argument_and_crlf_inventory(self):
        result = self.run_script("preflight-gpu.sh", GPU1,
                                 TEST_INVENTORY=GPU0+"\r\n"+GPU1+"\r")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(GPU1, result.stdout)

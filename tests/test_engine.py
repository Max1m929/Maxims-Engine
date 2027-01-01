import io
import json
import os
from pathlib import Path
import secrets
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import launcher
import server


class PreflightTests(unittest.TestCase):
    def test_p100_power_and_device_order(self):
        rows = ("2, GPU-b, Tesla P100-PCIE-16GB, 125.00, 125.00\n"
                "0, GPU-a, Tesla P100-PCIE-16GB, 125.00, 125.00\n")
        with patch.object(launcher.subprocess, "run", return_value=SimpleNamespace(stdout=rows)) as run:
            self.assertEqual(launcher.checked_gpus((0, 2)), "GPU-a,GPU-b")
        run.assert_called_once_with((
            "nvidia-smi", "--query-gpu=index,uuid,name,power.limit,enforced.power.limit",
            "--format=csv,noheader,nounits"), text=True, capture_output=True, check=True, timeout=10)

    def test_power_check_rejects_bad_readings_without_setting_anything(self):
        for row in (
            "1, GPU-b, Tesla P100-PCIE-16GB, 130.00, 125.00",
            "1, GPU-b, Tesla P100-PCIE-16GB, 125.00, 120.00",
            "1, GPU-b, Tesla P100-PCIE-16GB, 125.00, [N/A]",
            "1, GPU-b, Other GPU, 125.00, 125.00",
            "0, GPU-b, Tesla P100-PCIE-16GB, 125.00, 125.00",
        ):
            with self.subTest(row=row):
                output = f"0, GPU-a, Tesla P100-PCIE-16GB, 125.00, 125.00\n{row}\n"
                with patch.object(launcher.subprocess, "run", return_value=SimpleNamespace(stdout=output)) as run:
                    with self.assertRaises(ValueError):
                        launcher.checked_gpus((0, 1))
                    self.assertEqual(run.call_count, 1)

    def test_both_model_pins_check_name_and_exact_size(self):
        for pin in (launcher.MODEL, launcher.PROJECTOR):
            with self.subTest(model=pin[0]):
                path = Path(pin[0])
                with patch.object(Path, "is_file", return_value=True), \
                     patch.object(Path, "resolve", return_value=path), \
                     patch.object(Path, "stat", return_value=SimpleNamespace(st_size=pin[1])):
                    self.assertEqual(launcher.pinned_file(path, pin), path)
                    with self.assertRaises(ValueError):
                        launcher.pinned_file(Path("wrong.gguf"), pin)
                with patch.object(Path, "is_file", return_value=True), \
                     patch.object(Path, "stat", return_value=SimpleNamespace(st_size=pin[1] - 1)):
                    with self.assertRaises(ValueError):
                        launcher.pinned_file(path, pin)

    def test_launcher_uses_fixed_artifacts_and_discards_peer_overrides(self):
        with patch.object(Path, "is_file", return_value=True), patch.object(os, "access", return_value=True):
            paths = launcher.native_paths("quality")
        self.assertEqual([p.relative_to(launcher.ROOT).as_posix() for p in paths],
                         ["build/engine-quality", "build/m5n_tok", "build/vis27"])
        with patch.dict(os.environ, {"HL_MODE": "1", "HL_SELFTEST": "1", "M5N_XCHG": "peer"}):
            argv, env = launcher.launch_spec(SimpleNamespace(profile="quality", peer=False, port=8082, alias="scream-iq"), paths,
                                              Path("model"), Path("projector"), "GPU-a,GPU-b", "test")
        self.assertIn(str(paths[2]), argv)
        self.assertNotIn("test", argv)
        self.assertEqual(env["HL_MODE"], "0")
        self.assertNotIn("HL_SELFTEST", env)
        self.assertEqual(env["M5N_XCHG"], "host")
        self.assertEqual(env["IQ_LONG_K"], "1")
        self.assertEqual(env["M5N_CHUNK"], "1024")
        self.assertEqual(env["M5N_EFFORT"], "high")

    def test_serial_host_defaults_and_invalid_modes(self):
        def spec(**extra):
            args = SimpleNamespace(profile="performance", port=8082, alias="scream-iq", **extra)
            return launcher.launch_spec(args, ["a", "b", "c"], "model", "projector", "GPU-a,GPU-b", "test")
        with patch.dict(os.environ, {"THINK_ON": "1", "THINK_FILE": "foreign", "M5N_XCHG": "peer"}):
            argv, env = spec()
        self.assertEqual(argv[argv.index("--lookup") + 1], "0")
        self.assertEqual([env[x] for x in ("M5N_XCHG", "THINK_ON", "THINK_FILE", "M5N_CHUNK",
                                          "M5N_V55_BOUNDARY", "M5N_V55_TOOL", "M5N_ATS")],
                         ["host", "0", "/dev/zero", "1024", "1", "1", "0"])
        for options in (dict(peer=True), dict(lookup=3), dict(lora=Path(__file__))):
            with self.assertRaises(ValueError):
                spec(**options)

    def test_check_does_not_exec_and_failed_power_blocks_serve(self):
        args = ["launcher.py", "check", "--model", "model", "--mmproj", "projector"]
        with patch.object(launcher.sys, "platform", "linux"), \
             patch.object(launcher.sys, "argv", args), \
             patch.object(launcher, "pinned_file"), patch.object(launcher, "native_paths", return_value=["a","b","c"]), \
             patch.object(launcher.importlib, "import_module"), \
             patch.object(launcher, "checked_gpus") as gpus, \
             patch.object(launcher.os, "execve") as execute, \
             patch.dict(os.environ, {"GOLDEN_API_KEY": secrets.token_hex(24)}), \
             patch.object(launcher.sys, "stdout", io.StringIO()), \
             patch.object(launcher.sys, "stderr", io.StringIO()):
            self.assertEqual(launcher.main(), 0)
            args[1] = "serve"
            gpus.side_effect = ValueError("wrong limit")
            self.assertEqual(launcher.main(), 1)
            execute.assert_not_called()


class MemoryConnection:
    def __init__(self, request):
        self.input = io.BytesIO(request)
        self.output = bytearray()

    def makefile(self, mode, *_):
        if mode != "rb":
            raise ValueError(mode)
        return self.input

    def sendall(self, data):
        self.output.extend(data)

    def settimeout(self, _):
        pass


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.token = secrets.token_hex(24)
        self.args = SimpleNamespace(alias="scream-iq", port=8082, ctx=196608, model="model", mmproj="projector",
                                    engine="engine", vis="vis27", vis_threads=4, vis_max_tokens=512)
        for name, value in (("KEY", self.token), ("A", self.args),
                            ("STATE", dict(server.STATE, ready=True))):
            patcher = patch.object(server, name, value, create=True)
            patcher.start()
            self.addCleanup(patcher.stop)

    def request(self, method, path, body=None, headers=None):
        data = b"" if body is None else json.dumps(body).encode()
        lines = [f"{method} {path} HTTP/1.1", "Host: 127.0.0.1", "Connection: close",
                 f"Content-Length: {len(data)}"]
        lines.extend(headers if headers is not None else [f"Authorization: Bearer {self.token}"])
        connection = MemoryConnection(("\r\n".join(lines) + "\r\n\r\n").encode() + data)
        server.H(connection, ("127.0.0.1", 0), None)
        head, _, payload = bytes(connection.output).partition(b"\r\n\r\n")
        return int(head.split()[1]), payload

    def test_api_requires_token_before_routing_or_reading(self):
        for headers in ([], ["Authorization: Bearer wrong"], [f"Authorization: Bearer {self.token}"] * 2):
            for method, path in (("GET", "/health"), ("GET", "/props"), ("GET", "/v1/models"),
                                 ("POST", "/v1/chat/completions")):
                with self.subTest(method=method, path=path, header_count=len(headers)):
                    self.assertEqual(self.request(method, path, headers=headers)[0], 401)

    def test_health_profile_and_json_validation(self):
        server.STATE["ready"] = False
        self.assertEqual(self.request("GET", "/health")[0], 503)
        server.STATE["ready"] = True
        self.assertEqual(self.request("GET", "/health")[0], 200)
        status, body = self.request("GET", "/props")
        self.assertEqual(status, 200)
        profile = json.loads(body)
        self.assertEqual(profile["default_generation_settings"]["n_ctx"], 196608)
        self.assertEqual(profile["default_effort"], "high")
        self.assertTrue(profile["modalities"]["vision"])
        self.assertEqual(self.request("POST", "/v1/chat/completions", [])[0], 400)

    def test_text_chat_json_and_sse_use_high_and_output_cap(self):
        for streaming in (False, True):
            with self.subTest(streaming=streaming):
                engine = Mock()
                engine.line.side_effect = ["T 41", "DONE 1 2 3 4 stop 0 0 0"]
                with patch.object(server, "ENGINE", engine), \
                     patch.object(server.H, "_gone", return_value=False), \
                     patch.object(server, "render", return_value="prompt", create=True) as render, \
                     patch.object(server.TOK, "ids", return_value=[1, 2]), \
                     patch.object(server, "CONTROL", set(), create=True), \
                     patch.object(server, "token_bytes", return_value=b"Hello"):
                    status, payload = self.request("POST", "/v1/chat/completions",
                                                   {"messages": [], "stream": streaming, "max_tokens": 200000})
                self.assertEqual(status, 200)
                self.assertEqual(render.call_args.args[2], "high")
                engine.send.assert_called_once_with("GEN 131072 temperature=0.0 top_p=0.95 1,2")
                if streaming:
                    self.assertIn(b"data: [DONE]", payload)
                    self.assertIn(b"Hello", payload)
                else:
                    self.assertEqual(json.loads(payload)["choices"][0]["message"]["content"], "Hello")

    def test_native_engine_uses_gpu_vision_and_lookup_three(self):
        with patch.object(server, "start_child") as spawn, patch.object(server.threading, "Thread"):
            server.Engine()
        spawn.assert_called_once_with(["engine", "--serve", "--native", "model", "--max-context", "196608",
                                       "--vision", "--lookup", "3"])

    def test_listener_binds_only_loopback_and_cleans_up_on_native_exit(self):
        context = Mock()
        context.__enter__ = Mock(return_value=Mock())
        context.__exit__ = Mock(return_value=False)
        with patch.object(server, "ENGINE", None), patch.object(server, "VIS", None), \
             patch.object(server, "Engine") as engine, patch.object(server, "Vis"), \
             patch.object(server, "ThreadingHTTPServer", return_value=context) as bind, \
             patch.object(server.tempfile, "TemporaryDirectory", return_value=context), \
             patch.object(server, "stop_children") as stop:
            engine.return_value.p.poll.return_value = 1
            self.assertEqual(server.serve(), 1)
        bind.assert_called_once_with(("127.0.0.1", 8082), server.H)
        stop.assert_called_once_with()

    def test_vision_uses_gpu_embedding_in_geni_and_rejects_remote_images(self):
        with self.assertRaises(ValueError):
            server._img_source({"image_url": {"url": "https://example.invalid/image.png"}})
        messages, pics = server.take_images([{"content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,cGl4"}}
        ]}])
        self.assertEqual(pics, [b"pix"])
        with tempfile.TemporaryDirectory(dir=launcher.ROOT) as folder:
            engine = Mock()
            vis = server.Vis(folder)
            vis.p = SimpleNamespace(poll=lambda: None, stdin=io.BytesIO(), stdout=io.BytesIO(b"ok 2 1 77\n"))

            def gpu_encode(command):
                verb, gpu_output = command.split("\t")
                self.assertTrue(verb.startswith("VIS "))
                Path(gpu_output).write_bytes(b"GPU embeddings")

            engine.send.side_effect = gpu_encode
            engine.line.return_value = "VIS 2"
            with patch.object(server, "ENGINE", engine), patch.object(server, "VIS", vis), \
                 patch.object(server.TOK, "ids", return_value=[1]):
                ids, embeddings, keys = server.prompt_ids(messages[0]["content"][0]["text"], pics)
                self.assertEqual(Path(embeddings).read_bytes(), b"GPU embeddings")
                self.assertEqual(ids, [1, server.IMG_PAD, server.IMG_PAD, 77])
                command = server.gen_line(ids, 10, {}, embeddings, keys)
                self.assertTrue(command.startswith("GENI 10 img_keys="))
                self.assertIn(embeddings, command)
            engine.send.assert_called_once()


if __name__ == "__main__":
    unittest.main()

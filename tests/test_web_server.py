"""Local HTTP/job boundary checks; fake subprocesses never train or read data."""
import http.client
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from GUI.web_jobs import (JobManager, MAX_LOG_BYTES, command_for, normalize_history,
                          validate_request)
from GUI.web_server import LocalServer
from GUI import web_server

SHOTS = [{"shot_id": f"shot{i}", "diode": "SMAJ400A", "load_ohm": 81.3} for i in range(3)]
FAKE = r'''
import json, os, pathlib, signal, subprocess, sys, time
c=json.loads(sys.argv[1])
p=pathlib.Path('results')/c['study']
p.mkdir(parents=True)
for sid in c['shot_ids']:
    f=p/'folds'/sid
    f.mkdir(parents=True)
    (f/'training_history.json').write_text(json.dumps([
        {'epoch':1,'loss':4.,'data_loss':3.,'pde_loss':1.},
        {'epoch':2,'loss':2.,'data_loss':1.5,'pde_loss':.5}]))
print('TRAINING READY',flush=True)
if 'spawn' in c['study']:
    child=subprocess.Popen([sys.executable,'-c',
        'import signal,time;signal.signal(signal.SIGINT,signal.SIG_IGN);time.sleep(60)'])
    (p/'child_pid.txt').write_text(str(child.pid))
if 'hang' in c['study'] or 'spawn' in c['study']:
    signal.signal(signal.SIGINT,signal.SIG_IGN)
    time.sleep(60)
if 'failure' in c['study']:
    print('intentional fake failure',flush=True)
    raise SystemExit(2)
for sid in c['shot_ids']:
    f=p/'folds'/sid
    (f/'checkpoint.pt').write_text('fake, never loaded')
    (f/'frozen.json').write_text('{}')
print('x'*30000,flush=True)
'''


def eventually(function, timeout=5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = function()
        if value:
            return value
        time.sleep(.025)
    raise AssertionError("Condition did not become true")


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # An orphan may be briefly retained as a zombie by the container/WSL init.
    status = Path(f"/proc/{pid}/stat")
    return not (status.exists() and status.read_text().split()[2] == "Z")


class RequestValidationTests(unittest.TestCase):
    def request(self, **updates):
        return {"model": "current_pinn", "study": "fresh", **updates}

    def test_fixed_command_adapter_and_full_training_cohort(self):
        config = validate_request(self.request(shot_ids=["shot1"]), SHOTS, max_workers=16)
        argv = command_for(config, root="/repo", python="/repo/venv/bin/python")
        self.assertEqual(argv[:4], ["/repo/venv/bin/python", "-B", "-u", "/repo/main.py"])
        self.assertIn("--setup", argv)
        self.assertEqual(argv[argv.index("--shot")+1], "shot1")
        self.assertNotIn("--experiment-ids", argv)
        self.assertNotIn("--n-experiments", argv)
        self.assertIn("--refine-current-init", argv)
        self.assertEqual(argv[argv.index("--epochs")+1], "1000")
        with self.assertRaises(ValueError):
            validate_request(self.request(model="early_pinn"), SHOTS)
        argv = command_for(validate_request(self.request(), SHOTS))
        self.assertFalse(any("xyce" in arg.lower() for arg in argv))
        self.assertNotIn("--shot", argv)

    def test_invalid_settings_cannot_form_a_command(self):
        cases = [dict(study="../data"), dict(study="_checks"), dict(study="a/b"),
                 dict(model="os.system"), dict(command="rm -rf"), dict(xyce_exe="bad"),
                 dict(epochs=True), dict(epochs=0), dict(epochs=100001), dict(depth=33),
                 dict(hidden=513), dict(workers=17), dict(workers=1.5), dict(skip_xyce=1), dict(skip_xyce=True),
                 dict(shot_ids=[]), dict(shot_ids=["shot0", "shot1"]),
                 dict(shot_ids=["shot0", "shot0"]), dict(shot_ids=["outside"])]
        for update in cases:
            with self.subTest(update=update), self.assertRaises(ValueError):
                validate_request(self.request(**update), SHOTS, max_workers=16)

    def test_progress_normalizes_both_models_and_limits_display_points(self):
        rows = normalize_history([{"epoch": 1, "total": 4, "data": 3, "pde": 1},
                                  {"epoch": 2, "loss": 2, "data_loss": 1, "pde_loss": float("nan")}])
        self.assertEqual(rows[0], {"epoch": 1, "total": 4, "data": 3, "physics": 1})
        self.assertIsNone(rows[1]["physics"])
        long = normalize_history([{"epoch": n, "loss": n} for n in range(10001)])
        self.assertEqual(len(long), 1200)
        self.assertEqual((long[0]["epoch"], long[-1]["epoch"]), (0, 10000))


class BrowserLaunchTests(unittest.TestCase):
    def test_wsl_uses_windows_browser_without_interpreting_url_as_source(self):
        url = "http://127.0.0.1:8765/?label='quoted'&value=$(not_a_command)"
        with patch.object(web_server.platform, "release", return_value="6.6-microsoft-standard-WSL2"), \
                patch.object(web_server.subprocess, "run") as launched, \
                patch.object(web_server.webbrowser, "open") as linux_browser:
            self.assertTrue(web_server.open_browser(url))
        argv = launched.call_args.args[0]
        self.assertEqual(argv[:4], ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command"])
        self.assertNotIn(url, argv[-1])
        encoded = argv[-1].split("FromBase64String('")[1].split("')")[0]
        self.assertEqual(web_server.base64.b64decode(encoded).decode("utf-8"), url)
        self.assertEqual(launched.call_args.kwargs["timeout"], 15)
        linux_browser.assert_not_called()

    def test_other_desktops_keep_the_default_browser(self):
        with patch.object(web_server.platform, "release", return_value="6.6-generic"), \
                patch.object(web_server.webbrowser, "open", return_value=True) as browser, \
                patch.object(web_server.subprocess, "run") as windows_browser:
            self.assertTrue(web_server.open_browser("http://127.0.0.1:8765/"))
        browser.assert_called_once_with("http://127.0.0.1:8765/")
        windows_browser.assert_not_called()

    def test_missing_windows_launcher_is_nonfatal(self):
        with patch.object(web_server.platform, "release", return_value="microsoft"), \
                patch.object(web_server.subprocess, "run", side_effect=FileNotFoundError), \
                patch.object(web_server.webbrowser, "open") as linux_browser:
            self.assertFalse(web_server.open_browser("http://127.0.0.1:8765/"))
        linux_browser.assert_not_called()

    def test_failed_browser_open_still_serves_and_closes(self):
        with patch.object(web_server, "LocalServer") as factory, \
                patch.object(web_server, "open_browser", return_value=False) as browser, \
                redirect_stdout(StringIO()) as output:
            server = factory.return_value
            server.url = "http://127.0.0.1:49152/"
            server.serve_forever.side_effect = KeyboardInterrupt
            self.assertEqual(web_server.main(["--port", "0"]), 0)
        browser.assert_called_once_with(server.url)
        self.assertIn("server will keep running", output.getvalue())
        self.assertIn(server.url, output.getvalue())
        server.serve_forever.assert_called_once()
        server.server_close.assert_called_once()

    def test_no_open_skips_launcher_and_interrupted_launch_cleans_up(self):
        for argv in (["--no-open"], []):
            with self.subTest(argv=argv), patch.object(web_server, "LocalServer") as factory, \
                    patch.object(web_server, "open_browser", side_effect=KeyboardInterrupt) as browser, \
                    redirect_stdout(StringIO()):
                server = factory.return_value
                server.serve_forever.side_effect = KeyboardInterrupt
                self.assertEqual(web_server.main(argv), 0)
                if argv:
                    browser.assert_not_called()
                    server.serve_forever.assert_called_once()
                else:
                    server.serve_forever.assert_not_called()
                server.server_close.assert_called_once()


@unittest.skipUnless(os.name == "posix", "Owned process groups require WSL/Linux")
class LocalServerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "GUI").mkdir()
        for name, contents in (("training_demo.html", "<!doctype html><h1>PINN training demo</h1>"),
                               ("training_demo.css", "body{}"),
                               ("demo_training.js", "/* training controls */"),
                               ("live.html", "<!doctype html><h1>Local training</h1>"),
                               ("live.js", "/* local */"), ("live.css", "body{}")):
            (self.root / "GUI" / name).write_text(contents)
        self.fake = self.root / "fake.py"
        self.fake.write_text(FAKE)
        self.launches = []
        def command(config, **unused):
            self.launches.append(config.copy())
            return [sys.executable, "-B", "-u", str(self.fake), json.dumps(config)]
        self.manager = JobManager(self.root, shots=SHOTS, command_builder=command, cancel_grace_s=.15)
        self.api_calls = []
        def list_studies(root):
            self.api_calls.append("list")
            return [{"study": "saved"}]
        def summary(root, name):
            self.api_calls.append(("summary", name))
            return {"study": name, "status": "saved"}
        def comparison(root, studies, shot):
            self.api_calls.append(("comparison", studies, shot))
            return {"studies": studies, "shot_id": shot}
        def scores(root, name):
            self.api_calls.append(("scores", name))
            return {"name": name, "workflow_complete": True, "rows": []}
        self.server = LocalServer(("127.0.0.1", 0), root=self.root, manager=self.manager,
            results_api=SimpleNamespace(list_studies=list_studies,
                study_summary=summary, study_scores=scores, comparison=comparison))
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": .02})
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(2)
        self.temp.cleanup()

    def http(self, path, method="GET", body=None, headers=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.server.server_address[1], timeout=5)
        data = json.dumps(body).encode() if body is not None else None
        base = {"Content-Type": "application/json", "X-CSRF-Token": self.server.token}
        base.update(headers or {})
        connection.request(method, path, body=data, headers=base)
        response = connection.getresponse()
        result = response.read()
        status, content_type = response.status, response.getheader("Content-Type")
        connection.close()
        return status, json.loads(result) if content_type.startswith("application/json") else result

    def start(self, study, **updates):
        status, job = self.http("/api/jobs", "POST", {"model": "current_pinn", "study": study,
                                                     "epochs": 2, **updates})
        self.assertEqual(status, 201, job)
        return job

    def wait_job(self, identity):
        return eventually(lambda: (j if (j := self.manager.get(identity))["status"] in
                                   {"completed", "failed", "cancelled"} else None))

    def test_bootstrap_assets_and_readonly_results_routes(self):
        status, result = self.http("/api/bootstrap")
        self.assertEqual(status, 200)
        self.assertEqual(result["csrf_token"], self.server.token)
        self.assertEqual(len(result["shots"]), 3)
        self.assertEqual(result["capabilities"]["prediction_backend"], "native")
        self.assertNotIn("xyce_available", result["capabilities"])
        self.assertEqual(self.http("/"), (200, b"<!doctype html><h1>PINN training demo</h1>"))
        self.assertEqual(self.http("/training_demo.css")[0], 200)
        self.assertEqual(self.http("/demo_training.js")[0], 200)
        self.assertEqual(self.http("/workspace")[0], 404)
        self.assertNotIn("slideshow_url", result)
        self.assertNotIn("metrics_report_url", result)
        self.assertEqual(self.http("/api/studies")[1], {"studies": [{"study": "saved"}]})
        self.assertEqual(self.http("/api/studies/saved")[1]["status"], "saved")
        status, result = self.http("/api/studies/saved/scores")
        self.assertEqual(status, 200)
        self.assertEqual(result["name"], "saved")
        self.assertTrue(result["workflow_complete"])
        self.assertEqual(self.http("/api/studies/saved/scores?unused=1")[0], 400)
        self.assertEqual(self.http("/api/studies/..%2Fdata/scores")[0], 403)
        status, result = self.http("/api/comparison?studies=a,b&shot=shot1")
        self.assertEqual(status, 200)
        self.assertEqual(result["studies"], ["a", "b"])
        self.assertFalse(self.launches)

    def test_real_subprocess_completion_failure_and_log_bound(self):
        job = self.start("complete", shot_ids=["shot1"])
        result = self.wait_job(job["id"])
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["returncode"], 0)
        self.assertEqual(result["progress"]["total_folds"], 1)
        self.assertEqual(result["progress"]["completed_folds"], 1)
        self.assertEqual(result["progress"]["folds"][0]["history"][-1]["physics"], .5)
        self.assertLessEqual(len(result["log_tail"].encode()), MAX_LOG_BYTES)
        self.assertEqual(self.http("/api/jobs/" + job["id"])[0], 200)
        self.assertEqual(self.http("/api/jobs")[1]["jobs"][0]["id"], job["id"])
        self.assertEqual(self.http("/api/jobs", "POST", {"model": "current_pinn", "study": "complete"})[0], 409)
        failed = self.start("failure")
        result = self.wait_job(failed["id"])
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["returncode"], 2)
        self.assertIn("intentional fake failure", result["log_tail"])

    def test_cancel_kills_child_group_and_gates_heldout_results(self):
        job = self.start("spawn_cancel")
        path = self.root / "results/spawn_cancel/child_pid.txt"
        eventually(path.exists)
        child = int(path.read_text())
        eventually(lambda: alive(child))
        self.assertEqual(self.http("/api/studies/spawn_cancel")[0], 409)
        self.assertEqual(self.http("/api/studies/spawn_cancel/scores")[0], 409)
        self.assertEqual(self.http("/api/comparison?studies=spawn_cancel&shot=shot0")[0], 409)
        self.assertEqual(self.http("/saved/spawn_cancel/viewer.html")[0], 409)
        self.assertNotIn(("summary", "spawn_cancel"), self.api_calls)
        self.assertNotIn(("scores", "spawn_cancel"), self.api_calls)
        status, result = self.http("/api/jobs/" + job["id"] + "/cancel", "POST", {})
        self.assertEqual(status, 200)
        result = self.wait_job(job["id"])
        self.assertEqual(result["status"], "cancelled")
        eventually(lambda: not alive(child))
        self.assertTrue((self.manager.session / job["id"] / "job.log").exists())
        self.assertTrue(path.exists())  # Cancellation preserves partial outputs.

    def test_shutdown_cleans_owned_process_and_rejects_further_jobs(self):
        job = self.start("spawn_shutdown")
        path = self.root / "results/spawn_shutdown/child_pid.txt"
        eventually(path.exists)
        child = int(path.read_text())
        self.manager.close()
        self.assertEqual(self.manager.get(job["id"])["status"], "cancelled")
        eventually(lambda: not alive(child))
        with self.assertRaises(RuntimeError):
            self.manager.create({"model": "current_pinn", "study": "after_close"})

    def test_host_origin_token_contenttype_and_invalid_payload_never_launch(self):
        payload = {"model": "current_pinn", "study": "blocked"}
        for headers, expected in [({"Host": "evil.example"}, 403),
                                  ({"Origin": "https://evil.example"}, 403),
                                  ({"Origin": "null"}, 403),
                                  ({"X-CSRF-Token": "wrong"}, 403),
                                  ({"Content-Type": "text/plain"}, 415)]:
            with self.subTest(headers=headers):
                self.assertEqual(self.http("/api/jobs", "POST", payload, headers)[0], expected)
        self.assertEqual(self.http("/api/bootstrap", headers={"Host": "evil.example"})[0], 403)
        self.assertEqual(self.http("/api/jobs", "POST", {**payload, "epochs": True})[0], 400)
        self.assertEqual(self.http("/api/jobs", "POST", {**payload, "epochs": float("nan")})[0], 400)
        self.assertEqual(self.http("/api/jobs", "POST", {**payload, "argv": "anything"})[0], 400)
        self.assertEqual(self.http("/api/jobs", "POST", {**payload, "unused": "x"*17000})[0], 413)
        self.assertFalse(self.launches)

    def test_fresh_name_and_single_active_job_do_not_precreate_study(self):
        job = self.start("hang_first")
        self.assertEqual(self.http("/api/jobs", "POST", {"model": "current_pinn", "study": "second"})[0], 409)
        self.assertFalse((self.root / "results/second").exists())
        self.assertEqual(len(self.launches), 1)
        self.manager.cancel(job["id"])
        self.wait_job(job["id"])

    def test_launch_failure_retains_log_and_clear_failed_status(self):
        self.manager.command_builder = lambda config, **unused: ["/definitely/missing/python"]
        job = self.start("missing_executable")
        self.assertEqual(job["status"], "failed")
        self.assertIsNone(job["returncode"])
        self.assertIn("No such file", job["error"])
        self.assertTrue((self.manager.session / job["id"] / "job.json").exists())

    def test_saved_static_confinement_missing_files_and_no_checkpoint_download(self):
        saved = self.root / "results/saved"
        saved.mkdir()
        (saved / "viewer.html").write_text("saved, do not refresh")
        (saved / "checkpoint.pt").write_text("not served")
        private = self.root / "references"
        private.mkdir()
        (private / "private.json").write_text('{"private":true}')
        (saved / "escape.json").symlink_to(private / "private.json")
        (self.root / "results/outside").symlink_to(private, target_is_directory=True)
        self.assertEqual(self.http("/saved/saved/viewer.html"), (200, b"saved, do not refresh"))
        for path in ("/saved/saved/../outside/private.json", "/saved/saved/%2e%2e/private.json",
                     "/saved/saved/checkpoint.pt", "/saved/saved/escape.json", "/saved/outside/private.json",
                     "/saved/_checks/anything.json", "/references/private.json"):
            with self.subTest(path=path):
                self.assertIn(self.http(path)[0], (400, 403, 404))
        self.assertEqual(self.http("/saved/saved/missing.html")[0], 404)
        self.assertEqual(sorted(p.name for p in saved.iterdir()), ["checkpoint.pt", "escape.json", "viewer.html"])
        self.assertFalse(self.launches)

    def test_loopback_binding_is_fixed(self):
        with self.assertRaises(ValueError):
            LocalServer(("0.0.0.0", 0), root=self.root, manager=self.manager)

    def test_hide_completed_run_preserves_files_and_persists_after_restart(self):
        job = self.start("remove_demo")
        self.wait_job(job["id"])
        study = self.root / "results/remove_demo"
        before = {str(p.relative_to(study)): p.read_bytes() for p in study.rglob("*") if p.is_file()}
        self.assertEqual(self.http(f"/api/jobs/{job['id']}/hide", "POST", {})[0], 200)
        self.assertEqual(self.http("/api/jobs")[1]["jobs"], [])
        self.assertEqual(before, {str(p.relative_to(study)): p.read_bytes()
                                 for p in study.rglob("*") if p.is_file()})
        replacement = JobManager(self.root, shots=SHOTS)
        try:
            self.assertEqual(replacement.hidden_studies(), {"remove_demo"})
        finally:
            replacement.close()

    def test_hide_saved_run_filters_study_picker(self):
        study = self.root / "results/saved"
        study.mkdir()
        (study / "study_config.json").write_text(json.dumps({
            "prediction_backend": "native", "known_shots": SHOTS,
            "run_config": {"target_mode": "voltage", "circuit_mode": "report-node"}}))
        self.assertEqual(self.http("/api/jobs/saved%3Asaved/hide", "POST", {})[0], 200)
        self.assertEqual(self.http("/api/studies")[1]["studies"], [])
        self.assertTrue((study / "study_config.json").exists())

    def test_hide_rejects_active_invalid_and_unauthorized_requests(self):
        job = self.start("hang_remove")
        route = f"/api/jobs/{job['id']}/hide"
        self.assertEqual(self.http(route, "POST", {})[0], 409)
        self.assertEqual(self.http(route, "POST", {}, {"X-CSRF-Token": "wrong"})[0], 403)
        self.assertEqual(self.http(route, "POST", {"delete": True})[0], 400)
        self.assertIn(self.http("/api/jobs/saved%3A..%2Fdata/hide", "POST", {})[0], (403, 404))
        self.assertEqual(self.http("/api/jobs/unknown/hide", "POST", {})[0], 404)
        self.assertEqual(self.manager.hidden_studies(), set())
        self.manager.cancel(job["id"])
        self.wait_job(job["id"])

    def test_profile_endpoint_is_guarded_and_overlays_worker_state(self):
        route = "/api/studies/saved/profile"
        with patch.object(self.manager, "profile", return_value={"study": "saved", "status": "profiling"}) as start:
            self.assertEqual(self.http(route, "POST", {}, {"X-CSRF-Token": "wrong"})[0], 403)
            self.assertEqual(self.http(route, "POST", {"command": "unsafe"})[0], 400)
            start.assert_not_called()
            self.assertEqual(self.http(route, "POST", {})[0], 202)
            start.assert_called_once_with("saved")
        with patch.object(self.manager, "profile_status", return_value={"status": "profiling"}):
            self.assertEqual(self.http("/api/studies/saved/scores")[1]["cost_status"], "profiling")
        with patch.object(self.manager, "profile_status", return_value={"status": "failed", "error": "profiler failed"}):
            with patch.object(self.server.results_api, "study_scores", return_value={
                    "name": "saved", "rows": [
                        {"inference_mflop": None, "cost_status": "not_profiled"},
                        {"inference_mflop": 4.5, "cost_status": "completed"}]}):
                result = self.http("/api/studies/saved/scores")[1]
            self.assertEqual(result["cost_status"], "failed")
            self.assertEqual(result["cost_error"], "profiler failed")
            self.assertEqual(result["rows"][0]["cost_status"], "failed")
            self.assertEqual(result["rows"][0]["cost_error"], "profiler failed")
            self.assertEqual(result["rows"][1]["cost_status"], "completed")

    def test_profile_worker_is_owned_deduplicated_and_stopped_on_close(self):
        self.manager.profile_command_builder = lambda name, **unused: [
            sys.executable, "-B", "-u", str(self.fake), json.dumps({
                "study": name, "shot_ids": ["shot0"]})]
        with patch("GUI.live_cost.cost_snapshot", return_value={"cost_status": "not_profiled"}), \
                patch("GUI.live_scores.study_scores", return_value={"workflow_complete": True}):
            first = self.manager.profile("spawn_profile")
            process = self.manager.profiles["spawn_profile"].process
            self.assertEqual(first["status"], "profiling")
            self.assertEqual(self.manager.profile("spawn_profile")["status"], "profiling")
            self.assertIs(self.manager.profiles["spawn_profile"].process, process)
            with self.assertRaises(FileExistsError):
                self.manager.profile("another_profile")
        path = self.root / "results/spawn_profile/child_pid.txt"
        eventually(path.exists)
        child = int(path.read_text())
        self.manager.close()
        eventually(lambda: not alive(child))
        self.assertEqual(self.manager.profile_status("spawn_profile")["status"], "cancelled")
        self.assertTrue(path.exists())

    def test_server_never_discovers_an_external_simulator(self):
        with patch("shutil.which", side_effect=AssertionError("External simulator discovery")):
            server = LocalServer(("127.0.0.1", 0), root=self.root, manager=self.manager)
            try:
                self.assertFalse(hasattr(server, "has_xyce"))
            finally:
                server.server_close()

    def test_metadata_change_rejects_launch_without_touching_study(self):
        setup = self.root / "experimental_setup"
        setup.mkdir()
        (setup / "experiments.csv").write_text("changed experiment metadata")
        status, result = self.http("/api/jobs", "POST", {"model": "current_pinn", "study": "changed"})
        self.assertEqual(status, 400)
        self.assertIn("metadata changed", result["message"])
        self.assertFalse(self.launches)
        self.assertFalse((self.root / "results/changed").exists())


if __name__ == "__main__":
    unittest.main()

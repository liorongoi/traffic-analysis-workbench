import os
import time
from datetime import datetime, timedelta, timezone

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from trafficwb.detect import Detection
from trafficwb.web.app import create_app

W, H = 640, 360
OLD = datetime(2026, 10, 1, tzinfo=timezone.utc).timestamp()
H1 = {"X-TWB": "1"}


def scene(k):
    rng = np.random.default_rng(1)
    img = np.full((H, W, 3), 90, np.uint8)
    for _ in range(60):
        p1 = tuple(int(v) for v in rng.integers(0, [W, H]))
        p2 = tuple(int(v) for v in rng.integers(0, [W, H]))
        cv2.line(img, p1, p2, tuple(int(c) for c in rng.integers(0, 200, 3)), 2)
    img = cv2.add(img, np.random.default_rng(k).integers(0, 6, img.shape, dtype=np.uint8))
    cv2.rectangle(img, (100, 250), (130, 270), (0, 0, 255), -1)
    cv2.rectangle(img, (400, 100), (430, 120), (0, 0, 255), -1)
    return img


class Fake:
    def __init__(self, delay=0.0):
        self.delay = delay

    def describe(self):
        return {"model": {"name": "fake", "version": "1", "sha256": "0" * 64}, "preprocessing": {}}

    def detect(self, img):
        time.sleep(self.delay)
        mask = np.all(np.abs(img.astype(int) - (0, 0, 255)) <= 8, axis=2).astype(np.uint8)
        n, _, st, _ = cv2.connectedComponentsWithStats(mask)
        return [Detection((float(x), float(y), float(x + w), float(y + h)), "car", 0.9, {"car": 0.9})
                for x, y, w, h, a in st[1:] if a > 30]


def ts(i):
    return (datetime(2026, 10, 21, tzinfo=timezone.utc) + timedelta(minutes=10 * i)).strftime("%Y%m%dT%H%M%SZ")


@pytest.fixture
def env(tmp_path):
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    out.mkdir()
    for k in range(6):
        p = src / f"CAM7_{ts(k)}.jpg"
        cv2.imwrite(str(p), scene(k), [cv2.IMWRITE_JPEG_QUALITY, 97])
        os.utime(p, (OLD, OLD))
    (src / "notes.jpg").write_bytes(b"x")
    return tmp_path, src, out


def client(tmp_path, delay=0.0):
    app = create_app(tmp_path / "data", detector_factory=lambda: (Fake(delay), {"task": "vehicle_detection"}),
                     start_monitoring=False, stability_seconds=0)
    return TestClient(app)


def direct_access(c):
    assert c.get("/api/health").json()["status"] == "ok"
    return c


def mission(c, src, out, processing="one_time"):
    body = {"name": "Route 6", "country": "IL", "iana_zone": "Asia/Jerusalem", "source_dir": str(src),
            "include_subdirs": False, "processing": processing, "output_dir": str(out), "export_formats": ["csv"]}
    v = c.post("/api/missions/validate", json=body, headers=H1).json()
    assert v["errors"] == []
    return c.post("/api/missions", json=body, headers=H1).json()["id"]


def wait_job(c, mid, timeout=30):
    t = time.time()
    while time.time() - t < timeout:
        j = c.get(f"/api/missions/{mid}").json()["job"]
        if j and j["state"] in ("finished", "cancelled", "failed"):
            return j
        time.sleep(0.1)
    raise AssertionError("job did not finish")


def test_no_sign_in_required_but_mutations_need_application_header(env):
    tmp, src, out = env
    c = client(tmp)
    assert c.get("/api/health").status_code == 200
    assert c.get("/api/session").status_code == 404
    assert c.post("/api/login", json={"username": "x", "password": "y"}, headers=H1).status_code in (404, 405)
    assert c.get("/api/missions").status_code == 200
    assert c.post("/api/missions/validate", json={}, headers={}).status_code == 403


def test_job_snapshot_reports_nonblocking_resource_usage():
    from trafficwb.web.jobs import Job
    usage = Job("m", "process").snapshot()["resource_usage"]
    assert usage is not None
    assert 0 <= usage["process_cpu_percent"]
    assert usage["process_rss_bytes"] > 0
    assert usage["system_memory_available_bytes"] > 0
    assert usage["system_memory_total_bytes"] >= usage["system_memory_available_bytes"]


def test_offline_timezone_preview_uses_capture_date_rules(env):
    tmp, _, _ = env
    c = client(tmp)
    winter = c.post("/api/time-preview", json={"iana_zone": "Europe/Riga", "utc": "2026-01-01T12:00:00Z"}, headers=H1).json()
    summer = c.post("/api/time-preview", json={"iana_zone": "Europe/Riga", "utc": "2026-07-01T12:00:00Z"}, headers=H1).json()
    assert winter["offset"] == "UTC+02:00" and winter["is_dst"] is False
    assert summer["offset"] == "UTC+03:00" and summer["is_dst"] is True
    assert c.post("/api/time-preview", json={"iana_zone": "No/Such_Zone", "utc": "2026-07-01T12:00:00Z"},
                  headers=H1).status_code == 400


def test_wizard_preview_create_process_review_export(env):
    tmp, src, out = env
    c = direct_access(client(tmp))
    prev = c.post("/api/source-preview", json={"source_dir": str(src), "include_subdirs": False}, headers=H1).json()
    ok = [f for f in prev["files"] if f["ok"]]
    bad = [f for f in prev["files"] if not f["ok"]]
    assert len(ok) == 6 and ok[0]["precision"] == "second" and bad[0]["file"] == "notes.jpg"
    ref = c.get("/api/reference").json()
    assert ref["country_zones"]["IL"] == "Asia/Jerusalem" and "Asia/Tehran" in ref["zones"]
    mid = mission(c, src, out)
    c.post(f"/api/missions/{mid}/job", headers=H1)
    job = wait_job(c, mid)
    assert job["state"] == "finished" and job["done"] == 6
    res = c.post(f"/api/missions/{mid}/results", json={}, headers=H1).json()
    assert res["total"] == 6 and all(r["vehicle_count"] == 2 for r in res["rows"])
    vid = res["rows"][0]["source_version_id"]
    item = c.post(f"/api/missions/{mid}/items/{vid}", json={}, headers=H1).json()
    ids = [r["source_version_id"] for r in res["rows"]]
    pos = item["position"]
    assert {k: pos[k] for k in ("index", "total", "prev", "next")} == {"index": 1, "total": 6, "prev": None, "next": ids[1]}
    assert pos["next_unreviewed"] == ids[1] and pos["unreviewed"] == 6 and [a["id"] for a in pos["around"]] == ids
    # The review screen asks for the marks and the place in the list apart, so the marks do not wait for the list.
    alone = c.post(f"/api/missions/{mid}/items/{vid}?position=false", json={}, headers=H1).json()
    assert "position" not in alone and alone["objects"] == item["objects"]
    assert c.post(f"/api/missions/{mid}/items/{vid}/position", json={}, headers=H1).json() == pos
    assert c.post(f"/api/missions/{mid}/items/999999/position", json={}, headers=H1).status_code == 404
    listed = c.get("/api/missions").json()["missions"][0]["review"]
    assert listed == {"unreviewed": 6, "first_unreviewed": ids[0], "approved": 0, "processed": 6, "latest": ids[-1]}
    # The polled list leaves the review figures out; one mission can be asked for alone; a warning is said in words.
    brief = c.get("/api/missions?brief=true").json()["missions"][0]
    assert brief["review"] is None and brief["id"] == mid
    one = c.get(f"/api/missions?id={mid}").json()["missions"]
    assert [x["id"] for x in one] == [mid] and one[0]["review"] == listed
    assert c.get("/api/missions?id=nope").json()["missions"] == []
    assert brief["attention"]["severity"] == "warning" and brief["attention"]["message"].startswith("1 file(s)")
    assert item["local"]["time"].endswith("+03:00") and len(item["objects"]) == 2
    uid = item["objects"][0]["uid"]
    assert c.patch(f"/api/missions/{mid}/items/{vid}/objects/{uid}", json={"action": "remove"}, headers=H1).status_code == 200
    r = c.post(f"/api/missions/{mid}/items/{vid}/objects", json={"box": [500, 300, 540, 330], "cls": "truck"}, headers=H1)
    assert r.status_code == 200
    bad = c.post(f"/api/missions/{mid}/items/{vid}/objects", json={"box": [600, 300, 900, 330], "cls": "car"}, headers=H1)
    assert bad.status_code == 400 and "outside" in bad.json()["message"]
    assert c.post(f"/api/missions/{mid}/items/{vid}/decision/approve", headers=H1).json()["review_status"] == "approved"
    p = c.post(f"/api/missions/{mid}/approve-all/preview", json={}, headers=H1).json()
    assert p["count"] == 5
    assert c.post(f"/api/missions/{mid}/approve-all/commit", json={"token": p["token"]}, headers=H1).status_code == 200
    assert c.post(f"/api/missions/{mid}/approve-all/commit", json={"token": p["token"]}, headers=H1).status_code == 409
    statuses = {r["review_status"] for r in c.post(f"/api/missions/{mid}/results", json={}, headers=H1).json()["rows"]}
    assert statuses == {"approved", "bulk_approved_unreviewed"}
    img = c.get(f"/api/missions/{mid}/images/{vid}")
    assert img.status_code == 200 and img.headers["content-type"] == "image/jpeg"
    th = c.get(f"/api/missions/{mid}/thumbs/{vid}?w=160")
    assert th.status_code == 200 and cv2.imdecode(np.frombuffer(th.content, np.uint8), 1).shape[1] == 160
    ex = c.post(f"/api/missions/{mid}/export", json={}, headers=H1).json()
    assert len(ex["files"]) == 2 and all(os.path.isfile(f) for f in ex["files"])


def test_quick_start_fills_in_a_mission_from_its_folder(env):
    tmp, src, out = env
    c = direct_access(client(tmp))
    q = c.post("/api/quick-start", json={"source_dir": str(src)}, headers=H1).json()
    assert q["images"] == 7 and q["readable"] == 6 and q["input_type"] == "images"
    # "src" says nothing about the camera, so the name comes from the folder above it.
    assert q["name"] == f"{' '.join(tmp.name.replace('_', ' ').split())}, 21 Oct 2026"
    assert q["first_utc"] == "2026-10-21T00:00:00Z" and q["last_utc"] == "2026-10-21T00:50:00Z"
    assert q["unreadable"][0]["file"] == "notes.jpg" and q["iana_zone"] == "Asia/Jerusalem" and q["zone_from"] is None
    assert q["output_dir"] == str(tmp / "src LanePulse exports") and q["output_exists"] is False
    made = c.post("/api/quick-start/output", json={"path": q["output_dir"]}, headers=H1).json()["path"]
    assert os.path.isdir(made)
    body = {k: q[k] for k in ("name", "input_type", "country", "iana_zone", "source_dir", "output_dir")}
    mid = c.post("/api/missions", json=body | {"include_subdirs": False}, headers=H1).json()["id"]
    assert c.post("/api/quick-start", json={"source_dir": str(src)}, headers=H1).json()["zone_from"] == q["name"]
    assert c.get(f"/api/missions/{mid}").status_code == 200
    deep = c.post("/api/quick-start/output", json={"path": str(tmp / "no" / "such")}, headers=H1)
    assert deep.status_code == 400


def test_job_pause_resume_cancel(env):
    tmp, src, out = env
    c = direct_access(client(tmp, delay=0.3))
    mid = mission(c, src, out)
    c.post(f"/api/missions/{mid}/job", headers=H1)
    time.sleep(0.8)
    assert c.post(f"/api/missions/{mid}/job/pause", headers=H1).json()["state"] == "paused"
    done = c.get(f"/api/missions/{mid}").json()["job"]["done"]
    time.sleep(0.8)
    assert c.get(f"/api/missions/{mid}").json()["job"]["done"] <= done + 1    # at most the image in progress finishes
    c.post(f"/api/missions/{mid}/job/resume", headers=H1)
    c.post(f"/api/missions/{mid}/job/cancel", headers=H1)
    j = wait_job(c, mid)
    assert j["state"] == "cancelled"
    m = c.get(f"/api/missions/{mid}").json()
    assert m["runs"][0]["state"] == "cancelled"
    assert m["processing_counts"].get("cancelled", 0) >= 1


def test_views_and_regions(env):
    tmp, src, out = env
    c = direct_access(client(tmp))
    mid = mission(c, src, out)
    c.post(f"/api/missions/{mid}/job", headers=H1)
    wait_job(c, mid)
    views = c.get(f"/api/missions/{mid}/views").json()["views"]
    assert len(views) == 1
    vid = views[0]["id"]
    assert c.post(f"/api/missions/{mid}/views/{vid}/actions/rename", json={"name": "North gantry"}, headers=H1).status_code == 200
    members = c.get(f"/api/missions/{mid}/views/{vid}/members?limit=3").json()
    assert members["total"] == 6 and len(members["ids"]) == 3
    selected = members["ids"][:2]
    split = c.post(f"/api/missions/{mid}/views/{vid}/actions/split", json={"version_ids": selected, "name": "Ramp"}, headers=H1)
    assert split.status_code == 200
    new_view = split.json()["view_id"]
    assert len(c.get(f"/api/missions/{mid}/views/{new_view}/members").json()["ids"]) == 2
    moved = c.post(f"/api/missions/{mid}/views/{vid}/actions/reassign",
                   json={"version_ids": selected, "target_view": vid}, headers=H1)
    assert moved.status_code == 200
    assert len(c.get(f"/api/missions/{mid}/views/{vid}/members").json()["ids"]) == 6
    history = c.post(f"/api/missions/{mid}/items/{selected[0]}", json={}, headers=H1).json()["view_assignment_history"]
    assert [r["method"] for r in history] == ["auto", "manual", "manual"]
    assert history[-1]["author"]
    unassigned = c.post(f"/api/missions/{mid}/views/{vid}/actions/reassign",
                        json={"version_ids": selected, "target_view": None}, headers=H1)
    assert unassigned.status_code == 200
    assert c.get(f"/api/missions/{mid}/views/unassigned/members").json()["ids"] == selected
    assigned = c.post(f"/api/missions/{mid}/views/{vid}/actions/reassign",
                      json={"version_ids": selected, "target_view": vid}, headers=H1)
    assert assigned.status_code == 200
    assert c.post(f"/api/missions/{mid}/views/{vid}/actions/split", json={"version_ids": [999999]}, headers=H1).status_code == 400
    r = c.post(f"/api/missions/{mid}/views/{vid}/regions", headers=H1,
               json={"kind": "exclude", "polygon": [[380, 80], [460, 80], [460, 140], [380, 140]], "name": "parking"})
    assert r.status_code == 200
    reg = c.get(f"/api/missions/{mid}/views/{vid}/regions").json()
    assert reg["width"] == W and reg["regions"][0]["name"] == "parking"
    bad = c.post(f"/api/missions/{mid}/views/{vid}/regions", headers=H1,
                 json={"kind": "include", "polygon": [[0, 0], [10, 0]]})
    assert bad.status_code == 400
    assert c.delete(f"/api/missions/{mid}/views/{vid}/regions/{r.json()['uid']}", headers=H1).status_code == 200
    assert c.get(f"/api/missions/{mid}/views/{vid}/regions").json()["regions"] == []


class Named(Fake):
    def __init__(self, name, version):
        super().__init__()
        self.n, self.v = name, version

    def describe(self):
        return {"model": {"name": self.n, "version": self.v, "sha256": "1" * 64}, "preprocessing": {}}


def test_learning_dataset_evaluate_promote_rollback(env, monkeypatch):
    import json
    from trafficwb.models import sha256_file
    tmp, src, out = env
    models = tmp / "models"
    d = models / "det" / "2"
    d.mkdir(parents=True)
    (d / "model.onnx").write_bytes(b"w2")
    (d / "model.json").write_text(json.dumps({"name": "det", "version": "2", "task": "vehicle_detection",
                                              "license": "MIT", "sha256": sha256_file(d / "model.onnx")}))
    monkeypatch.setenv("TWB_MODELS", str(models))
    app = create_app(tmp / "data", detector_factory=lambda: (Fake(), {"task": "vehicle_detection"}),
                     start_monitoring=False, stability_seconds=0, model_loader=lambda n, v: Named(n, v))
    c = direct_access(TestClient(app))
    mid = mission(c, src, out)
    c.post(f"/api/missions/{mid}/job", headers=H1)
    wait_job(c, mid)
    s = c.get(f"/api/missions/{mid}/learning").json()
    assert s["eligibility"]["eligible"] == 0 and s["production"] is None and s["models"][0]["name"] == "det"
    for r in c.post(f"/api/missions/{mid}/results", json={}, headers=H1).json()["rows"]:
        c.post(f"/api/missions/{mid}/items/{r['source_version_id']}/decision/approve", headers=H1)
    ds = c.post(f"/api/missions/{mid}/learning/datasets", json={"name": "v1", "ratios": [0, 0, 1]}, headers=H1).json()
    assert ds["stats"]["images"] == 6 and ds["leakage"] == []
    bad = c.post(f"/api/missions/{mid}/learning/datasets", json={"name": "x", "ratios": [1, 1, 1]}, headers=H1)
    assert bad.status_code == 400
    ex = c.post(f"/api/missions/{mid}/learning/datasets/{ds['id']}/export", headers=H1).json()
    assert os.path.isdir(ex["folder"])
    c.post(f"/api/missions/{mid}/learning/evaluate", json={"dataset_id": ds["id"], "name": "det", "version": "2"}, headers=H1)
    job = wait_job(c, mid)
    assert job["kind"] == "evaluate" and job["state"] == "finished", job
    ev = c.get(f"/api/missions/{mid}/learning/evaluations/{job['result']['evaluation']}").json()
    assert ev["report"]["overall"]["recall"] == 1.0 and ev["model"]["model"]["name"] == "det"
    # The evaluation must be of the model being promoted.
    wrong = c.post("/api/models/promote", json={"name": "det", "version": "3", "mission_id": mid,
                                                "evaluation_id": ev["id"]}, headers=H1)
    assert wrong.status_code == 400
    p = c.post("/api/models/promote", json={"name": "det", "version": "2", "mission_id": mid, "evaluation_id": ev["id"]},
               headers=H1).json()
    assert p["production"]["version"] == "2"
    assert c.get(f"/api/missions/{mid}/learning").json()["production"]["name"] == "det"
    assert c.post("/api/models/rollback", json={}, headers=H1).json()["production"] is None
def test_compare_detectors(env, monkeypatch):
    """Phase 1c: every installed vehicle detector on the same images; one that cannot load is left out and named,
    and a second comparison reuses the results it already has."""
    import json
    from trafficwb.models import sha256_file
    tmp, src, out = env
    models = tmp / "models"
    for name, v in (("det", "2"), ("det", "3"), ("broken", "1")):
        d = models / name / v
        d.mkdir(parents=True)
        (d / "model.onnx").write_bytes(f"{name}{v}".encode())
        (d / "model.json").write_text(json.dumps({"name": name, "version": v, "task": "vehicle_detection",
                                                  "license": "MIT", "sha256": sha256_file(d / "model.onnx")}))
    monkeypatch.setenv("TWB_MODELS", str(models))

    def loader(n, v):
        if n == "broken":
            raise RuntimeError("cannot load")
        return Named(n, v)
    app = create_app(tmp / "data", detector_factory=lambda: (Fake(), {"task": "vehicle_detection"}),
                     start_monitoring=False, stability_seconds=0, model_loader=loader)
    c = direct_access(TestClient(app))
    mid = mission(c, src, out)
    c.post(f"/api/missions/{mid}/job", headers=H1)
    wait_job(c, mid)
    for r in c.post(f"/api/missions/{mid}/results", json={}, headers=H1).json()["rows"]:
        c.post(f"/api/missions/{mid}/items/{r['source_version_id']}/decision/approve", headers=H1)
    ds = c.post(f"/api/missions/{mid}/learning/datasets", json={"name": "v1", "ratios": [0, 0, 1]}, headers=H1).json()
    assert c.post(f"/api/missions/{mid}/learning/benchmark", json={}, headers=H1).status_code == 400
    assert c.post(f"/api/missions/{mid}/learning/benchmark", json={"dataset_id": ds["id"], "models": ["det/9"]},
                  headers=H1).status_code == 400
    c.post(f"/api/missions/{mid}/learning/benchmark", json={"dataset_id": ds["id"]}, headers=H1)
    job = wait_job(c, mid)
    assert job["kind"] == "benchmark" and job["state"] == "finished", job
    ids = job["result"]["benchmark"]
    assert len(ids) == 2 and list(job["result"]["skipped"]) == ["broken 1"]
    evs = [c.get(f"/api/missions/{mid}/learning/evaluations/{i}").json() for i in ids]
    assert {e["model"]["model"]["version"] for e in evs} == {"2", "3"}
    assert all(e["report"]["ms_per_image"] is not None and e["report"]["overall"]["recall"] == 1.0 for e in evs)
    s = c.get(f"/api/missions/{mid}/learning").json()
    assert {m["family"] for m in s["models"]} == {"yolox"}
    c.post(f"/api/missions/{mid}/learning/benchmark", json={"dataset_id": ds["id"], "models": ["det/2", "det/3"]},
           headers=H1)
    again = wait_job(c, mid)
    assert again["result"]["benchmark"] == ids                     # nothing evaluated twice


def test_system_backup_and_delete_mission(env):
    tmp, src, out = env
    app = create_app(tmp / "data", detector_factory=lambda: (Fake(), {"task": "vehicle_detection"}),
                     start_monitoring=False, stability_seconds=0, backup_dir=tmp / "bk")
    c = direct_access(TestClient(app))
    mid = mission(c, src, out)
    c.post(f"/api/missions/{mid}/job", headers=H1)
    wait_job(c, mid)
    s = c.get("/api/system").json()
    assert s["backup"]["folder"] == str(tmp / "bk") and s["backup"]["last"] is None
    b = c.post("/api/admin/backup", headers=H1).json()
    assert os.path.isfile(os.path.join(b["folder"], "manifest.json"))
    assert c.get("/api/system").json()["backup"]["last"]["detail"]["folder"] == b["folder"]
    bad = c.post(f"/api/missions/{mid}/delete", json={"confirm_name": "route 6"}, headers=H1)
    assert bad.status_code == 400
    assert c.post(f"/api/missions/{mid}/delete", json={"confirm_name": "Route 6"}, headers=H1).status_code == 200
    assert c.get(f"/api/missions/{mid}").status_code == 404
    assert c.get("/api/system").json()["audit"][0]["action"] == "mission_deleted"
    assert len(list(src.glob("*.jpg"))) == 7



def test_scan_that_queues_nothing_says_why(tmp_path):
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    out.mkdir()
    for k in range(3):
        p = src / f"IMG_{k:04d}.jpg"
        cv2.imwrite(str(p), scene(k))
        os.utime(p, (OLD, OLD))
    c = direct_access(client(tmp_path))
    mid = mission(c, src, out)
    c.post(f"/api/missions/{mid}/job", headers=H1)
    job = wait_job(c, mid)
    assert job["state"] == "finished" and job["total"] == 0
    scan = job["result"]["scan"]
    assert scan["queued"] == 0 and scan["no_capture_time"] == 3
    assert "IMG_0000.jpg" in scan["notes"][0] and "capture time" in scan["notes"][0]


def test_filename_formats_editor_try_save_and_rescan(tmp_path):
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    out.mkdir()
    for k in range(3):
        p = src / f"shot {21 + k}-10-2026 07-15.jpg"
        cv2.imwrite(str(p), scene(k))
        os.utime(p, (OLD, OLD))
    c = direct_access(client(tmp_path))
    mid = mission(c, src, out)
    c.post(f"/api/missions/{mid}/job", headers=H1)
    assert wait_job(c, mid)["result"]["scan"]["no_capture_time"] == 3

    g = c.get("/api/name-formats").json()
    assert g["formats"] == [] and any(b["name"] == "underscore-iso-camera-id" for b in g["builtin"])
    sug = c.post("/api/name-formats/suggest", json={"examples": ["shot 21-10-2026 07-15.jpg"]}, headers=H1).json()
    assert sug["template"] == "shot {DD}-{MM}-{YYYY} {hh}-{mm}"
    t = c.post("/api/name-formats/try", json={"template": sug["template"], "zone": "Asia/Jerusalem",
                                               "examples": ["shot 21-10-2026 07-15.jpg", "other.jpg"],
                                               "folder": str(src)}, headers=H1).json()
    assert t["ok"] and t["results"][0]["utc"] == "2026-10-21T04:15:00Z" and t["results"][0]["parts"]["day"] == "21"
    assert not t["results"][1]["ok"]
    assert t["folder"]["checked"] == 3 and t["folder"]["matched"] == 3
    bad = c.put("/api/name-formats", json={"formats": [{"name": "x", "template": "{YYYY}"}]}, headers=H1)
    assert bad.status_code == 400 and "needs" in bad.json()["message"]
    ok = c.put("/api/name-formats", json={"formats": [{"name": "Shots", "template": sug["template"],
                                                        "zone": "Asia/Jerusalem"}]}, headers=H1)
    assert ok.status_code == 200
    assert (tmp_path / "data" / "filename_formats.json").exists()

    # The same mission, same files: the next scan reads the names again and processes them.
    c.post(f"/api/missions/{mid}/job", headers=H1)
    job = wait_job(c, mid)
    assert job["total"] == 3 and job["result"]["scan"]["no_capture_time"] == 0


def test_folder_picker_lists_subfolders_and_images(env):
    tmp, src, out = env
    (src / "day2").mkdir()
    (src / ".hidden").mkdir()
    c = direct_access(client(tmp))
    top = c.get("/api/folders").json()
    assert top["path"] is None and top["roots"]
    # Grouped like a file explorer: the user's own folders first, then drives (and network drives on Windows).
    assert top["roots"][0]["group"] == "places" and {r["group"] for r in top["roots"]} <= {"places", "drives", "network"}
    assert any(r["group"] == "drives" for r in top["roots"])
    r = c.get("/api/folders", params={"path": str(src)}).json()
    assert [f["name"] for f in r["folders"]] == ["day2"] and r["files"] == 7 and r["parent"] == str(src.parent)
    assert c.get("/api/folders", params={"path": str(src / "nope")}).status_code == 400


def test_mission_reads_several_source_folders(env):
    tmp, src, out = env
    second = tmp / "src2"
    second.mkdir()
    for k in range(6, 9):
        p = second / f"CAM8_{ts(k)}.jpg"
        cv2.imwrite(str(p), scene(k), [cv2.IMWRITE_JPEG_QUALITY, 97])
        os.utime(p, (OLD, OLD))
    c = direct_access(client(tmp))
    body = {"name": "Two folders", "country": "IL", "iana_zone": "Asia/Jerusalem", "source_dirs": [str(src), str(second)],
            "include_subdirs": True, "output_dir": str(out), "export_formats": ["csv"]}
    nested = dict(body, source_dirs=[str(tmp), str(src)], output_dir=str(out))
    assert any("inside" in e for e in c.post("/api/missions/validate", json=nested, headers=H1).json()["errors"])
    twice = dict(body, source_dirs=[str(src), str(src) + os.sep])
    assert c.post("/api/missions/validate", json=twice, headers=H1).json()["errors"]
    assert c.post("/api/missions/validate", json=body, headers=H1).json()["errors"] == []
    mid = c.post("/api/missions", json=body, headers=H1).json()["id"]
    m = c.get(f"/api/missions/{mid}").json()
    assert m["config"]["source_dir"] == str(src) and m["config"]["source_dirs"] == [str(src), str(second)]
    c.post(f"/api/missions/{mid}/job", headers=H1)
    wait_job(c, mid)
    assert c.get(f"/api/missions/{mid}").json()["processing_counts"]["done"] == 9
    # A folder added later is read at the next scan.
    third = tmp / "src3"
    third.mkdir()
    p = third / f"CAM9_{ts(20)}.jpg"
    cv2.imwrite(str(p), scene(20))
    os.utime(p, (OLD, OLD))
    assert c.post(f"/api/missions/{mid}/sources", json={"add": [str(src)]}, headers=H1).status_code == 400
    r = c.post(f"/api/missions/{mid}/sources", json={"add": [str(third)]}, headers=H1).json()
    assert r["sources"][-1] == str(third)


def test_saved_models_process_a_missions_images(env, monkeypatch):
    import json
    from trafficwb.models import sha256_file
    tmp, src, out = env
    models = tmp / "models"
    d = models / "night" / "1"
    d.mkdir(parents=True)
    (d / "model.onnx").write_bytes(b"night")
    (d / "model.json").write_text(json.dumps({"name": "night", "version": "1", "task": "vehicle_detection",
                                              "license": "MIT", "sha256": sha256_file(d / "model.onnx")}))
    monkeypatch.setenv("TWB_MODELS", str(models))
    app = create_app(tmp / "data", detector_factory=lambda: (Fake(), {"task": "vehicle_detection"}),
                     start_monitoring=False, stability_seconds=0, model_loader=lambda n, v: Named(n, v))
    c = direct_access(TestClient(app))
    bad = c.post("/api/models/saved", json={"name": "x", "model_name": "night", "model_version": "7"}, headers=H1)
    assert bad.status_code == 400
    sv = c.post("/api/models/saved", json={"name": "Night cars", "description": "Route 6 at night", "model_name": "night",
                                           "model_version": "1"}, headers=H1).json()
    assert sv["name"] == "Night cars"
    assert [x["name"] for x in c.get("/api/models/saved").json()["saved"]] == ["Night cars"]
    body = {"name": "Night run", "country": "IL", "iana_zone": "Asia/Jerusalem", "source_dir": str(src),
            "include_subdirs": False, "output_dir": str(out), "export_formats": ["csv"], "vehicle_model": "Nope"}
    assert c.post("/api/missions/validate", json=body, headers=H1).json()["errors"]
    mid = c.post("/api/missions", json=dict(body, vehicle_model="Night cars"), headers=H1).json()["id"]
    c.post(f"/api/missions/{mid}/job", headers=H1)
    assert wait_job(c, mid)["state"] == "finished"
    from trafficwb.store import DataRoot
    m = DataRoot(tmp / "data").open_mission(mid)
    assert [r[0] for r in m.con.execute("SELECT DISTINCT mv.name FROM detection d JOIN model_version mv "
                                        "ON mv.id=d.model_version_id")] == ["night"]
    s = c.get(f"/api/missions/{mid}/learning").json()
    assert s["mission_model"] == "Night cars" and s["models"][0]["saved_as"] == "Night cars"
    assert c.put(f"/api/missions/{mid}/vehicle-model", json={"saved": None}, headers=H1).json()["vehicle_model"] is None
    assert c.put(f"/api/missions/{mid}/vehicle-model", json={"saved": "Ghost"}, headers=H1).status_code == 400
    assert c.request("DELETE", "/api/models/saved/Night cars", headers=H1).json()["removed"] == "Night cars"


def test_rerun_with_another_detector_keeps_both_runs(env, monkeypatch):
    import trafficwb.web.app as web
    import trafficwb.web.jobs as jobs_mod
    monkeypatch.setattr(web, "rfdetr_info", lambda root: {"installed": True, "reason": None})

    class Other(Fake):
        def describe(self):
            return {"model": {"name": "other", "version": "2", "sha256": "1" * 64}, "preprocessing": {}}
    monkeypatch.setattr(jobs_mod.JobManager, "rfdetr", lambda self: (Other(), {"task": "vehicle_detection"}))
    tmp, src, out = env
    c = direct_access(client(tmp))
    mid = mission(c, src, out)
    c.post(f"/api/missions/{mid}/job", headers=H1)
    wait_job(c, mid)
    first = c.get(f"/api/missions/{mid}").json()["runs"]
    assert len(first) == 1 and first[0]["detector"]["key"] == "standard" and first[0]["detections"] > 0
    rows = c.post(f"/api/missions/{mid}/results", json={}, headers=H1).json()["rows"]
    assert {r["detector"] for r in rows} == {"YOLOX-s"}

    r = c.post(f"/api/missions/{mid}/rerun", json={"detector": "nope"}, headers=H1)
    assert r.status_code == 400
    r = c.post(f"/api/missions/{mid}/rerun", json={"detector": "rfdetr"}, headers=H1)
    assert r.status_code == 200, r.text
    assert r.json()["images"] == 6
    assert wait_job(c, mid)["state"] == "finished"

    m = c.get(f"/api/missions/{mid}").json()
    assert m["config"]["detector"] == "rfdetr"
    runs = {x["id"]: x for x in m["runs"]}
    new, old = runs[r.json()["run_id"]], runs[first[0]["id"]]
    assert new["kind"] == "reprocess" and new["detector"]["key"] == "rfdetr" and new["done"] == 6
    assert new["shown"] == 6 and old["shown"] == 0 and old["detections"] == first[0]["detections"]   # nothing overwritten
    rows = c.post(f"/api/missions/{mid}/results", json={}, headers=H1).json()["rows"]
    assert {r["detector"] for r in rows} == {"RF-DETR"} and {r["run_id"] for r in rows} == {new["id"]}
    item = c.post(f"/api/missions/{mid}/items/{rows[0]['source_version_id']}", json={}, headers=H1).json()
    assert [x["run_id"] for x in item["runs"]] == [new["id"], old["id"]]
    assert all(o["found_by"] == "other 2" for o in item["objects"] if o["origin"] == "machine")
    assert new["model"] == "other 2" and old["model"] == "fake 1"


def test_rerun_needs_processed_images(env):
    tmp, src, out = env
    c = direct_access(client(tmp))
    mid = mission(c, src, out)
    r = c.post(f"/api/missions/{mid}/rerun", json={}, headers=H1)
    assert r.status_code == 400 and r.json()["error"] == "nothing"

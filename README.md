# LanePulse

<img src="docs/brand/lanepulse.svg" width="72" alt="LanePulse logo">

LanePulse (formerly Traffic Analysis Workbench) is offline road-traffic still-image and video analysis for a single workstation. It listens only on the local computer by default; network access is an explicit option. It is a new, independent application.

Status: **still images (phases 0 to 4), web screens, object search, video part 1, plates part 1, learning part 1 and hardening part 1 (offline install, backups, GPU choice) are done**. Only the pieces below exist. Plate reads are evaluation only until a country passes its own test set.

| Piece | What it does |
|---|---|
| `trafficwb.timeparse` | Reads UTC capture time from filenames, keeping minute or second precision |
| `trafficwb.localtime` | Converts UTC to local time with the IANA rules in force at each instant |
| `trafficwb.schedule` | Scanning windows by weekday, across midnight, with defined boundary rules |
| `trafficwb-probe` | Reports CPU, RAM, GPU, ONNX Runtime providers and disk space |
| `trafficwb.store` | Mission registry and one SQLite database per mission |
| `trafficwb.ingest` | Folder scanning with stability checks, file versions, runs, background monitoring |
| `trafficwb.views`, `trafficwb.regions` | Camera views (day and night together), camera-shift detection, include and exclude areas |
| `trafficwb.models`, `trafficwb.detect` | Verified offline model packs; vehicle detection (YOLOX-s, Apache-2.0) with tiling |
| `trafficwb.sam3` | SAM 3.1 (Meta, SAM License) on OpenVINO's CPU, or on an NVIDIA GPU through ONNX Runtime CUDA when the `sam3.1-onnx` pack is installed: vehicles found by name as an alternative detector for still images, and scan areas ("road", "parking lot") outlined by name on the region editor; see `docs/decisions/sam3.md` |
| `trafficwb.night`, `trafficwb.night_service` | Day/dusk/night from image content, headlights and glare, learned background lights (always, often or sometimes lit at each place), distance bands, vehicle candidates at night |
| `trafficwb.night_review`, `trafficwb.night_learn` | Night review queue across images (most uncertain first), accuracy of night candidates from operator answers, and learned scoring per view from those answers |
| `trafficwb.scenes` | Sorting a bundle of still images into indoor and outdoor, outdoor seen from inside a building marked apart (CLIP ViT-B/32, MIT): the operator moves any image placed wrongly, similar images follow those moves, and the groups are copied into folders; see `docs/decisions/indoor-outdoor.md` |
| `trafficwb.process` | Resumable processing runs |
| `trafficwb.speedcheck` | Speed check on the workstation: model speed on each backend (CUDA, DirectML, CPU), images per day, video time |
| `trafficwb.interpret`, `trafficwb.attributes`, `trafficwb.search` | Typed object search: request to confirmed spec, vehicle colour with "not observable", match/possible results |
| `trafficwb.video`, `trafficwb.tracker`, `trafficwb.video_process`, `trafficwb.video_review` | Video by frame timestamps in resumable chunks, vehicle tracking, one event per appearance, event review, clips |
| `trafficwb.plates`, `trafficwb.plate_layout` | Plate finding and reading on each vehicle, raw and normalised text, unreadable kept unreadable, review, country evaluation gate; in video, each vehicle event read on several frames and combined |
| `trafficwb.learning` | Which reviewed images can teach a model, frozen dataset versions with leak-free splits, COCO export, model evaluation, promotion and rollback (no training yet) |
| `trafficwb.train_advice` | After each training round: what the loss curves say would improve the model, and the new model beside the one the mission uses on the same test images, with a replace-or-keep recommendation that puts recall first (advice only; the operator decides) |
| `trafficwb.workspace` | The Training page: training and comparing detectors on dataset versions of any missions (still images and video together), belonging to no mission; a model is then used in the missions the operator ticks |
| `trafficwb.admin`, `trafficwb.runtime` | Backups, restore, explicit mission deletion with an audit log; CUDA, DirectML or CPU with fallback |
| `trafficwb.review`, `trafficwb.export` | Results table, corrections, approval, CSV and Excel export |
| `trafficwb-web` | Local web server and screens: missions, wizard, results, investigation, camera views, regions, search, video events and player, plates, learning |
| `trafficwb-admin` | Back up, verify, restore, delete a mission, show the audit log |
| `trafficwb-mission` | Create a mission, scan, detect, list results, export, show status |
| `trafficwb-inventory` | Read-only report on a sample folder: formats, sizes, EXIF, checksums, name parsing, intervals |

## Install on the workstation

Build the offline bundle on a connected staging machine, then wrap it in the single `LanePulse-Setup-<version>.exe` installer; see `docs/design/deployment.md` and `packaging/INSTALL.txt`. The embedded `install.ps1` is the wizard's shared install engine, not a second published installer.

## Run (development)

```
python -m venv .venv
.venv\Scripts\activate          # Windows; use source .venv/bin/activate elsewhere
pip install -e ".[dev,probe,cpu]"     # or cuda / directml instead of cpu
python scripts/fetch_models.py    # staging machine only; copy models\ to the workstation
python scripts/build_ui.py        # staging machine only (needs Node.js 20+); builds the web screens
pytest
trafficwb-probe --paths D:\ E:\
trafficwb-inventory path\to\sample-folder --json inventory.json
trafficwb-web serve --data D:\twb-data   # open http://127.0.0.1:8765; no account or sign-in is needed
trafficwb-mission create --data D:\twb-data --name "Route 6" --country IL --zone Asia/Jerusalem --source D:\Feeds\R6 --output E:\Exports\R6
trafficwb-mission scan --data D:\twb-data --mission <id printed by create>
trafficwb-mission detect --data D:\twb-data --mission <id>
trafficwb-mission results --data D:\twb-data --mission <id>
trafficwb-mission export --data D:\twb-data --mission <id>
```

## Documents

- `docs/design/design-package.html`: the ten design deliverables and open questions
- `docs/design/time-and-schedules.md`: timestamp and schedule rules
- `docs/design/ingestion.md`: mission and ingestion rules
- `docs/design/object-search.md`: object search rules
- `docs/design/web-ui.md`: web server and screen rules
- `docs/design/video.md`: video timing, tracking, events, review and clips
- `docs/decisions/sam3.md`: SAM 3.1, which export and why, license, memory and the checks made
- `docs/design/plates.md`: plate reading rules; `docs/decisions/plate-models.md`: which plate models and why
- `docs/design/learning.md`: training data eligibility, dataset versions, evaluation and promotion
- `docs/design/deployment.md`: offline bundle, install, update, rollback, backups and GPU choice
- `docs/benchmarks/README.md`: detection, tracking and counting measured on public datasets (COCO, VisDrone, HIT-UAV thermal, MOT17), next to published results; `scripts/benchmark.py` repeats them
- `docs/traceability.md`: requirement → code → test status
- `docs/delivery/`: per-phase delivery reports (what was built, what was actually tested)

# Decision record: SAM 3.1 for detection by name and for scan areas

Date: 29 Oct 2026. Status: shipped as an option next to YOLOX-s; the standard detector stays the default.

## What it is for

Mainly still images, where time per image matters little:

- **Vehicle detector by name.** A still-image mission can choose SAM 3.1 instead of the standard detector. It is asked for
  "car", "van", "truck", "bus", "motorcycle" and "bicycle" and needs no training on the cameras.
- **Scan areas by name.** On the region editor, "road" (or any other words) becomes outlines of those areas. The operator
  picks which outlines become include or exclude regions; holes in a road outline (a traffic island) become exclusions.
  Parts of the frame outside the regions are then not searched closely (tiles with none of the scan area are skipped).

## Chosen

**SAM 3.1, 8-bit weight-compressed OpenVINO export (W8A16)** published by `rajeshgangireddy/SAM3_OpenVINO`, pinned to
commit `9e742f7509733b3cec1b1c902db562abff877b59`. Meta's own release on Hugging Face (`facebook/sam3`) is gated behind
a form, so a public, ungated export is used.

| Item | Value |
|---|---|
| Files | image encoder, text encoder and prompt decoder (`.xml` graph + `.bin` weights each), CLIP `tokenizer.json`; about 880 MB. Every file's SHA-256 is pinned in `scripts/fetch_models.py` and checked again when the pack is loaded. |
| Format safety | OpenVINO IR and JSON only: no pickle files, so loading the model cannot run code. |
| License | Meta's **SAM License** (19 Nov 2025), shipped as `LICENSE` in the pack (`packaging/licenses/SAM-LICENSE.txt`, SHA-256 `4dea99bf…ae1be`). It allows use, copying, changes and redistribution with the license included. It forbids military and warfare use, nuclear, espionage and weapons work, ITAR-controlled work, and reverse engineering. The export's author states the files are format conversions and weight compression of SAM 3.1, with no change to the architecture. |
| Runtime | OpenVINO on the CPU, on Windows (x86-64), macOS (Apple silicon) and Linux (Ubuntu, Red Hat). No GPU is needed. |
| Accuracy | The author measured W8A16 F1 equal to FP16 on CPU (COCO subsets). On a 1920x1080 test image it agreed with Meta's FP32 ONNX export within 0.007 in score and 0.002 in box position (checked on an Apple M5 Pro). |
| Speed | About 3 s per pass on an Apple M5 Pro and about 5 s on an Intel CPU (author's figure); one detector pass asks six words, and large frames add four tiles. |
| Memory | About 2.5 GB while loaded and about 7 GB at the peak of one image. The models load on first use and unload after 10 minutes unused. Computers under 12 GB get a warning in the screens. |

## Why this export and not the others

| Option | Why not |
|---|---|
| Meta `facebook/sam3` | Gated: needs an account and an accepted form, which an offline install cannot do. |
| `cubert-gmbh/sam3` (byte-identical mirror) | `sam3.pt` is a PyTorch pickle, which can run code when loaded, and needs PyTorch to run (3.45 GB). |
| `AEmotionStudio/sam3`, `1038lab/sam3` | Safe safetensors, but SAM 3 (not 3.1), full precision (3.4 GB), PyTorch needed, no checksums against Meta's file. |
| Same repository, FP32 ONNX | Runs on ONNX Runtime, but 3.4 GB and about 10.5 GB of memory per image. |
| `comicbox/sam3.1-comicapp-onnx` | No text encoder: only a fixed list of concepts, not free words. |
| `embedl/sam3` | Gated, TensorRT on NVIDIA only, and a second license. |
| EfficientSAM3 (distilled) | Promising and Apache-2.0, but research code, pickle weights, no ONNX or OpenVINO export yet. Worth another look later. |

## Things found while checking it

- **Usage reporting.** `import openvino` also imports its model converter, which sends usage events to Google Analytics
  unless a consent file says no. LanePulse hides the `openvino_telemetry` package before OpenVINO is first imported, so
  OpenVINO falls back to its own silent stand-in. A test runs SAM 3.1 with all network connections trapped and checks
  that none is opened and no consent or client-id file is written.
- **Apple silicon.** The image encoder fails on ARM CPUs when its batch size is left open ("Supported executor is not
  found" for its transposed convolutions). LanePulse fixes the input to one image (1 x 3 x 1008 x 1008) before
  compiling, and keeps OpenVINO's default precision, since forcing FP32 on ARM brings the failure back.
- **Boxes** come out as normalised x1, y1, x2, y2 (checked against the masks), scaled to the image's own width and height
  because the image is resized to 1008 x 1008 without keeping its aspect ratio.

## Both detectors, and the words SAM 3.1 looks for

A still-image mission can also run **both** detectors on every image. A vehicle both find (boxes overlapping by IoU 0.5,
or one 80% inside the other) counts once, with the more confident box and class; one found by only one of them is
kept. Each detection is stored with the model that found it; one found by both with a combined model named after
both, so the export's model column shows where each vehicle came from. It takes about as long as SAM 3.1 alone.

The words SAM 3.1 is asked for are set per mission on the Overview (the defaults: car, van, truck, bus, motorcycle,
bicycle). Each word belongs to one of the five vehicle classes; a class with no words is not looked for. The same
words type the vehicles found against empty-road backgrounds.

SAM 3.1 has no fixed list of classes to choose from: it was trained on millions of short phrases and looks for any
phrase it is given. The words are kept in a small table (class, search words, counted), folded to a one-line summary
until opened. One search box above the table finds words for every class: type a leading word ("trailer",
"emergency", "hgv") and the related suggestions are listed under "Class · group" (e.g. "Truck · Semi-trailers and
full trailers"); tick one, several or a whole group and add them, and each word lands in its class. A word that is
not suggested can be added to a class of your choice. Words already used by a class are not offered again, so one word never counts as two classes. Classes are added
the same way, from suggestions grouped as other road users, farm and work vehicles, emergency, rail and animals.

A mission can also add up to eight classes of its own (a pedestrian or a tractor, say), each with at least one word.
They are offered in review like the vehicle classes and exported under their own name. Each has a "counts as a
vehicle" switch, off for a new class: when off, its objects are reviewed and exported but left out of the vehicle
count. They are not used to train the standard detector, whose classes are fixed; on the learning page they become
"ignore" areas, so a reviewed pedestrian neither teaches nor penalises it.

![Words and classes of your own](../sam3/13-own-classes.jpg)

SAM 3.1 itself cannot be trained in LanePulse: the shipped export is for inference only, and training needs Meta's
full-precision weights and a large NVIDIA GPU. Images reviewed in a SAM 3.1 or "Both" mission do train the standard
detector on the learning page, like any other reviewed image.

## Vehicles found against empty-road backgrounds

At night the detector misses many vehicles that show only as headlight glare. So the operator can mark a few images of a
camera view where the road is empty (on the region editor, or "Empty road" while reviewing). LanePulse builds one
background per light (day, dusk, night) from them: the median of the images and how much each pixel varies between them.
Dusk and night stand in for each other when one is missing.

Each image is then compared with the background of its own light, after removing an overall brightness change (exposure,
wet road). What differs inside the scan area, by more than the usual variation, is a change; nearby parts merge, and the
light a vehicle throws on the road joins the lights that cast it. At night and dusk only changes with a bright light core
count (glare counts as a vehicle), unless SAM 3.1 recognises a vehicle in a close-up of the change; SAM also gives the
type and a tighter box. Changes already covered by a detected or drawn vehicle are not counted twice.

Changes are looked for only on the road: inside the view's include regions, or, when none are drawn, inside the
road SAM 3.1 outlines on the empty background itself ("road", "overpass" and "highway ramp" together; kept with the background). Street lamps and lit signs are
bright in the empty background too; their halos grow and shrink with fog, so a near-white area there is not a new
light (the zone around each lamp grows with its size). A vehicle's box is drawn around its lights; the lit road
ahead stays part of the change but not of the box.

These vehicles show as "V" boxes, are corrected like any detection, and are exported with the evidence level
`vehicle_from_change`. Each empty image is also compared with the others ("empty check"), so a background that would
produce false vehicles shows it before it is used.

## On an NVIDIA GPU

OpenVINO runs on Intel hardware and cannot use NVIDIA cards, so on a computer with an NVIDIA GPU SAM 3.1 used to run
on the processor even when YOLOX ran on the GPU. The same repository, at the same commit, also publishes the ONNX
export its OpenVINO builds were converted from (`onnx/`, FP32, 3.3 GB). `scripts/fetch_models.py --sam3-gpu` fetches
it, checks each file's SHA-256, and stores every large weight at 16 bits with a Cast back to 32 bits in front of its
use: 1.7 GB on disk, the weight precision of the repository's FP16 build, and 32-bit arithmetic (ONNX Runtime folds the
casts when the model loads). That is the `sam3.1-onnx` pack, which ONNX Runtime runs with CUDA.

`sam3.engine()` loads it on the GPU when the pack is installed, ONNX Runtime has CUDA and `TWB_ACCELERATOR` (or
`TWB_SAM3_DEVICE`, for SAM 3.1 alone) is `auto` or `cuda`. It runs one real image and prompt first; if CUDA does not
start or cannot run the graphs (driver, libraries, GPU memory), the OpenVINO pack on the CPU is used for the rest of
that run and the reason is shown with SAM 3.1's status (`gpu_note`). Results record which pack and accelerator found
them, as before.

Where it ships: in the Linux server package; on Windows, LanePulse-Setup and LanePulse-Detectors are each near the
4.2 GB a Setup can hold, so it is a third wizard, `LanePulse-SAM3-GPU-<version>.exe` (the detectors wizard built with
`/DKind=sam3gpu`), published with every release. The Mac has no NVIDIA GPU and does not need it.

Checked on the CPU (no GPU here), the GPU pack against the OpenVINO W8A16 pack, with the vehicle detector's own
settings (whole frame plus 2 x 2 tiles, score 0.45), on six frames (two roadside cameras, a night road, a city
street, a bus stop, a crossing): 51 of the OpenVINO pack's 53 vehicles found again, all in the same class, boxes
overlapping by 0.95 on average (IoU), scores within 0.006 on average. The two it missed scored 0.4525 and 0.4615 in
OpenVINO, at the 0.45 threshold; the GPU pack found nothing OpenVINO did not.

## Not done yet

- Point and box prompts ("this one, and things like it"): the geometry encoders exist in the export but are not shipped.
- A measured comparison with YOLOX-s on reviewed images from your cameras.
- Video: SAM 3.1 is offered for still images only; video missions keep the standard detector.

# Learning: rules (part 1)

Requirements LRN-01 to LRN-04. Part 1 builds everything around training except the training itself: which images can teach a model, frozen dataset versions, evaluation of any installed model on them, and the operator's promotion of a model to production use. Nothing trains, and nothing is promoted, on its own.

## Which images are used

| Review state | Used as | Why |
|---|---|---|
| Approved one by one | **Full review.** Every vehicle the operator left in place is a label, and the rest of the road inside the included regions counts as "no vehicle" | Approving says the image is complete. The Approve button on the investigation screen says so |
| Corrected (moved, re-classed, added, confirmed night candidate) but not approved | **Partial review.** Only the corrected objects are labels; everything else is ignored, never treated as background | The operator may have stopped half way |
| Bulk approved | Never used | Recorded as not reviewed by a person |
| Not reviewed | Never used | Machine output is not a reference |

Unresolved night candidates in a fully reviewed image become "ignore" areas: a detection there is neither right nor wrong. Excluded regions are left out of scoring. Images whose bytes are identical are one sample, kept with the first copy.

### Video (learning from recordings)

| Review state of a recording | Frames used | Labels |
|---|---|---|
| **Approved** (Events tab; needs every event confirmed or rejected) | Each reviewed event's best frame and up to 4 more spread over its track (the frame farthest from those already taken, each time), plus an analysed frame every 5 s | Full review: every kept event's box is a label; rejected detections and unmarked road are background; boxes of tracks that never became events, and an event's interpolated position on a frame it was not matched on, are ignored |
| **Some events reviewed** (confirmed, rejected, duplicate, merged or given another class) | The reviewed events' frames | Partial review: only the reviewed events' boxes; the rest of each frame is ignored |
| Not reviewed | none | none |

- Frames closer than 0.4 s are one; a recording gives at most 300 frames. A frame is identified by the recording's bytes and its time, so the same recording copied twice is one sample.
- Frames are grouped like images (camera view and date block), so the frames of one recording and day never sit on both sides of a split.
- Export writes each frame as a PNG; evaluation decodes the same frame from the recording.

### SAM 3.1 as the teacher (learning from what nobody reviewed)

"Labels from: your reviews, and SAM 3.1 on everything else" (when freezing a dataset version, and under Run mode for full auto) lets SAM 3.1 label what no review covers, so a fast detector (YOLOX) learns what the slow, untrained SAM 3.1 finds, for example from above or in thermal pictures. It is off unless chosen.

- **What SAM 3.1 labels**: every image not approved one by one (partial, bulk approved, not reviewed), and every recording not approved: an analysed frame every 3 s (at most 100 per recording), kept at least 0.4 s from the frames the reviews give. It looks for the mission's classes with the mission's words and keeps every box from score 0.30 up. Its labels are stored (table `teacher_label`) and reused by later versions; a new SAM pack version or new words label again. The labelling runs as a background job; full auto labels up to 600 images or frames a round and the rest in later rounds.
- **Your decisions win**: on a corrected image the corrected objects stay as you left them, and a SAM box overlapping one of them (IoU 0.3 or more), or overlapping an object you removed or a night candidate you rejected, is dropped. On a recording, a confirmed event's box is the label, a rejected event's box keeps SAM out, and frames you trimmed off an event are ignored. An approved image or recording never uses SAM at all.
- **Unsure boxes are not background**: a SAM box below score 0.50, or of a class no detector here learns, is an ignore area. Everything else in the picture counts as "no vehicle", as SAM 3.1 says.
- **Training and validation only**: SAM's labels never go to a test split, whose groups (camera view and date block) are decided exactly as without SAM, so a model is always judged against the operator's own reviews. With no reviews at all there is no test set: a model can be trained but not judged, and full auto then keeps the model it has.
- **Full auto**: with SAM 3.1 chosen, a round also starts when new images (as many as the round's review count) or a new recording arrive, not only after reviews: SAM 3.1 labels first, then the dataset version is frozen and training starts as usual. If SAM 3.1 cannot run on the computer, the round learns from the reviews alone and the log says why.
- The dataset version records the teacher and its thresholds; its table shows how many images or frames per split SAM labelled.

### Classes

- The five vehicle classes and **person** are learnt (category 6, COCO class 0). A mission's own class called person, pedestrian, people, human, man or woman is learnt as person. Other own classes are found by SAM 3.1 only: their boxes are ignored, never labels or background.
- Evaluation scores only the classes the detector looks for: for a vehicle-only detector, people are neither found nor missed.

## Run mode

- **Manual decisions** (default): the operator freezes dataset versions, trains, compares and chooses the model, as below.
- **Full auto**: a loop checks every two minutes and after each review decision. Once a set number of new review decisions (20 by default: image approvals, object corrections, night candidate decisions, video event decisions and recording approvals, counted since the newest dataset version) has built up, and nothing else is processing or training, it freezes a dataset version, trains the model this mission uses (or the released YOLOX-s) for a set number of epochs (30) with the data of rounds that did not improve, and evaluates it, the model it started from and the model the mission uses on the same test images. The mission switches to the new model, saved by name, **only if it clearly did better than the model the mission uses** (`learning.clearly_better`); otherwise it keeps its model. Clearly means an F1 gain of at least 0.02, and of at least 0.5/√n when the test images hold n labelled vehicles (0.07 with 50, 0.05 with 100, 0.025 with 400), on at least 50 vehicles and 10 fully reviewed test images. Rounds are compared on largely the same test images, so a smaller gain may be luck. The limits are a judgement, not measured; they lower the risk of choosing by luck and do not remove it, because no images are kept that the loop never looks at. The production model of other missions never changes by itself.
- Every step is logged with its reason (waiting, round started, adopted, kept, skipped, failed) in the mission setup (Run mode, "What the automatic loop did"), and its rounds are listed on the Training page under that mission in step 1; switching back is choosing the earlier model under Saved models.

## Dataset versions

- Freezing a version stores the list of images, their labels at that moment, and their split. Later corrections do not change it; a new version picks them up.
- Images are grouped by camera view and **date block** (local date in the mission's zone, 1 day by default). A whole group goes to train, validation or test, chosen by a hash of the group and a seed, so the same inputs always give the same split.
- A group that was in a test set in any earlier version stays in test in every later version.
- **Leakage check**: a group in two splits, identical bytes twice, or an earlier test group now used for training or validation. A version with leakage cannot be exported.
- Export writes the images and one COCO-style annotation file per split, plus a manifest with the rules, under `<output folder>/datasets/`. It never overwrites; it writes to a `.partial` folder and renames it at the end.

## Evaluation

- Runs any installed vehicle detector pack (or the one in production use) on one split of a dataset version, as a background job that can be cancelled.
- A detection matches a label at IoU 0.5 or more (configurable), greedily by score.
- Reported overall, by light condition (day, dusk, night) and by camera view: precision, recall, F1, AP at IoU 0.5, count error per image (mean absolute and bias) and class agreement.
- Precision, AP and count error use fully reviewed images only. Partial reviews add recall for their corrected objects.
- AP cannot see boxes below the detector's own score threshold.
- A failed or cancelled evaluation keeps its error.
- Each evaluation also records the detector's mean time per image on this computer (the first image, which loads the model, is left out).

## Comparing detectors

- "Compare detectors" on the learning page runs every installed vehicle detector, one after another, on the same images (a dataset version's test or validation split) as one background job. A detector already evaluated on exactly those images, with its time, is not run again; one that cannot be loaded is left out and named.
- The table shows, per detector: its family and licence, precision, recall, F1, AP at IoU 0.5, count error and time per image, best first by F1, with the best of each column in bold. "Make standard…" promotes it (an administrator only, as below).
- Detector families (`detect.make_detector`, by the model card's `family`):
  - `yolox` (the default): YOLOX exports, letterboxed, BGR.
  - `detr`: transformer detectors exported to ONNX (D-FINE, RT-DETR, RT-DETRv2, RF-DETR). The card says the output layout (`outputs`: `labels_boxes_scores`, as D-FINE and RT-DETR export with `orig_target_sizes`, or `boxes_logits`, as RF-DETR exports), how classes are numbered (`class_ids`: `coco80` or `coco91`) and the input normalisation (`input`: colour, mean, std). The picture is stretched to the input size.
- Every family runs through the same tiling, class choice, score threshold and merging, so the results are comparable and any of them can be the standard detector of images and video.
- A pack is installed as any model pack (`trafficwb-models import`; `trafficwb-models wrap` makes a pack from an ONNX file exported by the model's own export script). Training (learning rounds) stays YOLOX-only: a DETR-family standard detector is used and compared, not fine-tuned here.

## Several dataset versions together

- Training and evaluation can use several dataset versions at once, from this mission and from any other still-image mission on the computer.
- Combined, a camera-view-and-day group that is in a test set in any chosen version stays in test; otherwise it takes its split from the newest version that holds it. Identical image bytes count once, with the newest labels, and are test if any copy is.
- An evaluation records every dataset version it used (`sources`). Two evaluations are on "the same images" only when their versions, split and match rule are the same.

## Training rounds

- Each training on the learning page is a round, recorded with its dataset versions, starting model, epochs, loss per epoch, the new model and its evaluation.
- After training, the starting model is evaluated on the same test images (or an identical earlier evaluation is reused), then the new model. The round **improved** when the new model's F1 is higher (AP at IoU 0.5 breaks a tie).
- Rounds that did not improve since the last one that did hand their dataset versions on: the next training and evaluation start with that data plus the newest dataset version. The operator can change the choice.
- Loss per epoch is shown as a graph (training, validation or both) and as numbers.

### Which detector is trained

- YOLOX (`train.py`; tiny, s, m, l, x), RF-DETR (`rfdetr_train.py`), D-FINE and RT-DETRv2 (`detr_train.py`) all train from the same exported dataset, so each learns from the same labels: the operator's reviews, SAM 3.1's labels on what nobody reviewed (reviews win), and confirmed marked targets. Areas nobody looked at (partial reviews, excluded regions, unsure SAM boxes and other ignore boxes) are left out of YOLOX's loss and painted plain grey for the transformer detectors, whose set loss cannot leave them out.
- D-FINE (sizes nano, small, medium, large, xlarge) and RT-DETRv2 (r18, r34, r50, r101) start from their released COCO weights (Apache-2.0) and keep the 80-class COCO head, so a car stays a car and a taught target takes a free COCO class as in YOLOX (`own_classes.py`), named in the pack's card. The trained pack holds `model.onnx` (boxes as centre and size in 0..1 plus class logits: `outputs: boxes_logits`, `class_ids: coco80`, RGB in 0..1, stretched to 640x640), and `config.json` with `model.safetensors` to train further.
- Training never contacts a model hub: the installers ship the starting weights of every size as one file each next to their own Python (`share/lanepulse/yolox_<size>.pth`, `rf-detr-<size>-coco.pth`, `d-fine-<size>-coco.pth`, `rt-detr-<size>-coco.pth`), fetched when the installer is built from a fixed commit or release and checked by SHA-256, and the trainer runs with the hub switched off (no account, token, telemetry or online check). The released models are also installed as packs (`yolox-<size>`, `rf-detr-<size>`, `d-fine-<size>`, `rt-detr-<size>`), so the detector comparison lists them and a trained model is compared with the released model of its size.

### Which size, on this computer

Every size of the four fast detectors is installed (YOLOX nano to x, RF-DETR nano to medium, D-FINE nano to xlarge, RT-DETRv2 R18 to R101). `hardware.py` reads the computer once per start (NVIDIA GPUs and their memory through `nvidia-smi`, Apple Silicon, processor threads and memory, ONNX Runtime's accelerators) and gives two levels, 0 to 4, each mapped to one size per detector:

| | Level 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| Detection (ONNX Runtime) | processor, under 8 threads or 16 GB | larger processor; NVIDIA under 4 GB | NVIDIA 4 to 8 GB; DirectML GPU | NVIDIA 8 to 16 GB | NVIDIA 16 GB or more |
| Training (PyTorch) | processor | NVIDIA under 6 GB; Apple under 16 GB | NVIDIA 6 to 12 GB; Apple 16 to 32 GB | NVIDIA 12 to 20 GB; Apple 32 GB or more | NVIDIA 20 GB or more |
| YOLOX | tiny | s | m | l | x |
| RF-DETR | nano | small | medium | medium | medium |
| D-FINE | nano | small | medium | large | xlarge |
| RT-DETRv2 | r18 | r18 | r34 | r50 | r101 |

If that size is not installed, the nearest smaller one is used, then the nearest larger. Missions with the standard detector run that size of YOLOX, and RF-DETR missions that size of RF-DETR, unless a model is promoted. The learning page shows the hardware, the size each detector runs and the size recommended for training, with a dropdown per detector ("Automatic (s for this computer)" or a size) that an administrator changes (`GET /api/hardware`, `PUT /api/hardware/sizes`, kept in `detector_sizes.json` in the data folder). "Start from" lists every installed size, marks the one recommended for this computer and picks it by default. YOLOX-nano runs but is not trained (its released weights use depthwise layers).
- Checked: the ONNX model gives the PyTorch model's scores to within 0.0002 on real street frames; D-FINE nano, taught a new target on 44 real street frames, found 15 of 21 on unseen frames (LRN-10).

## Saved models

- A model can be saved by a name of the operator's choosing, with a description. Saving freezes it: its files are made read-only, its checksum is kept in `control.db`, and it is checked each time the model is loaded; a changed model is not used.
- Any mission can choose a saved model for its standard detector (wizard, overview or learning page). New images are processed with it; images already processed keep their results.
- Removing a model from the saved list leaves its files in place.

## Production model

- The vehicle detector in production use is the last model an administrator **promoted**, or the built-in YOLOX-s when none was.
- Promotion needs a completed evaluation of exactly that model name and version. The model pack's checksum is verified and recorded.
- **Roll back** returns to the model in use before the last promotion; rolling back again goes one step further, down to the built-in default.
- Every promotion and rollback is kept with who, when and the note. Images already processed keep the results of the model that processed them.

## Not in this version

- Datasets across missions (a reuse policy is needed first).
- Plate and colour models in the dataset and evaluation flow (plates have their own country evaluation, see `plates.md`).

#!/bin/bash
# =====================================================================================================
#  LanePulse server: full install, for a Linux server with an NVIDIA L40S GPU
# =====================================================================================================
#  Put this kit and the LanePulse server package you want (lanepulse-server-<version>-linux-x86_64.tar.gz, or its
#  pieces .001, .002, ...) in one folder, for example /data/lanepulse, and run it from there:
#
#      cd /data/lanepulse
#      sudo bash install.sh        as a system service, run by its own 'lanepulse' account (recommended)
#      bash install.sh             as yourself, no root needed
#
#  LanePulse is installed into that same folder: the program (lanepulse-<version>/, current), its logs, and
#  your data/, backups/ and models/. The newest version found in the folder is installed; an earlier one is kept
#  for rollback. Running it again with a newer package in the folder updates LanePulse and keeps your data.
#
#  It checks the server and the L40S first (the same checks as check-prerequisites.sh), checks every byte of the
#  package, installs, tunes LanePulse for the L40S, proves from inside LanePulse that the GPU works, and prints the
#  address and password.
#
#  Options (all optional):
#      --version X.Y.Z       install this version, when the folder holds more than one
#      --install-driver      (sudo) install the NVIDIA 580 data-centre driver from the .run file in drivers/
#                            when it is missing or too old, then stop and ask for a reboot
#      --prefix DIR          install somewhere else than this folder
#      --port N              web port (otherwise you choose one from the free ports found; --yes takes the first)
#      --data DIR            missions and results (default <folder>/data)
#      --backups DIR         backups (default <folder>/backups; better on another disk)
#      --models DIR          detector models (default <folder>/models)
#      --allow-from CIDR     which network may open it, e.g. 10.0.0.0/8, or "any" (default: this server's network)
#      --video-workers N     video pieces analysed side by side: 1, 2, 3, 4, 6 or 8 (default: from CPU and memory)
#      --no-tuning           install only, leave LanePulse's own default settings
#      --speed-check         time the detector on the L40S at the end (about 2 minutes)
#      --work DIR            where the package is unpacked while installing (needs about 25 GB; default <folder>/.unpack)
#      --yes                 never ask; stop on any problem
#      -h, --help            this text
#  Nothing here uses the internet: the package (and any driver) must already be in this folder.
#  Everything shown is also written to install.log in this folder.
# =====================================================================================================
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -f "$HERE/lib/lanepulse-l40s.sh" ] || { echo "lib/lanepulse-l40s.sh is missing: copy the whole kit folder, not only install.sh."; exit 2; }
# shellcheck source=lib/lanepulse-l40s.sh
. "$HERE/lib/lanepulse-l40s.sh"

PORT=8765; PORT_GIVEN=""; PREFIX=""; WANT_VER=""; INSTALL_DRIVER=""; TUNE=1; SPEED=""; YES=""
VIDEO_WORKERS=""; WORK=""; DATA_ARG=""; BACKUPS_ARG=""; MODELS_ARG=""; ALLOW_ARG=""
while [ $# -gt 0 ]; do
  case "$1" in
    --version) WANT_VER="${2:-}"; shift 2;;
    --download) echo "This kit works offline only: there is no --download. Copy the LanePulse package into $HERE (see READ-ME-FIRST.txt)."; exit 2;;
    --install-driver) INSTALL_DRIVER=1; shift;;
    --prefix) PREFIX="${2:-}"; shift 2;;
    --port) PORT="${2:-}"; PORT_GIVEN=1; shift 2;;
    --data) DATA_ARG="${2:-}"; shift 2;;
    --backups) BACKUPS_ARG="${2:-}"; shift 2;;
    --models) MODELS_ARG="${2:-}"; shift 2;;
    --allow-from) ALLOW_ARG="${2:-}"; shift 2;;
    --video-workers) VIDEO_WORKERS="${2:-}"; shift 2;;
    --no-tuning) TUNE=""; shift;;
    --speed-check) SPEED=1; shift;;
    --work) WORK="${2:-}"; shift 2;;
    --yes|-y) YES=1; shift;;
    -h|--help) sed -n 2,40p "$0" | sed 's/^#  \{0,1\}//'; exit 0;;
    *) echo "Unknown option: $1   (bash install.sh --help lists the options)"; exit 2;;
  esac
done
[[ "$PORT" =~ ^[0-9]+$ ]] && [ "$PORT" -ge 1024 ] && [ "$PORT" -le 65535 ] || { echo "--port must be a number from 1024 to 65535"; exit 2; }
case "$VIDEO_WORKERS" in ""|1|2|3|4|6|8) ;; *) echo "--video-workers must be 1, 2, 3, 4, 6 or 8 (the choices LanePulse offers)"; exit 2;; esac
for v in PREFIX DATA_ARG BACKUPS_ARG MODELS_ARG WORK; do
  val="${!v}"; [ -z "$val" ] || [[ "$val" = /* ]] || printf -v "$v" '%s' "$(pwd)/$val"
done
[ -n "$INSTALL_DRIVER" ] && [ "$(id -u)" != 0 ] && { echo "--install-driver needs root: sudo bash install.sh --install-driver"; exit 2; }

kit_init install.log
ask_yes() { [ -z "$YES" ] && [ -t 0 ] || return 1; local a; read -r -p "$1 Type yes to continue: " a; [ "$a" = yes ]; }
echo; echo "======== $(date '+%Y-%m-%d %H:%M:%S')  LanePulse L40S kit $KIT_VERSION: install, from $HERE, as $(id -un)"
echo "${B}LanePulse server install for the NVIDIA L40S${N}  ($([ "$MODE" = system ] && echo "system service" || echo "as user $(id -un), no root"), into $BASE)"

# ===================================================================================================
step "1/6  Checking this server"
# ===================================================================================================
check_system
step "2/6  Checking the NVIDIA L40S and its driver"
CHANGE=1
check_gpu
if [ "$MODE" = system ] && [ -n "$INSTALL_DRIVER" ] && { [ -z "$DRV" ] || ! ver_ge "$DRV" "$NEED_DRIVER"; }; then
  install_driver
fi
[ -n "$INSTALL_DRIVER" ] && [ -n "$DRV" ] && ver_ge "$DRV" "$NEED_DRIVER" && info "--install-driver: driver $DRV is already new enough; nothing to install."
step "3/6  Checking the install folder, disk, port and start-up"
choose_port
check_folder
check_place

# ===================================================================================================
step "4/6  The LanePulse package"
# ===================================================================================================
DIRS=("$HERE"); [ "$(pwd)" != "$HERE" ] && DIRS+=("$(pwd)")
find_package "$WANT_VER" "${DIRS[@]}" || { missing_package_help "$HERE" "$WANT_VER"
  stop "No LanePulse server package in $HERE. Copy the files listed above into it, then run this again."; }
SIZE_GB="$(du -cb "${SRC[@]}" | tail -1 | awk '{printf "%.1f", $1/1073741824}')"
INSTALLED=""; [ -L "$BASE/current" ] && INSTALLED="$(basename "$(readlink -f "$BASE/current")" | sed 's/^lanepulse-//')"
if [ -n "$INSTALLED" ]; then
  if [ "$INSTALLED" = "$VER" ]; then info "LanePulse $VER is installed already: this run repairs it and re-applies the L40S tuning."
  elif ver_ge "$INSTALLED" "$VER"; then warn "LanePulse $INSTALLED is installed; this installs the older $VER (a downgrade)."
  else info "Updating LanePulse $INSTALLED to $VER (your data is backed up first)."; fi
fi
step "5/6  Checking the package is complete and undamaged"
verify_package

echo
[ "$PROBLEMS" -gt 0 ] && echo "${R}${B}$PROBLEMS problem(s) found above.${N}"
print_admin
if [ "$PROBLEMS" -gt 0 ]; then
  ask_yes "Install anyway? Without a working GPU LanePulse runs on the CPU only (much slower)." \
    || stop "Not installed. Fix the problems above (check-prerequisites.sh shows them again), then run this again."
fi

# ===================================================================================================
step "6/6  Installing LanePulse $VER into $BASE (10-15 minutes)"
# ===================================================================================================
mkdir -p "$BASE" || stop "Cannot create $BASE."
[ "$MODE" = system ] && chmod 755 "$BASE"
rm -rf "$WORK"; mkdir -p "$WORK" || stop "Cannot create $WORK."
trap 'rm -rf "$WORK"' EXIT
echo "  Unpacking into $WORK ..."
cat "${SRC[@]}" | tar -xz -C "$WORK" || stop "Unpacking failed (is the disk full? $(df -Ph "$WORK" | awk 'NR==2 {print $4}') free)."
PKG="$(ls -d "$WORK"/lanepulse-server-*/ 2>/dev/null | head -1)"; PKG="${PKG%/}"
[ -n "$PKG" ] && [ -x "$PKG/install-server.sh" ] || stop "The package has no install-server.sh; it is not a LanePulse server package."
[ "$MODE" = system ] && chmod 755 "$WORK"
ok "Unpacked"
# LanePulse's own installer puts the system service in /opt/lanepulse; here it goes into this folder instead.
if [ "$MODE" = system ]; then
  grep -q '^  BASE=/opt/lanepulse$' "$PKG/install-server.sh" \
    || stop "This LanePulse package installs the system service differently than this kit expects. Install without sudo,
         or use --prefix /opt/lanepulse."
  sed -i 's|^  BASE=/opt/lanepulse$|  BASE="${LANEPULSE_HOME:-/opt/lanepulse}"|' "$PKG/install-server.sh"
fi
export LANEPULSE_HOME="$BASE"
# Where data, backups and models go: as given now, else as the earlier install had them, else inside this folder.
ARGS=(--port "$PORT")
[ -n "$ALLOW_ARG" ] && ARGS+=(--allow-from "$ALLOW_ARG")
PREV_CONF=""; [ -f "$CONF" ] && PREV_CONF=1
# After an uninstall that kept the data: the same data, backups and models folders again.
if [ -z "$PREV_CONF" ] && [ -f "$BASE/.lanepulse-kept" ]; then
  DEF_DATA="$(sed -n 's/^DATA="\(.*\)"$/\1/p' "$BASE/.lanepulse-kept")"; DEF_BACKUPS="$(sed -n 's/^BACKUPS="\(.*\)"$/\1/p' "$BASE/.lanepulse-kept")"
  DEF_MODELS="$(sed -n 's/^MODELS="\(.*\)"$/\1/p' "$BASE/.lanepulse-kept")"
  info "Using the data kept from the earlier install: $DEF_DATA"
fi
if [ -n "$DATA_ARG" ]; then ARGS+=(--data "$DATA_ARG"); elif [ -z "$PREV_CONF" ]; then ARGS+=(--data "$DEF_DATA"); fi
if [ -n "$BACKUPS_ARG" ]; then ARGS+=(--backups "$BACKUPS_ARG"); elif [ -z "$PREV_CONF" ]; then ARGS+=(--backups "$DEF_BACKUPS"); fi
if [ -n "$MODELS_ARG" ]; then ARGS+=(--models "$MODELS_ARG"); elif [ -z "$PREV_CONF" ]; then ARGS+=(--models "$DEF_MODELS"); fi
if ! "$PKG/install-server.sh" "${ARGS[@]}"; then
  stop "LanePulse's own installer reported a problem (see the lines just above). Your earlier LanePulse, if any, is unchanged."
fi
rm -rf "$WORK"
rm -f "$BASE/.lanepulse-kept"
[ -f "$CONF" ] || stop "The settings file $CONF is missing after the install."
# shellcheck disable=SC1090
. "$CONF"
PY="$BASE/current/python/bin/python3"
# Red Hat with SELinux: LanePulse's own installer labels its Python (bin_t) and logs (var_log_t). Outside /opt the
# rest of the folder would keep the label of /data (often default_t), which systemd may not read; label the program
# parts as usr_t, like /opt and /usr.
if [ "$MODE" = system ]; then selinux_folder_label "$BASE"; fi
# The uninstall that comes with LanePulse removes /opt/lanepulse for a system service; this kit's uninstall.sh
# knows this folder. Point the 'lanepulse uninstall' command to it.
if [ -f "$BASE/uninstall-server.sh" ]; then
  printf '#!/bin/bash\n# Installed by the L40S kit: LanePulse lives in %s.\nexec bash "%s/uninstall.sh" "$@"\n' "$BASE" "$HERE" > "$BASE/uninstall-server.sh"
  chmod 755 "$BASE/uninstall-server.sh"
fi

step "L40S tuning and GPU proof"
if [ -n "$TUNE" ]; then
  # Video pieces analysed side by side, sharing one loaded detector on the GPU. The L40S has room for many; what
  # limits it is the CPU decoding the video (about 4 cores each) and memory (about 8 GB each).
  FORCED=1
  if [ -z "$VIDEO_WORKERS" ]; then
    FORCED=""; VIDEO_WORKERS=$(( CORES / 4 )); M=$(( MEM_GB / 8 ))
    [ "$M" -lt "$VIDEO_WORKERS" ] && VIDEO_WORKERS=$M
    if   [ "$VIDEO_WORKERS" -ge 8 ]; then VIDEO_WORKERS=8      # LanePulse offers 1, 2, 3, 4, 6 or 8
    elif [ "$VIDEO_WORKERS" -ge 6 ]; then VIDEO_WORKERS=6
    elif [ "$VIDEO_WORKERS" -le 2 ]; then VIDEO_WORKERS=2; fi
    [ -z "$GPU_OK" ] && VIDEO_WORKERS=1
  fi
  ACCEL="auto"; [ -n "$GPU_OK" ] && ACCEL="cuda"
  TMPC="$(mktemp)"
  awk '/^# --- L40S tuning/{skip=1} /^# --- end of L40S tuning/{skip=0; next} !skip' "$CONF" \
    | sed '/^TWB_ACCELERATOR=/d; /^# auto, cuda or cpu$/d' > "$TMPC"
  cat >> "$TMPC" <<CFG
# --- L40S tuning (install.sh of the L40S kit; written again by every run of it) ---
# auto, cuda or cpu. cuda: the detectors go to the L40S first (the CPU only if the GPU fails).
TWB_ACCELERATOR="$ACCEL"
# PyTorch (training; SAM 3.1 where it runs on the GPU): grow GPU memory in place instead of fragmenting the 48 GB.
PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
# Load only the CUDA code that is used: faster start, less GPU memory.
CUDA_MODULE_LOADING="LAZY"
# Only the L40S (GPU 0), numbered as in nvidia-smi.
CUDA_DEVICE_ORDER="PCI_BUS_ID"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
# --- end of L40S tuning ---
CFG
  cat "$TMPC" > "$CONF"; rm -f "$TMPC"
  ok "Settings for the L40S written to $CONF (detectors: $ACCEL)"

  MD="$DATA/mission_defaults.json"
  RES="$(as_svc "$PY" -I - "$MD" "$VIDEO_WORKERS" "$FORCED" <<'PYEOF'
import json, os, sys, tempfile
path, n, forced = sys.argv[1], int(sys.argv[2]), bool(sys.argv[3])
try:
    d = json.load(open(path, encoding="utf-8"))
    if not isinstance(d, dict): d = {}
except (OSError, ValueError):
    d = {}
vi = d.setdefault("video", {})
cur = vi.get("video_workers")
if forced or cur in (None, 1):
    vi["video_workers"] = n
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path))
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=2)
    os.chmod(tmp, 0o644); os.replace(tmp, path)
    print(f"set {n}")
else:
    print(f"kept {cur}")
PYEOF
)"
  case "$RES" in
    set*) ok "New missions analyse video in ${RES#set } pieces side by side (LanePulse: Settings > Video > Analyse side by side)";;
    kept*) ok "Video pieces side by side: ${RES#kept } (your own choice, kept; --video-workers N changes it)";;
    *) warn "Could not set the number of video pieces side by side ($RES)";;
  esac
  echo "  Restarting LanePulse with these settings..."
  "$LP" restart >/dev/null 2>&1 || warn "lanepulse restart reported a problem; see: lanepulse logs"
  for _ in $(seq 120); do curl -fsS -m 2 "http://127.0.0.1:$PORT/api/health" >/dev/null 2>&1 && break; sleep 1; done
  curl -fsS -m 2 "http://127.0.0.1:$PORT/api/health" >/dev/null 2>&1 && ok "LanePulse is running again" \
    || bad "LanePulse did not answer after the restart. See: lanepulse logs"
fi

# The GPU, seen from inside LanePulse's own Python: PyTorch (training, SAM 3.1) and ONNX Runtime (the detectors).
echo "  Testing the GPU from inside LanePulse (about 30 seconds)..."
GPUTEST="$(as_svc env CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" CUDA_MODULE_LOADING=LAZY "$PY" -I - <<'PYEOF' 2>&1
import time
try:
    import torch
    if not torch.cuda.is_available():
        print("TORCH no GPU (CUDA not available to PyTorch)")
    else:
        p = torch.cuda.get_device_properties(0)
        print(f"TORCH {p.name}, {p.total_memory/2**30:.0f} GB, compute {p.major}.{p.minor}, PyTorch {torch.__version__} CUDA {torch.version.cuda}")
        a = torch.randn(8192, 8192, device="cuda", dtype=torch.float16); b = torch.randn_like(a)
        for _ in range(3): a @ b
        torch.cuda.synchronize(); t = time.time(); n = 20
        for _ in range(n): a @ b
        torch.cuda.synchronize(); dt = time.time() - t
        print(f"TFLOPS {2*8192**3*n/dt/1e12:.0f}")
except Exception as e:
    print(f"TORCH error: {e}")
try:
    import onnxruntime as ort
    from onnx import helper, TensorProto
    # A one-step model, run on the GPU: shows that ONNX Runtime can really load CUDA (not only that it was built for it).
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 8])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 8])
    g = helper.make_graph([helper.make_node("Relu", ["x"], ["y"])], "t", [x], [y])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)]); m.ir_version = 8
    ort.set_default_logger_severity(4)
    sess = ort.InferenceSession(m.SerializeToString(), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    print("ORT " + ("CUDA" if sess.get_providers()[0] == "CUDAExecutionProvider" else "no CUDA") + f" (ONNX Runtime {ort.__version__})")
except Exception as e:
    print(f"ORT error: {e}")
PYEOF
)"
echo "$GPUTEST" | sed 's/^/        /'
if echo "$GPUTEST" | grep -q '^TORCH .*compute'; then
  ok "Training (PyTorch) uses the GPU: $(echo "$GPUTEST" | sed -n 's/^TORCH //p')"
  TF="$(echo "$GPUTEST" | sed -n 's/^TFLOPS //p')"
  if [ -n "$TF" ]; then
    if [ -n "$L40S" ] && [ "$TF" -lt 150 ] 2>/dev/null; then
      warn "Half-precision speed: $TF TFLOPS; a healthy L40S reaches about 250-350. Check cooling, power limit and PCIe slot."
    else ok "Half-precision speed: $TF TFLOPS"; fi
  fi
elif [ -n "$GPU_OK" ]; then bad "PyTorch inside LanePulse cannot use the GPU (see above)."
else info "PyTorch runs on the CPU (no working GPU)."; fi
GPU_PROVEN=""; echo "$GPUTEST" | grep -q '^TORCH .*compute' && echo "$GPUTEST" | grep -q '^ORT CUDA' && GPU_PROVEN=1
if echo "$GPUTEST" | grep -q '^ORT CUDA'; then ok "The detectors (ONNX Runtime) use the GPU"
elif [ -n "$GPU_OK" ]; then bad "The detectors (ONNX Runtime) cannot use the GPU, so they run on the CPU. Most often the driver is older
         than $NEED_DRIVER: update it (sudo bash install.sh --install-driver)."
else info "The detectors run on the CPU."; fi

if [ -n "$SPEED" ]; then
  echo "  Timing the detector on this server (about 2 minutes)..."
  "$LP" speed-check || warn "The speed check did not finish; see $BASE/logs/speed-check.txt"
fi

# ---------------------------------------------------------------------------------------------------
IP="$( (hostname -I 2>/dev/null || true) | awk '{print $1}')"; IP="${IP:-$(hostname)}"
KEY="$(as_svc "$PY" -c 'import sys; from trafficwb.web.app import main; sys.exit(main(sys.argv[1:]))' password --data "$DATA" --show 2>/dev/null || true)"
S=""; [ "$MODE" = system ] && S="sudo "
echo
if [ -n "$GPU_PROVEN" ]; then echo "${G}${B}LanePulse $VER is installed in $BASE and running on the L40S.${N}"
else echo "${Y}${B}LanePulse $VER is installed in $BASE and running, but not on the GPU yet (see the [FAIL] lines above).${N}"; fi
echo "  Open it from another computer:   ${B}http://$IP:$PORT${N}"
[ -n "$KEY" ] && echo "  Password (asked once by the browser):   ${B}$KEY${N}" \
             || echo "  Password: set one with  ${S}lanepulse password"
echo "  Program: $BASE/current   Data: $DATA   Backups: $BACKUPS   Models: $MODELS   Logs: $BASE/logs"
echo "  Everyday commands$([ "$MODE" = user ] && echo " (log out and in once first)"):"
echo "        lanepulse status          running? GPU use?"
echo "        lanepulse logs            what it is doing"
echo "        ${S}lanepulse restart       restart it"
echo "        ${S}lanepulse password      set a new password"
echo "        ${S}bash $HERE/uninstall.sh   remove it (keeps your data)"
echo "  The package file(s) in $PKG_DIR ($SIZE_GB GB) are no longer needed once LanePulse works; keep them to reinstall."
if [ "$MODE" = user ]; then
  echo "  If other computers cannot open it, the administrator opens port $PORT in the firewall (the command is printed above, '8. Firewall')."
fi
print_admin
echo "  ($PROBLEMS problem(s), $WARNINGS warning(s); the full record is in $LOG)"

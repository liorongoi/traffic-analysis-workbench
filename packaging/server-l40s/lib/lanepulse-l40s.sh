# shellcheck shell=bash disable=SC2034
# =====================================================================================================
#  Shared by check-prerequisites.sh, install.sh and uninstall.sh (LanePulse server kit for the NVIDIA L40S).
#  Not run by itself. Keep the lib folder next to the three scripts.
# =====================================================================================================
KIT_VERSION="2.2 (L40S, offline, December 2026)"
# This kit never uses the internet: everything it needs must already be in its folder.
# The NVIDIA driver. LanePulse (0.2.19 and later) carries two CUDA versions: PyTorch (training, SAM 3.1) is built
# for CUDA 12.8, which runs on driver 525.60.13 or newer; ONNX Runtime (the detectors) is built for CUDA 13, which
# needs driver 580.65.06 or newer. Below that the detectors quietly fall back to the CPU. The kit installs the 580
# branch (NVIDIA's long-term-support branch for data-centre GPUs, supports the L40S).
MIN_DRIVER="525.60.13"; NEED_DRIVER="580.65.06"; DRIVER_BRANCH=580

# Fingerprints of published LanePulse server packages: each piece, and the whole joined file. A version not listed
# here is checked against the SHA256SUMS file next to it, when there is one.
declare -A PART_SHA=(
  [lanepulse-server-0.2.22-linux-x86_64.tar.gz.001]=20ef99cbd6f3166bba76f6774cf762f78c86fb73c9b936ea11f3f5afe11b74c9
  [lanepulse-server-0.2.22-linux-x86_64.tar.gz.002]=0c8ad2b7c9bf37c2ec8319bd2fd555d9e5b2e7b3c1812e83fd2c3c901d1e3d48
  [lanepulse-server-0.2.22-linux-x86_64.tar.gz.003]=47deef975ea96ac1d6fed1869509624377596b415ea4ffbc74d90bf9bb49a6f7
  [lanepulse-server-0.2.22-linux-x86_64.tar.gz.004]=385b751ec4f825e72b05756fb7c1db5f106db527d585920b70e488ede0954f0f
  [lanepulse-server-0.2.22-linux-x86_64.tar.gz.005]=df74674e428f40d58a9a6d9514561dc31be25e2a25edaa373c508f18936a4b2e
  [lanepulse-server-0.2.22-linux-x86_64.tar.gz.006]=28959e8cd561a17e2b4dccb8060b9395c27582f5c9360a193b013e7d35401a2e
  [lanepulse-server-0.2.22-linux-x86_64.tar.gz.007]=92da927d897e5b5602e84cbcfa788fe5a0b424d96b396c85452d7cae493ecb8a
  [lanepulse-server-0.2.19-linux-x86_64.tar.gz.001]=8caf9d70a3612c2da63894cb753f6b4680575a41bae20acd2a38b7e49ff4631f
  [lanepulse-server-0.2.19-linux-x86_64.tar.gz.002]=e7fdcceb49a5d7b63120d69da1f34129516c4122ba4cc2b027e25f9fe9f8ad84
  [lanepulse-server-0.2.19-linux-x86_64.tar.gz.003]=ada53a782b36f9f34da1d07d94c4265e661c35f351fd408c32baf6c91e302b72
  [lanepulse-server-0.2.19-linux-x86_64.tar.gz.004]=49250556908fa172a80811ba3bc0f52c768ee174c6c83e054d70132035dfefb9
  [lanepulse-server-0.2.19-linux-x86_64.tar.gz.005]=005efd05dcad73f0d6c09d1d4a9a4a166268cbff86f5280741d182c1ee619e42
  [lanepulse-server-0.2.19-linux-x86_64.tar.gz.006]=b90c3d1a47f6a81a4fcf3350c2a9fd90fe676f30d4ac910b650ce9082751b9e1
  [lanepulse-server-0.2.18-linux-x86_64.tar.gz.001]=7f8823756e1011086f68e2e3a34568b5651029840bb8b7d5184cdaae67fcd98b
  [lanepulse-server-0.2.18-linux-x86_64.tar.gz.002]=715500d8ebef52433bd92ebdd2725888ccd93990ef644b22139bd1f19d6ba581
  [lanepulse-server-0.2.18-linux-x86_64.tar.gz.003]=1b1c4639b190cf722808a0fd81e57975147210691dc0adf8600cebe1280e5833
  [lanepulse-server-0.2.18-linux-x86_64.tar.gz.004]=5697b108545fec5f8ff82e3f99f8a75e8cdf9ca28f9de6f8c24fa5c4b38c8ee1
  [lanepulse-server-0.2.18-linux-x86_64.tar.gz.005]=b895222816637ecb29f676f9d9da12cd87ceddcc2fd8df3bdbce2e8e464927bb
  [lanepulse-server-0.2.18-linux-x86_64.tar.gz.006]=32e8ba43afe2140dcd1b9bf1c04fae2c6b2ec0b8316f8be6e0008d4dfb1b59e6
)
declare -A WHOLE_SHA=(
  [lanepulse-server-0.2.18-linux-x86_64.tar.gz]=1b85dbdbd482feb123e65f650a8e0bafac91514538525c9f4d2deaff24c30cec
  [lanepulse-server-0.2.22-linux-x86_64.tar.gz]=30de699420b3d5dbf262e6a3c374c90a18d41727760002919d1e2b9cd2493073
  [lanepulse-server-0.2.19-linux-x86_64.tar.gz]=88e20d552c499972e5c821606c410c919f1a19b7e4d2d2933bdee3f6b9a5ff1f
)
declare -A VERIFIED=()

# ---------------------------------------------------------------------------------------------------
#  Where things go, output and the log
# ---------------------------------------------------------------------------------------------------
kit_init() {   # kit_init <log file name>.  Uses HERE (the kit folder) and PREFIX (where LanePulse goes; default HERE).
  BASE="${PREFIX:-$HERE}"; BASE="${BASE%/}"
  DEF_DATA="$BASE/data"; DEF_BACKUPS="$BASE/backups"; DEF_MODELS="$BASE/models"
  if [ "$(id -u)" = 0 ]; then
    MODE=system; CONF=/etc/lanepulse/lanepulse.conf; LP=/usr/local/bin/lanepulse
  else
    MODE=user; CONF="$BASE/lanepulse.conf"; LP="$HOME/.local/bin/lanepulse"
  fi
  # The log goes next to the scripts (or into the home folder when that folder cannot be written).
  LOG="$HERE/$1"; { touch "$LOG" 2>/dev/null && [ -w "$LOG" ]; } || LOG="$HOME/$1"
  TTY=""; [ -t 1 ] && TTY=1
  # Everything shown on screen also goes into the log file.
  exec > >(tee -a "$LOG") 2>&1
  if [ -n "$TTY" ]; then G=$'\e[32m'; Y=$'\e[33m'; R=$'\e[31m'; B=$'\e[1m'; N=$'\e[0m'; else G=; Y=; R=; B=; N=; fi
  WARNINGS=0; PROBLEMS=0; ADMIN=()
  OS_ID=""; OS_VER=""; OS="unknown Linux"
  if [ -r /etc/os-release ]; then
    OS="$(. /etc/os-release; echo "${PRETTY_NAME:-unknown}")"
    OS_ID="$(. /etc/os-release; echo "${ID:-}")"; OS_VER="$(. /etc/os-release; echo "${VERSION_ID:-}")"
  fi
  OS_MAJ="${OS_VER%%.*}"
  FAMILY=other
  case "$OS_ID" in ubuntu|debian) FAMILY=ubuntu;; rhel|rocky|almalinux|centos|ol) FAMILY=rhel;; esac
  MEM_GB="$(awk '/MemTotal/ {printf "%d", $2/1048576 + 0.5}' /proc/meminfo)"
  CORES="$(nproc)"
}
ok()   { echo "  ${G}[ OK ]${N}  $*"; }
info() { echo "  [INFO]  $*"; }
warn() { echo "  ${Y}[WARN]${N}  $*"; WARNINGS=$((WARNINGS+1)); }
bad()  { echo "  ${R}[FAIL]${N}  $*"; PROBLEMS=$((PROBLEMS+1)); }
step() { echo; echo "${B}== $*${N}"; }
stop() {
  echo; echo "${R}${B}STOPPED:${N} $*"
  echo "Send the file $LOG to whoever helps you; it has all the details."
  exit 1
}
admin() { ADMIN+=("$*"); }
ver_ge() { [ "$(printf '%s\n%s\n' "$2" "$1" | sort -V | head -1)" = "$2" ]; }   # ver_ge A B: A >= B
as_svc() { if [ "$MODE" = system ] && id lanepulse >/dev/null 2>&1; then runuser -u lanepulse -- "$@"; else "$@"; fi; }
existing_dir() { local d="$1"; while [ ! -d "$d" ]; do d="$(dirname "$d")"; done; echo "$d"; }
free_gb() { df -Pk "$(existing_dir "$1")" | awk 'NR==2 {printf "%d", $4/1048576}'; }
same_fs() { [ "$(df -P "$(existing_dir "$1")" | awk 'NR==2{print $1}')" = "$(df -P "$(existing_dir "$2")" | awk 'NR==2{print $1}')" ]; }
num() { [[ "$1" =~ ^[0-9]+(\.[0-9]+)?$ ]] && echo "$1"; }
print_admin() {
  if [ ${#ADMIN[@]} -gt 0 ]; then
    echo; echo "${B}Ask the server's administrator to do this (it needs root, once):${N}"
    for a in "${ADMIN[@]}"; do echo "   - $a"; done
  fi
}

# ===================================================================================================
#  Checks (CHANGE=1: as root, fix what can be fixed safely: persistence mode, compute mode)
# ===================================================================================================
check_system() {
  [ "$(uname -m)" = x86_64 ] && ok "Processor: x86_64" || bad "Processor is $(uname -m); LanePulse needs an x86_64 (Intel/AMD) server."
  case "$FAMILY:$OS_MAJ" in
    ubuntu:22|ubuntu:24|ubuntu:26|rhel:8|rhel:9|rhel:10) ok "System: $OS";;
    *) warn "System: $OS. Tested on Ubuntu 22.04/24.04 and Red Hat/Rocky/Alma 8 and 9; trying anyway.";;
  esac
  ok "Kernel: $(uname -r)"
  local glibc; glibc="$(getconf GNU_LIBC_VERSION 2>/dev/null | awk '{print $2}')"
  if [ -n "$glibc" ] && ver_ge "$glibc" 2.28; then ok "C library: glibc $glibc"
  else warn "C library: glibc ${glibc:-unknown}; 2.28 or newer is expected (Ubuntu 20.04+/Red Hat 8+)."; fi
  local t missing=()
  for t in bash tar gzip sha256sum curl awk sed df sort; do command -v "$t" >/dev/null 2>&1 || missing+=("$t"); done
  if [ ${#missing[@]} -eq 0 ]; then ok "Tools: bash, tar, gzip, sha256sum, curl, awk, sed"
  else bad "Missing commands: ${missing[*]}"
       admin "Install the standard tools ${missing[*]} from the installation DVD or your local mirror ($(offline_how "${missing[@]}"))"; fi
  if [ "$MODE" = user ]; then ok "User: $(id -un), a normal user: LanePulse runs as you, from $BASE"
  else ok "Running as root: LanePulse becomes a system service, from $BASE, run by its own 'lanepulse' account"; fi
  if   [ "$MEM_GB" -ge 64 ]; then ok "Memory: $MEM_GB GB"
  elif [ "$MEM_GB" -ge 32 ]; then ok "Memory: $MEM_GB GB (64 GB is comfortable with the L40S: training and SAM 3.1 next to analysis)"
  elif [ "$MEM_GB" -ge 16 ]; then warn "Memory: $MEM_GB GB works; 64 GB is recommended to keep the L40S busy."
  else bad "Memory: $MEM_GB GB is too little; at least 16 GB is needed, 64 GB recommended."; fi
  if [ "$CORES" -ge 16 ]; then ok "CPU cores: $CORES"
  elif [ "$CORES" -ge 8 ]; then ok "CPU cores: $CORES (16 or more keep the L40S fed with video frames)"
  else warn "CPU cores: $CORES. Video decoding runs on the CPU; with fewer than 8 cores the L40S will wait for frames."; fi
  local shm; shm="$(df -Pk /dev/shm 2>/dev/null | awk 'NR==2 {printf "%d", $2/1048576}')"
  if [ -n "$shm" ] && [ "$shm" -lt 2 ]; then
    warn "Shared memory (/dev/shm) is only $shm GB; training loads images through it. 8 GB or more is better."
    admin "Enlarge /dev/shm to at least 8 GB (for example in /etc/fstab: tmpfs /dev/shm tmpfs defaults,size=16g 0 0)"
  fi
  local nofile; nofile="$(ulimit -n)"
  if [ "$nofile" != unlimited ] && [ "$nofile" -lt 4096 ] 2>/dev/null; then
    warn "Open-files limit is $nofile; LanePulse with many videos wants 4096 or more."
    admin "Raise the open-files limit for $(id -un) to 65536 (/etc/security/limits.conf: $(id -un) - nofile 65536)"
  fi
  if command -v systemctl >/dev/null 2>&1 && [ -d /run/systemd/system ]; then ok "Service manager: systemd"
  elif [ "$MODE" = system ]; then bad "This server does not run systemd; the system service needs it (install without sudo instead)."
  else info "No systemd here: LanePulse is started through cron instead."; fi
}

check_gpu() {
  GPU_OK=""; L40S=""; DRV=""; COUNT=0
  q() { nvidia-smi --query-gpu="$1" --format=csv,noheader,nounits 2>/dev/null | head -1 | sed 's/^ *//; s/ *$//'; }
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
    COUNT="$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)"
    local idx name mem bus
    while IFS=, read -r idx name mem bus; do
      ok "GPU $idx:$name,${mem} MiB, PCI$bus"
      case "$name" in *L40S*) L40S=1;; esac
    done < <(nvidia-smi --query-gpu=index,name,memory.total,pci.bus_id --format=csv,noheader,nounits)
    local NAME MEM_MIB; NAME="$(q name)"; MEM_MIB="$(num "$(q memory.total)")"; DRV="$(q driver_version)"
    if [ -z "$L40S" ]; then
      warn "No NVIDIA L40S found ($NAME). LanePulse still works on this GPU; the L40S tuning is applied with care."
    elif [[ "$NAME" =~ L40S-[0-9]+[A-Z] ]]; then
      warn "This is a virtual GPU slice of an L40S ($NAME), not the whole card. It works if its licence is valid
         (nvidia-smi -q | grep -i licen). A 'C' (compute) profile with 24 GB or more is recommended."
    fi
    if [ -n "$MEM_MIB" ] && [ "${MEM_MIB%.*}" -ge 40000 ]; then ok "GPU memory: $MEM_MIB MiB (every detector, SAM 3.1 and training fit at the same time)"
    elif [ -n "$MEM_MIB" ]; then warn "GPU memory: $MEM_MIB MiB; the L40S has 48 GB. Fewer video pieces will run side by side."; fi

    if ! ver_ge "$DRV" "$MIN_DRIVER"; then
      bad "NVIDIA driver $DRV is too old: LanePulse would run everything on the CPU (it needs $NEED_DRIVER or newer)."
      admin "Update the NVIDIA driver to the $DRIVER_BRANCH data-centre driver (sudo bash install.sh --install-driver), then reboot"
    elif ! ver_ge "$DRV" "$NEED_DRIVER"; then
      bad "NVIDIA driver $DRV is too old for the detectors (CUDA 13: driver $NEED_DRIVER or newer). Training would use the
         GPU, but vehicle detection would run on the CPU, many times slower."
      admin "Update the NVIDIA driver to the $DRIVER_BRANCH data-centre driver, $NEED_DRIVER or newer (sudo bash install.sh --install-driver), then reboot"
      driver_offline_readiness
      GPU_OK=1
    else
      ok "NVIDIA driver $DRV (CUDA $(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA Version: *\([0-9.]*\).*/\1/p' | head -1) capable)"
      GPU_OK=1
    fi
    if [ -r /proc/driver/nvidia/version ]; then
      grep -q "Open Kernel" /proc/driver/nvidia/version && info "Kernel module: NVIDIA open kernel module" || info "Kernel module: NVIDIA proprietary kernel module"
    fi

    local PM CM ECC TEMP PL PLMAX W WMAX GMAX SLOW
    PM="$(q persistence_mode)"
    if [ "$PM" = Enabled ]; then ok "Persistence mode: on (the GPU stays ready between jobs)"
    elif [ "$MODE" = system ] && [ -n "${CHANGE:-}" ]; then
      if systemctl enable --now nvidia-persistenced >/dev/null 2>&1 || nvidia-smi -pm 1 >/dev/null 2>&1; then
        ok "Persistence mode: turned on now (nvidia-persistenced)"
      else warn "Persistence mode is off and could not be turned on."; fi
    elif [ "$MODE" = system ]; then warn "Persistence mode is off; the install turns it on."
    else
      warn "Persistence mode is off: each start of the GPU takes a few seconds longer."
      admin "Keep the GPU ready (persistence mode): sudo systemctl enable --now nvidia-persistenced"
    fi
    CM="$(q compute_mode)"
    case "$CM" in
      Default) ok "Compute mode: Default (LanePulse, training and the speed check can share the GPU)";;
      "") ;;
      *) if [ "$MODE" = system ] && [ -n "${CHANGE:-}" ] && nvidia-smi -c DEFAULT >/dev/null 2>&1; then ok "Compute mode was $CM; set to Default"
         elif [ "$MODE" = system ]; then warn "Compute mode is $CM; the install sets it to Default."
         else bad "Compute mode is $CM: training and analysis could not share the GPU."
              admin "Set the GPU's compute mode to Default: sudo nvidia-smi -c DEFAULT"; fi;;
    esac
    ECC="$(q ecc.mode.current)"; [ -n "$ECC" ] && [ "$ECC" != "[N/A]" ] && info "ECC memory protection: $ECC"
    TEMP="$(num "$(q temperature.gpu)")"; PL="$(num "$(q power.limit)")"; PLMAX="$(num "$(q power.max_limit)")"
    if [ -n "$TEMP" ] && [ "$TEMP" -ge 85 ]; then
      warn "GPU temperature is $TEMP C: check the server's airflow (the L40S has no fan of its own)."
    elif [ -n "$TEMP" ]; then ok "GPU temperature: $TEMP C"; fi
    if [ -n "$PL" ] && [ -n "$PLMAX" ] && awk -v a="$PL" -v b="$PLMAX" 'BEGIN{exit !(a+0 < b*0.9)}'; then
      warn "Power limit is ${PL%.*} W of ${PLMAX%.*} W possible: the GPU runs slower than it could (sudo nvidia-smi -pl ${PLMAX%.*})."
    elif [ -n "$PL" ]; then ok "Power limit: ${PL%.*} W"; fi
    W="$(num "$(q pcie.link.width.current)")"; WMAX="$(num "$(q pcie.link.width.max)")"; GMAX="$(num "$(q pcie.link.gen.max)")"
    if [ -n "$W" ] && [ -n "$WMAX" ] && [ "$W" -lt "$WMAX" ]; then
      warn "PCIe link is x$W of x$WMAX: the card may sit in a narrower slot or riser (video frames reach it slower)."
    elif [ -n "$W" ]; then ok "PCIe link: x$W, up to Gen ${GMAX:-?}"; fi
    SLOW="$(nvidia-smi --query-gpu=clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.hw_power_brake_slowdown --format=csv,noheader 2>/dev/null \
            || nvidia-smi --query-gpu=clocks_throttle_reasons.hw_thermal_slowdown,clocks_throttle_reasons.hw_power_brake_slowdown --format=csv,noheader 2>/dev/null)"
    if echo "$SLOW" | grep -qE '(^|, *)Active'; then warn "The GPU is slowing itself down right now (overheating or power brake): check cooling and power cables."; fi
    [ "$COUNT" -gt 1 ] && info "$COUNT GPUs found; LanePulse uses the first one (GPU 0)."

    if [ "$MODE" = user ]; then
      if [ -r /dev/nvidiactl ] && [ -w /dev/nvidiactl ] && [ -r /dev/nvidia0 ] && [ -w /dev/nvidia0 ]; then ok "Your user can open the GPU"
      else bad "Your user cannot open the GPU (/dev/nvidiactl, /dev/nvidia0)."; GPU_OK=""
           admin "Give user $(id -un) access to the GPU: sudo usermod -aG video,render $(id -un)   (then log out and in)"; fi
    fi
  else
    if lsmod 2>/dev/null | grep -q '^nouveau'; then info "The open-source 'nouveau' driver has the card; the NVIDIA driver replaces it."; fi
    if command -v lspci >/dev/null 2>&1 && lspci -nn 2>/dev/null | grep -qi 'nvidia.*\[10de:26b9\]'; then
      info "An NVIDIA L40S is in the server (PCI id 10de:26b9), but its driver is not working."
    fi
    bad "No working NVIDIA driver (nvidia-smi does not work). LanePulse would run on the CPU only (very slow)."
    driver_offline_readiness
    admin "Install the NVIDIA $DRIVER_BRANCH data-centre driver ($NEED_DRIVER or newer): sudo bash install.sh --install-driver, then reboot"
  fi
  if command -v mokutil >/dev/null 2>&1 && mokutil --sb-state 2>/dev/null | grep -qi enabled; then
    if [ "$FAMILY" = rhel ] && [ -z "$DRV" ]; then
      warn "Secure Boot is on: a driver built on this Red Hat server must be signed to load (see the guide, section 4)."
    else info "Secure Boot: on"; fi
  fi
}

check_folder() {   # the install folder itself, and other LanePulse installs on this server
  local d="$BASE" e
  if [ -d "$d" ]; then
    if [ "$MODE" = user ] && ! [ -w "$d" ]; then bad "You cannot write to $d."; admin "Give user $(id -un) write access to $d (sudo chown -R $(id -un) $d)"
    else ok "Install folder: $d"; fi
  else
    e="$(existing_dir "$d")"
    if [ "$MODE" = user ] && ! [ -w "$e" ]; then bad "$d does not exist and you cannot create it in $e."; admin "Create $d for user $(id -un): sudo mkdir -p $d && sudo chown $(id -un) $d"
    else ok "Install folder: $d (created during the install)"; fi
  fi
  if [ "$MODE" = system ]; then
    # The service account must be able to pass through every folder above the install folder.
    local p blocked=(); p="$(dirname "$d")"
    while [ "$p" != / ] && [ -n "$p" ]; do
      [ -d "$p" ] && [ "$(( 0$(stat -c %a "$p") & 1 ))" = 0 ] && blocked+=("$p")
      p="$(dirname "$p")"
    done
    if [ ${#blocked[@]} -gt 0 ]; then
      bad "The LanePulse service account cannot pass through ${blocked[*]} (no 'x' for others)."
      admin "Let other accounts pass through: sudo chmod o+x ${blocked[*]}"
    fi
  fi
  # Another LanePulse on this server, somewhere else?
  local other=""
  if [ -f /etc/lanepulse/lanepulse.conf ]; then
    e="$(sed -n 's/^BASE="\{0,1\}\([^"]*\)"\{0,1\}$/\1/p' /etc/lanepulse/lanepulse.conf | head -1)"
    [ -n "$e" ] && [ "${e%/}" != "$BASE" ] && other="$e (system service)"
  fi
  if [ -z "$other" ] && [ -f "$HOME/lanepulse/lanepulse.conf" ] && [ "$HOME/lanepulse" != "$BASE" ]; then other="$HOME/lanepulse"; fi
  if [ -n "$other" ]; then
    warn "Another LanePulse is installed in $other. Remove it first (its uninstall keeps its data), or use another --port."
  fi
}

driver_offline_readiness() {   # what an offline driver install (NVIDIA .run file) would need here
  local kver run; kver="$(uname -r)"
  run="$(ls -1 "$HERE"/NVIDIA-Linux-x86_64-*.run "$HERE"/drivers/NVIDIA-Linux-x86_64-*.run 2>/dev/null | sort -V | tail -1)"
  if [ -n "$run" ]; then info "Driver installer ready: $run (install.sh --install-driver uses it, offline)"
  else info "For an offline driver update, copy NVIDIA's .run installer (580.65.06 or newer) into $HERE/drivers/ (see the guide)."; fi
  local tools=()
  command -v gcc >/dev/null 2>&1 || tools+=("gcc")
  command -v make >/dev/null 2>&1 || tools+=("make")
  [ -d "/lib/modules/$kver/build" ] || tools+=("kernel-devel-$kver")
  [ ${#tools[@]} -eq 0 ] && info "Build tools for the driver: present (gcc, make, kernel-devel-$kver)" \
    || info "The driver installer would also need: ${tools[*]} (from the Red Hat DVD/ISO or your local mirror, or as .rpm files in drivers/; guide, section 3)"
}

# ---------------------------------------------------------------------------------------------------
#  Ports
# ---------------------------------------------------------------------------------------------------
PORT_CHOICES=(8765 8780 8080 8000 8888 9000 9090 8800 8090 8501)
port_used() {   # port_used N: something listens on TCP port N
  if command -v ss >/dev/null 2>&1; then ss -ltnH 2>/dev/null | awk '{print $4}' | grep -qE "[:.]$1\$"
  else (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null; fi
}
port_is_lanepulse() { curl -fsS -m 2 "http://127.0.0.1:$1/api/health" >/dev/null 2>&1; }
free_ports() { local p; for p in "${PORT_CHOICES[@]}"; do port_used "$p" || echo "$p"; done; }
conf_port() { [ -f "$CONF" ] && sed -n 's/^\(export \)\{0,1\}\(TWB_\)\{0,1\}PORT="\{0,1\}\([0-9]*\)"\{0,1\}$/\3/p' "$CONF" | head -1; }

# choose_port: sets PORT. --port wins; otherwise the user picks a free port from a list (Enter = the first).
# Without a terminal, or with --yes: the port of an earlier install, else the first free one.
choose_port() {   # uses PORT_GIVEN, YES
  [ -n "${PORT_GIVEN:-}" ] && return 0
  local old opts=() p i a
  old="$(conf_port)"
  if [ -n "$old" ] && { ! port_used "$old" || port_is_lanepulse "$old"; }; then opts+=("$old"); fi
  for p in $(free_ports); do [ "$p" = "${old:-}" ] || opts+=("$p"); done
  if [ ${#opts[@]} -eq 0 ]; then
    for p in $(seq 8700 8999); do port_used "$p" || { opts+=("$p"); [ ${#opts[@]} -ge 5 ] && break; }; done
  fi
  [ ${#opts[@]} -gt 0 ] || stop "No free TCP port found between 8700 and 8999. Give one with --port N."
  if [ -n "${YES:-}" ] || ! [ -t 0 ]; then
    PORT="${opts[0]}"; ok "Web port: $PORT$([ "$PORT" = "${old:-}" ] && echo " (the one LanePulse used before)") - give --port N for another"
    return 0
  fi
  echo
  echo "  ${B}Choose the web port for LanePulse${N} (people open http://<this server>:PORT). These are free now:"
  i=1
  for p in "${opts[@]}"; do
    printf '     %2d) %s%s\n' "$i" "$p" "$([ "$p" = "${old:-}" ] && echo "   (used by LanePulse before)" || { [ "$i" = 1 ] && echo "   (recommended)"; })"
    i=$((i+1))
  done
  echo "     or type any other port number from 1024 to 65535."
  while :; do
    read -r -p "  Your choice [Enter = ${opts[0]}]: " a
    a="${a// /}"
    if [ -z "$a" ]; then PORT="${opts[0]}"; break; fi
    if [[ "$a" =~ ^[0-9]+$ ]] && [ "$a" -ge 1 ] && [ "$a" -le ${#opts[@]} ]; then PORT="${opts[$((a-1))]}"; break; fi
    if [[ "$a" =~ ^[0-9]+$ ]] && [ "$a" -ge 1024 ] && [ "$a" -le 65535 ]; then
      if port_used "$a" && ! port_is_lanepulse "$a"; then echo "  Port $a is used by another program; choose another."; continue; fi
      PORT="$a"; break
    fi
    echo "  Type a number from the list (1-${#opts[@]}) or a port from 1024 to 65535."
  done
  ok "Web port: $PORT"
}

check_place() {   # disk, mount options, port, start-up.  Uses DATA_ARG, WORK, PORT.
  [ -n "${WORK:-}" ] || WORK="$BASE/.unpack"
  # Program (about 12 GB per version, two are kept) and models (3 GB) go into BASE; unpacking needs about 25 GB in
  # WORK while it runs. An update needs less: the version already there stays until the next one.
  local need=45; [ -L "$BASE/current" ] && need=30
  local FB FW; FB="$(free_gb "$BASE")"; FW="$(free_gb "$WORK")"
  if same_fs "$BASE" "$WORK"; then
    if [ "$FB" -ge "$need" ]; then ok "Free space for the program and unpacking ($BASE): $FB GB"
    else bad "Free space in $(existing_dir "$BASE"): $FB GB; about $need GB is needed while installing."
         admin "Give at least 100 GB of free disk space for $BASE (or run with --work DIR on a larger disk)"; fi
  else
    if [ "$FB" -ge 20 ]; then ok "Free space for the program ($BASE): $FB GB"; else bad "Free space in $BASE: $FB GB; 20 GB is needed."; fi
    if [ "$FW" -ge 25 ]; then ok "Free space for unpacking ($WORK): $FW GB"; else bad "Free space in $WORK: $FW GB; 25 GB is needed while installing (use --work DIR)."; fi
  fi
  local opts; opts="$(findmnt -no OPTIONS --target "$(existing_dir "$BASE")" 2>/dev/null || true)"
  case ",$opts," in *,noexec,*) bad "The disk holding $BASE is mounted 'noexec': LanePulse's own Python could not run there."
                                admin "Allow programs on the disk holding $BASE (remove 'noexec'), or give a folder on another disk";; esac
  local data="${DATA_ARG:-$DEF_DATA}" FD
  FD="$(free_gb "$data")"
  if [ "$FD" -ge 500 ]; then ok "Free space for videos and results ($data): $FD GB"
  else warn "Free space for videos and results ($data): $FD GB. Plan 500 GB - 1 TB or more for real work (--data /bigdisk/lanepulse/data)."; fi

  if port_used "$PORT"; then
    if curl -fsS -m 2 "http://127.0.0.1:$PORT/api/health" >/dev/null 2>&1; then ok "Port $PORT: an earlier LanePulse is running there (it will be updated)"
    else bad "Port $PORT is already used by another program. install.sh lets you pick a free one (or give --port N)."; fi
  else ok "Port $PORT is free"; fi
  local free; free="$(free_ports | tr '\n' ' ')"
  [ -n "$free" ] && [ -z "${CHANGE:-}" ] && info "Free ports LanePulse can use: $free(install.sh lets you choose)"

  if [ "$MODE" = system ]; then
    ok "Start after reboot: a system service (systemd)"
    local fw=none
    if command -v firewall-cmd >/dev/null 2>&1 && firewall-cmd --state >/dev/null 2>&1; then fw=firewalld
    elif command -v ufw >/dev/null 2>&1 && ufw status 2>/dev/null | grep -q "Status: active"; then fw=ufw; fi
    [ "$fw" = none ] && info "Firewall: off (sudo lanepulse firewall turns it on with SSH and LanePulse allowed)" \
                     || ok "Firewall: $fw is on; the install opens port $PORT to your network"
    if command -v getenforce >/dev/null 2>&1; then
      local se; se="$(getenforce 2>/dev/null)"
      info "SELinux: $se (LanePulse's files in $BASE are labelled for it; SELinux stays $se)"
      if [ "$se" != Disabled ] && ! command -v semanage >/dev/null 2>&1; then
        warn "SELinux is on but 'semanage' is missing: the labels would not survive a full relabel."
        admin "Install the SELinux tools ($(offline_how policycoreutils-python-utils))"
      fi
    fi
  elif [ "$(loginctl show-user "$(id -un)" -p Linger --value 2>/dev/null)" = yes ]; then ok "Start after reboot: allowed (systemd linger is on)"
  elif loginctl enable-linger "$(id -un)" >/dev/null 2>&1 && [ "$(loginctl show-user "$(id -un)" -p Linger --value 2>/dev/null)" = yes ]; then ok "Start after reboot: allowed (linger turned on for you)"
  elif command -v crontab >/dev/null 2>&1; then ok "Start after reboot: through cron"
  else warn "LanePulse may not start by itself after the server reboots."
       admin "Let LanePulse start at boot for user $(id -un): sudo loginctl enable-linger $(id -un)"; fi
}

# ===================================================================================================
#  The LanePulse package in this folder
# ===================================================================================================
# find_package <want version or empty> <folder>...: sets NAME, VER, SRC (the whole file, or the pieces in order).
find_package() {
  local want="$1"; shift
  local d f found=() vers
  for d in "$@"; do
    [ -d "$d" ] || continue
    for f in "$d"/lanepulse-server-*-linux-x86_64.tar.gz "$d"/lanepulse-server-*-linux-x86_64.tar.gz.[0-9]*; do
      [ -e "$f" ] && found+=("$f")
    done
  done
  NAME=""; VER=""; SRC=(); PKG_DIR=""
  [ ${#found[@]} -gt 0 ] || return 1
  vers="$(printf '%s\n' "${found[@]##*/}" | sed -n 's/^lanepulse-server-\(.*\)-linux-x86_64\.tar\.gz.*/\1/p' | sort -uV)"
  if [ -n "$want" ]; then
    echo "$vers" | grep -qxF "$want" || stop "Version $want is not in this folder. Found: $(echo "$vers" | tr '\n' ' ')"
    VER="$want"
  else
    VER="$(echo "$vers" | tail -1)"
    [ "$(echo "$vers" | wc -l)" -gt 1 ] && info "Versions found here: $(echo "$vers" | tr '\n' ' ')- using the newest, $VER (--version picks another)."
  fi
  NAME="lanepulse-server-$VER-linux-x86_64.tar.gz"
  for d in "$@"; do
    if [ -f "$d/$NAME" ]; then SRC=("$d/$NAME"); PKG_DIR="$d"; ok "Found LanePulse $VER, the whole file: $d/$NAME"; return 0; fi
  done
  for d in "$@"; do
    if compgen -G "$d/$NAME.[0-9]*" >/dev/null; then
      mapfile -t SRC < <(printf '%s\n' "$d/$NAME".[0-9]* | sort -V); PKG_DIR="$d"
      ok "Found LanePulse $VER in ${#SRC[@]} pieces: $d/$NAME.*"
      local n=1 p num
      for p in "${SRC[@]}"; do
        num="${p##*.}"; [ "$((10#$num))" = "$n" ] || stop "Piece number $n of $NAME is missing (found .$num instead). Copy all the pieces into $d."
        n=$((n+1))
      done
      local expect=0 k
      for k in "${!PART_SHA[@]}"; do [[ "$k" == "$NAME".* ]] && expect=$((expect+1)); done
      if [ "$expect" -gt 0 ] && [ "${#SRC[@]}" -lt "$expect" ]; then
        missing_package_help "$d" "$VER"
        stop "Only ${#SRC[@]} of the $expect pieces of LanePulse $VER are in $d. Copy the missing pieces (listed above) into it."
      fi
      return 0
    fi
  done
  return 1
}

# How to install system packages on a server WITHOUT internet (one line, for the 'admin' list).
offline_how() {   # offline_how pkg...
  if [ "$FAMILY" = rhel ]; then
    echo "mount the Red Hat DVD/ISO and run: sudo dnf --disablerepo='*' --repofrompath=dvd1,/mnt/rhel-dvd/BaseOS --repofrompath=dvd2,/mnt/rhel-dvd/AppStream --nogpgcheck install $*  (guide, section 3)"
  else
    echo "from your local package mirror, or copy the package files onto the server and install them: $*"
  fi
}

# The package is not in the folder: say exactly which files to copy in.
missing_package_help() {   # missing_package_help <folder> [version]
  local dir="$1" ver="${2:-}" k n=0 name have=() miss=()
  [ -n "$ver" ] || ver="$(printf '%s\n' "${!WHOLE_SHA[@]}" | sed -n 's/^lanepulse-server-\(.*\)-linux-x86_64\.tar\.gz$/\1/p' | sort -V | tail -1)"
  name="lanepulse-server-$ver-linux-x86_64.tar.gz"
  for k in "${!PART_SHA[@]}"; do [[ "$k" == "$name".* ]] && n=$((n+1)); done
  echo
  echo "  ${B}This server has no internet, so the LanePulse package must be copied into $dir by hand.${N}"
  echo "  Copy EITHER the whole file:"
  echo "      $name   (about 10.6 GB)"
  if [ "$n" -gt 0 ]; then
    local i f
    for i in $(seq 1 "$n"); do f="$name.$(printf %03d "$i")"; if [ -f "$dir/$f" ]; then have+=("$f"); else miss+=("$f"); fi; done
    echo "  OR all $n pieces, as on the release page:"
    for f in "${have[@]}"; do echo "      $f   (already here)"; done
    for f in "${miss[@]}"; do echo "      $f   ${R}MISSING${N}"; done
  fi
  echo "  and the release's SHA256SUMS file next to them."
  echo "  On a computer with internet: https://github.com/liorongoi/traffic-analysis-workbench/releases/tag/v$ver"
  echo "  The complete offline package (LanePulse-L40S-offline-<version>) already holds the kit and these files together."
}

verify_package() {   # checks SRC; stops when damaged
  local p want bad_piece=0 got
  for p in "${SRC[@]}"; do
    want="${PART_SHA[$(basename "$p")]:-}"
    [ -n "$want" ] || continue
    [ -n "${VERIFIED[$(basename "$p")]:-}" ] && continue
    if [ "$(sha256sum "$p" | awk '{print $1}')" = "$want" ]; then ok "$(basename "$p") verified"
    else bad "$(basename "$p") is damaged (size $(stat -c %s "$p") bytes). Copy this piece again."; bad_piece=1; fi
  done
  [ "$bad_piece" = 0 ] || stop "Some pieces are damaged (see above). Copy those pieces again, then run this again."
  want="${WHOLE_SHA[$NAME]:-}"
  [ -z "$want" ] && [ -f "$PKG_DIR/SHA256SUMS" ] && want="$(awk -v n="$NAME" '$2==n || $2=="*"n {print $1}' "$PKG_DIR/SHA256SUMS" | head -1)"
  if [ -z "$want" ]; then
    warn "No fingerprint for $NAME (put the release's SHA256SUMS next to it), so the copy cannot be fully checked;
         the package's own file check still runs while installing."
    return 0
  fi
  echo "  Checking every byte of $NAME (a few minutes)..."
  got="$(cat "${SRC[@]}" | sha256sum | awk '{print $1}')"
  if [ "$got" = "$want" ]; then ok "Whole package verified (SHA-256 matches)"
  else stop "The package is damaged or incomplete (SHA-256 does not match). Copy it (or all its pieces) again, check that
         each has the same size as where you copied it from, then run this again."; fi
}

# ===================================================================================================
#  The NVIDIA driver (root, install.sh --install-driver)
# ===================================================================================================
# A server without internet: NVIDIA's .run installer, copied into the kit folder (or its drivers/ subfolder).
# It builds the kernel module on the server, so it needs gcc, make and the kernel-devel package of the running kernel
# (from the Red Hat installation DVD or the server's local package mirror). RPMs placed in drivers/ are installed first.
install_driver_offline() {   # install_driver_offline <file.run>
  local run="$1" kver; kver="$(uname -r)"
  step "Installing the NVIDIA driver from $(basename "$run") (offline; 5-10 minutes)"
  if compgen -G "$HERE/drivers/*.rpm" >/dev/null; then
    echo "  Installing the RPM packages in $HERE/drivers first..."
    dnf install -y --disablerepo='*' "$HERE"/drivers/*.rpm || rpm -Uvh --replacepkgs "$HERE"/drivers/*.rpm \
      || warn "Some RPM packages in drivers/ could not be installed (see above)."
  fi
  local missing=()
  command -v gcc >/dev/null 2>&1 || missing+=("gcc")
  command -v make >/dev/null 2>&1 || missing+=("make")
  [ -d "/lib/modules/$kver/build" ] || missing+=("kernel-devel-$kver")
  if [ ${#missing[@]} -gt 0 ]; then
    stop "The NVIDIA installer builds a kernel module and needs: ${missing[*]}.
         This server has no internet; get them offline (guide, section 3), either:
           - from the Red Hat DVD/ISO of the SAME release as this server:
               sudo mkdir -p /mnt/rhel-dvd && sudo mount -o loop,ro rhel-<release>-x86_64-dvd.iso /mnt/rhel-dvd
               sudo dnf --disablerepo='*' --repofrompath=dvd1,/mnt/rhel-dvd/BaseOS \
                    --repofrompath=dvd2,/mnt/rhel-dvd/AppStream --nogpgcheck install ${missing[*]} elfutils-libelf-devel
           - or copy their .rpm files into $HERE/drivers/ (install.sh installs them first) and run this again.
         kernel-devel must match the running kernel exactly ($kver). If the server was updated after it was installed
         from the DVD, take kernel-devel-$kver from the same place as that kernel update."
  fi
  if command -v mokutil >/dev/null 2>&1 && mokutil --sb-state 2>/dev/null | grep -qi enabled; then
    warn "Secure Boot is on: the module built here is not signed and will not load. Turn Secure Boot off in the BIOS,
         or sign it (NVIDIA installer options --module-signing-secret-key / --module-signing-public-key)."
  fi
  sh "$run" --silent --no-questions --ui=none --kernel-module-type=open --disable-nouveau \
    || stop "The NVIDIA installer failed; its own log is /var/log/nvidia-installer.log."
  # The .run installer has no service for persistence mode; add one.
  if command -v nvidia-persistenced >/dev/null 2>&1 && [ ! -f /etc/systemd/system/nvidia-persistenced.service ] \
     && [ ! -f /usr/lib/systemd/system/nvidia-persistenced.service ]; then
    cat > /etc/systemd/system/nvidia-persistenced.service <<UNIT
[Unit]
Description=NVIDIA Persistence Daemon (added by the LanePulse L40S kit)
Wants=syslog.target

[Service]
Type=forking
ExecStart=$(command -v nvidia-persistenced) --verbose
ExecStopPost=/bin/rm -rf /var/run/nvidia-persistenced

[Install]
WantedBy=multi-user.target
UNIT
    systemctl daemon-reload; systemctl enable nvidia-persistenced >/dev/null 2>&1 || true
  fi
  if command -v dracut >/dev/null 2>&1; then dracut -f >/dev/null 2>&1 || true; fi
  echo
  echo "${G}${B}The NVIDIA driver is installed.${N} Restart the server now:   sudo reboot"
  echo "Then:   cd $HERE && sudo bash install.sh"
  echo "Note: a driver from the .run installer must be installed again after each kernel update (the same command)."
  exit 0
}

install_driver() {   # offline only: NVIDIA's .run installer copied into the kit folder or drivers/
  local run
  run="$(ls -1 "$HERE"/NVIDIA-Linux-x86_64-*.run "$HERE"/drivers/NVIDIA-Linux-x86_64-*.run 2>/dev/null | sort -V | tail -1)"
  [ -n "$run" ] && install_driver_offline "$run"
  stop "No NVIDIA driver installer in $HERE/drivers/. This server has no internet, so it must be copied in:
         on a computer with internet, download the NVIDIA data-centre driver for Linux x86_64, $DRIVER_BRANCH branch
         ($NEED_DRIVER or newer), as the .run file: https://www.nvidia.com/Download/index.aspx (Data Center / Tesla,
         L-Series, NVIDIA L40S, Linux 64-bit). Copy NVIDIA-Linux-x86_64-580.<...>.run into $HERE/drivers/, then
         run this again. It also needs gcc, make and kernel-devel-$(uname -r) (the prerequisite check shows them)."
}

# ===================================================================================================
#  SELinux (Red Hat): labels for an install folder outside /opt (system service)
# ===================================================================================================
selinux_folder_label() {   # selinux_folder_label BASE
  command -v selinuxenabled >/dev/null 2>&1 && selinuxenabled || return 0
  local base="$1" re
  re="$base/(lanepulse-[0-9][^/]*|current|previous|run-server\.sh|system\.sh|user-service\.sh|uninstall-server\.sh)(/.*)?"
  if command -v semanage >/dev/null 2>&1; then
    semanage fcontext -a -t usr_t "$re" 2>/dev/null || semanage fcontext -m -t usr_t "$re"
    # LanePulse's own, more specific rules (Python bin_t, logs var_log_t) are added again so they win over the one above.
    semanage fcontext -a -t bin_t "$base/lanepulse-[^/]+/python/bin(/.*)?" 2>/dev/null || semanage fcontext -m -t bin_t "$base/lanepulse-[^/]+/python/bin(/.*)?"
    semanage fcontext -a -t var_log_t "$base/logs(/.*)?" 2>/dev/null || semanage fcontext -m -t var_log_t "$base/logs(/.*)?"
    restorecon -RF "$base"
    ok "SELinux: $base labelled for the LanePulse service (kept across relabels)"
  else
    local d
    for d in "$base"/lanepulse-[0-9]*; do [ -d "$d" ] && chcon -R -t usr_t "$d"; done
    for d in current previous; do [ -L "$base/$d" ] && chcon -h -t usr_t "$base/$d"; done
    for d in "$base"/lanepulse-[0-9]*/python/bin; do [ -d "$d" ] && chcon -R -t bin_t "$d"; done
    [ -d "$base/logs" ] && chcon -R -t var_log_t "$base/logs"
    warn "SELinux: $base labelled, but 'semanage' is missing, so a full relabel would undo it.
         Install policycoreutils-python-utils offline (guide, section 3) and run install.sh again."
  fi
}

selinux_folder_unlabel() {   # selinux_folder_unlabel BASE
  command -v selinuxenabled >/dev/null 2>&1 && selinuxenabled || return 0
  command -v semanage >/dev/null 2>&1 || return 0
  local base="$1"
  semanage fcontext -d "$base/(lanepulse-[0-9][^/]*|current|previous|run-server\.sh|system\.sh|user-service\.sh|uninstall-server\.sh)(/.*)?" 2>/dev/null || true
  semanage fcontext -d "$base/lanepulse-[^/]+/python/bin(/.*)?" 2>/dev/null || true
  semanage fcontext -d "$base/logs(/.*)?" 2>/dev/null || true
}

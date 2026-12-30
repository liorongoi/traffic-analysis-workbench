#!/bin/bash
# =====================================================================================================
#  LanePulse server: prerequisite check, for a Linux server with an NVIDIA L40S GPU
# =====================================================================================================
#  Checks everything install.sh needs, and changes nothing. Run it from the kit folder, the way you will install:
#
#      cd /data/lanepulse
#      sudo bash check-prerequisites.sh     before a system-service install (sudo bash install.sh)
#      bash check-prerequisites.sh          before an install as yourself (bash install.sh)
#
#  It checks: the processor, operating system, memory, CPU cores, shared memory and open-files limit; the NVIDIA
#  L40S, its driver (580.65.06 or newer), persistence and compute mode, temperature, power limit and PCIe link;
#  the install folder, free disk space, the network port, start after reboot, the firewall; and the LanePulse
#  package in the folder (complete and undamaged).
#
#  At the end it says READY, READY WITH WARNINGS or NOT READY, lists what to ask the server's administrator,
#  and writes the whole report to prerequisites-report.txt in this folder, to send to whoever helps you.
#
#  Options:
#      --prefix DIR     check for an install somewhere else than this folder
#      --port N         the web port to check (default 8765)
#      --data DIR       where missions and results will go, to check its free space
#      --version X.Y.Z  the package version to check, when the folder holds more than one
#      --quick          skip checking every byte of the package (saves a few minutes)
#  Exit code: 0 ready, 1 ready with warnings, 2 not ready.
# =====================================================================================================
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -f "$HERE/lib/lanepulse-l40s.sh" ] || { echo "lib/lanepulse-l40s.sh is missing: copy the whole kit folder."; exit 2; }
# shellcheck source=lib/lanepulse-l40s.sh
. "$HERE/lib/lanepulse-l40s.sh"

PORT=8765; PREFIX=""; DATA_ARG=""; WANT_VER=""; QUICK=""; WORK=""
while [ $# -gt 0 ]; do
  case "$1" in
    --prefix) PREFIX="${2:-}"; shift 2;;
    --port) PORT="${2:-}"; shift 2;;
    --data) DATA_ARG="${2:-}"; shift 2;;
    --version) WANT_VER="${2:-}"; shift 2;;
    --quick) QUICK=1; shift;;
    -h|--help) sed -n 2,27p "$0" | sed 's/^#  \{0,1\}//'; exit 0;;
    *) echo "Unknown option: $1   (bash check-prerequisites.sh --help lists the options)"; exit 2;;
  esac
done
[[ "$PORT" =~ ^[0-9]+$ ]] || { echo "--port must be a number"; exit 2; }
[ -z "$PREFIX" ] || [[ "$PREFIX" = /* ]] || PREFIX="$(pwd)/$PREFIX"

REPORT="$HERE/prerequisites-report.txt"
{ : > "$REPORT"; } 2>/dev/null || REPORT="$HOME/lanepulse-prerequisites-report.txt"
: > "$REPORT"
kit_init install.log
# This run's output also goes into the report.
exec > >(tee "$REPORT") 2>&1
echo "LanePulse L40S kit $KIT_VERSION: prerequisite check, $(date '+%Y-%m-%d %H:%M'), on $(hostname), as $(id -un)"
echo "${B}Checking this server for LanePulse on the NVIDIA L40S${N}  ($([ "$MODE" = system ] && echo "for a system-service install" || echo "for an install as user $(id -un)"), into $BASE)"
echo "Nothing is installed or changed. No internet is needed: the kit uses only the files in this folder."

step "1/5  The server"
check_system
step "2/5  The NVIDIA L40S and its driver"
CHANGE=""
check_gpu
step "3/5  The install folder, disk, port and start-up"
check_folder
check_place
step "4/5  The LanePulse package"
DIRS=("$HERE"); [ "$(pwd)" != "$HERE" ] && DIRS+=("$(pwd)")
if find_package "$WANT_VER" "${DIRS[@]}"; then
  echo "        $(du -cb "${SRC[@]}" | tail -1 | awk '{printf "%.1f GB", $1/1073741824}')"
  step "5/5  Is the package complete and undamaged?"
  if [ -n "$QUICK" ]; then info "Skipped (--quick)."
  else
    # verify_package stops at the first damage; run it in a subshell so the report still ends properly.
    ( verify_package ) || bad "The package is damaged or incomplete (see above): copy it again."
  fi
else
  bad "No LanePulse server package in $HERE yet."
  missing_package_help "$HERE" "$WANT_VER"
  admin "Copy the LanePulse package files listed above into $HERE (this server has no internet)"
fi

echo
if [ "$PROBLEMS" -gt 0 ]; then RESULT="${R}${B}NOT READY${N}: $PROBLEMS problem(s), $WARNINGS warning(s)."; CODE=2
elif [ "$WARNINGS" -gt 0 ]; then RESULT="${Y}${B}READY WITH WARNINGS${N}: $WARNINGS warning(s); LanePulse can be installed."; CODE=1
else RESULT="${G}${B}READY${N}: LanePulse can be installed."; CODE=0; fi
echo "$RESULT"
print_admin
if [ "$CODE" -lt 2 ]; then
  echo; echo "Next:  cd $HERE && $([ "$MODE" = system ] && echo "sudo ")bash install.sh"
fi
echo; echo "This report was saved to $REPORT"
exit "$CODE"

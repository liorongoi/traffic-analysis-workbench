#!/bin/bash
# =====================================================================================================
#  LanePulse server: uninstall (L40S kit)
# =====================================================================================================
#  Run it from the kit folder, the same way you installed:
#
#      cd /data/lanepulse
#      sudo bash uninstall.sh        a system-service install (sudo bash install.sh)
#      bash uninstall.sh             an install as yourself (bash install.sh)
#
#  By default it removes the PROGRAM only: it stops LanePulse, removes its service, the lanepulse command, the
#  firewall rule it opened, its program files and logs. Your missions and results (data), backups and trained
#  models are KEPT, so installing again (bash install.sh) picks them up as they were.
#  This kit (install.sh, check-prerequisites.sh, uninstall.sh, lib/, the guide) and the LanePulse package files
#  in the folder are never removed. The NVIDIA driver is not touched.
#
#  Options:
#      --dry-run        only show what would be removed and kept
#      --purge          ALSO delete the data (missions, results, evidence), the trained models and the backups.
#                       It cannot be undone; you are asked to type DELETE.
#      --keep-backups   with --purge: delete data and models but keep the backups
#      --backup         take one more backup before removing anything (into the backups folder)
#      --prefix DIR     the install is somewhere else than this folder
#      --yes            do not ask (with --purge you must still type DELETE, unless --yes-delete-data is given too)
#      -h, --help       this text
#  Everything shown is also written to uninstall.log in this folder.
# =====================================================================================================
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -f "$HERE/lib/lanepulse-l40s.sh" ] || { echo "lib/lanepulse-l40s.sh is missing: copy the whole kit folder."; exit 2; }
# shellcheck source=lib/lanepulse-l40s.sh
. "$HERE/lib/lanepulse-l40s.sh"

PREFIX=""; DRY=""; PURGE=""; KEEP_BACKUPS=""; BACKUP=""; YES=""; YES_DELETE=""
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1; shift;;
    --purge) PURGE=1; shift;;
    --keep-backups) KEEP_BACKUPS=1; shift;;
    --backup) BACKUP=1; shift;;
    --prefix) PREFIX="${2:-}"; shift 2;;
    --yes|-y) YES=1; shift;;
    --yes-delete-data) YES_DELETE=1; shift;;
    -h|--help) sed -n 2,27p "$0" | sed 's/^#  \{0,1\}//'; exit 0;;
    *) echo "Unknown option: $1   (bash uninstall.sh --help lists the options)"; exit 2;;
  esac
done
[ -z "$PREFIX" ] || [[ "$PREFIX" = /* ]] || PREFIX="$(pwd)/$PREFIX"

kit_init uninstall.log
echo; echo "======== $(date '+%Y-%m-%d %H:%M:%S')  LanePulse L40S kit $KIT_VERSION: uninstall, from $HERE, as $(id -un)"

# ---------------------------------------------------------------------------------------------------
# Which install?
# ---------------------------------------------------------------------------------------------------
KEPT="$BASE/.lanepulse-kept"
if [ ! -f "$CONF" ] && [ -f "$KEPT" ] && [ -n "$PURGE" ]; then
  # The program was removed earlier; only the kept data is left to delete.
  # shellcheck disable=SC1090
  . "$KEPT"
  echo "  The LanePulse program is already removed. Kept from it:"
  for t in "$DATA" "$MODELS" "$BACKUPS"; do [ -e "$t" ] && echo "    - $t ($(du -sh "$t" 2>/dev/null | cut -f1))"; done
  [ -n "$DRY" ] && { echo "Dry run: nothing was changed."; exit 0; }
  if [ -z "$YES_DELETE" ]; then
    [ -t 0 ] || stop "--purge deletes data: run it in a terminal, or add --yes-delete-data."
    read -r -p "Delete these for good? Type DELETE to go on: " a
    [ "$a" = DELETE ] || stop "Not deleted: you did not type DELETE. Nothing was changed."
  fi
  for t in "$DATA" "$MODELS"; do
    case "${t%/}" in ""|/|/usr*|/etc*|/bin|/sbin|/lib*|/var|/home|/root|/opt|/srv|/data|"$HOME"|"$BASE") warn "Not deleted, to be safe: $t"; continue;; esac
    case "$HERE/" in "${t%/}"/*) warn "Not deleted, to be safe: $t"; continue;; esac
    [ -e "$t" ] && rm -rf "$t" && ok "Deleted $t"
  done
  if [ -z "$KEEP_BACKUPS" ] && [ -e "$BACKUPS" ]; then
    case "${BACKUPS%/}" in ""|/|/usr*|/etc*|/bin|/sbin|/lib*|/var|/home|/root|/opt|/srv|/data|"$HOME"|"$BASE") warn "Not deleted, to be safe: $BACKUPS";;
      *) case "$HERE/" in "${BACKUPS%/}"/*) warn "Not deleted, to be safe: $BACKUPS";; *) rm -rf "$BACKUPS" && ok "Deleted $BACKUPS";; esac;; esac
  fi
  [ "$MODE" = system ] && id lanepulse >/dev/null 2>&1 && { userdel lanepulse 2>/dev/null && ok "Service account 'lanepulse' removed"; }
  rm -f "$KEPT"
  echo; echo "${G}${B}The kept LanePulse data is deleted.${N}"; exit 0
fi
if [ ! -f "$CONF" ]; then
  if [ "$MODE" = system ] && [ -f "$BASE/lanepulse.conf" ]; then
    stop "LanePulse in $BASE was installed without sudo. Uninstall it the same way, as its owner:  bash uninstall.sh"
  elif [ "$MODE" = user ] && [ -f /etc/lanepulse/lanepulse.conf ]; then
    stop "LanePulse here is a system service. Uninstall it with sudo:  sudo bash uninstall.sh"
  fi
  stop "No LanePulse install found ($CONF does not exist). Nothing was changed."
fi
DATA=""; BACKUPS=""; MODELS=""; PORT=""; ALLOW=""; SERVICE=""
CONF_MODE=""; CONF_BASE=""
CONF_MODE="$(sed -n 's/^MODE="\{0,1\}\([^"]*\)"\{0,1\}$/\1/p' "$CONF" | head -1)"
CONF_BASE="$(sed -n 's/^BASE="\{0,1\}\([^"]*\)"\{0,1\}$/\1/p' "$CONF" | head -1)"
# shellcheck disable=SC1090
. "$CONF"
BASE="${CONF_BASE:-$BASE}"; BASE="${BASE%/}"
[ "${CONF_MODE:-$MODE}" = "$MODE" ] || stop "The install in $BASE is a '$CONF_MODE' install; run uninstall.sh $([ "$CONF_MODE" = system ] && echo "with sudo" || echo "without sudo, as its owner")."
case "$BASE" in ""|/|/usr|/usr/*|/etc|/bin|/sbin|/lib*|/var|/home|/root) stop "Refusing: the install folder in $CONF is '$BASE'.";; esac
if [ "$MODE" = system ] && [ "$BASE" = /opt/lanepulse ] && [ "$HERE" != /opt/lanepulse ]; then
  info "This server's LanePulse was installed in /opt/lanepulse (not by this kit); removing it from there."
fi

size() { [ -e "$1" ] && du -sh "$1" 2>/dev/null | cut -f1 || echo "-"; }
VERSIONS=(); for d in "$BASE"/lanepulse-[0-9]*; do [ -d "$d" ] && VERSIONS+=("$d"); done
step "What happens"
echo "  LanePulse $( [ -L "$BASE/current" ] && basename "$(readlink -f "$BASE/current")" | sed 's/^lanepulse-//' ), installed in $BASE ($([ "$MODE" = system ] && echo "system service" || echo "for user $(id -un)"))"
echo
echo "  ${B}Removed:${N}"
echo "    - the running LanePulse and its start at boot ($([ "$MODE" = system ] && echo "systemd service lanepulse.service" || echo "${SERVICE:-none}"))"
echo "    - the lanepulse command$([ "$MODE" = system ] && echo ", the firewall rule for port ${PORT:-8765}, the SELinux labels")"
for d in "${VERSIONS[@]}"; do echo "    - program: $d ($(size "$d"))"; done
echo "    - logs: $BASE/logs ($(size "$BASE/logs")), settings: $CONF"
if [ -n "$PURGE" ]; then
  echo "    - ${R}${B}DATA: $DATA ($(size "$DATA")): all missions, results and evidence${N}"
  echo "    - ${R}${B}MODELS: $MODELS ($(size "$MODELS")): including detectors you trained${N}"
  [ -z "$KEEP_BACKUPS" ] && echo "    - ${R}${B}BACKUPS: $BACKUPS ($(size "$BACKUPS"))${N}"
  [ "$MODE" = system ] && echo "    - the 'lanepulse' service account"
fi
echo
echo "  ${B}Kept:${N}"
if [ -z "$PURGE" ]; then
  echo "    - data (missions, results): $DATA ($(size "$DATA"))"
  echo "    - models: $MODELS ($(size "$MODELS"))"
fi
[ -z "$PURGE" ] || [ -n "$KEEP_BACKUPS" ] && echo "    - backups: $BACKUPS ($(size "$BACKUPS"))"
echo "    - this kit and the LanePulse package files in $HERE"
echo "    - the NVIDIA driver"
[ -z "$PURGE" ] && echo "  Installing again (bash install.sh) picks the kept data and models up as they were."

if [ -n "$DRY" ]; then echo; echo "Dry run: nothing was changed."; exit 0; fi

# Safety: never delete a data folder that is the install folder itself, holds this kit, or is a system folder.
safe_to_delete() {
  local p="${1%/}"
  [ -n "$p" ] || return 1
  case "$p" in /|/usr|/usr/*|/etc|/etc/*|/bin|/sbin|/lib*|/var|/home|/root|/opt|/srv|/data|"$HOME") return 1;; esac
  [ "$p" = "$BASE" ] && return 1
  case "$HERE/" in "$p"/*) return 1;; esac
  return 0
}

echo
if [ -n "$PURGE" ]; then
  if [ -z "$YES_DELETE" ]; then
    [ -t 0 ] || stop "--purge deletes data: run it in a terminal, or add --yes-delete-data."
    read -r -p "This deletes your missions, results and models for good. Type DELETE to go on: " a
    [ "$a" = DELETE ] || stop "Not removed: you did not type DELETE. Nothing was changed."
  fi
elif [ -z "$YES" ]; then
  if [ -t 0 ]; then
    read -r -p "Remove the LanePulse program? Your data is kept. Type yes to go on: " a
    [ "$a" = yes ] || stop "Not removed. Nothing was changed."
  else stop "Run in a terminal to confirm, or add --yes."; fi
fi

PY="$BASE/current/python/bin/python3"
if [ -n "$BACKUP" ] && [ -x "$PY" ] && [ -f "$DATA/control.db" ]; then
  step "A last backup"
  mkdir -p "$BACKUPS"
  as_svc "$PY" -c 'import sys; from trafficwb.admin import main; sys.exit(main(sys.argv[1:]))' backup --data "$DATA" --to "$BACKUPS" \
    || stop "The backup failed; nothing was removed."
  ok "Backed up into $BACKUPS"
  if [ -n "$PURGE" ] && [ -z "$KEEP_BACKUPS" ]; then KEEP_BACKUPS=1; info "--backup with --purge: the backups are kept."; fi
fi

step "Stopping LanePulse and removing its service"
if [ "$MODE" = system ]; then
  systemctl disable --now lanepulse.service >/dev/null 2>&1 || true
  rm -f /etc/systemd/system/lanepulse.service /etc/logrotate.d/lanepulse
  systemctl daemon-reload 2>/dev/null || true
  ok "Service stopped and removed"
  [ "$(readlink /usr/bin/lanepulse 2>/dev/null)" = /usr/local/bin/lanepulse ] && rm -f /usr/bin/lanepulse
  rm -f /usr/local/bin/lanepulse
  ok "lanepulse command removed"
  if [ -f "$BASE/system.sh" ]; then
    # shellcheck source=/dev/null
    . "$BASE/system.sh"
    if [ -n "${PORT:-}" ]; then fw_close "${ALLOW:-any}" "$PORT"; ok "Firewall rule for port $PORT removed (if there was one)"; fi
    selinux_unlabel "$BASE"
  fi
  selinux_folder_unlabel "$BASE"
else
  if [ -f "$BASE/user-service.sh" ]; then
    # shellcheck source=/dev/null
    . "$BASE/user-service.sh"
    user_service_remove "$BASE"
  elif [ -f "$BASE/logs/server.pid" ]; then
    kill "$(cat "$BASE/logs/server.pid")" 2>/dev/null || true
  fi
  ok "LanePulse stopped; it no longer starts at boot"
  if [ "$(sed -n 's/^CONF=//p' "$LP" 2>/dev/null | tr -d '"')" = "$CONF" ]; then rm -f "$LP"; ok "lanepulse command removed"; fi
  for rc in "$HOME/.bashrc" "$HOME/.profile"; do
    if grep -qs '^# LanePulse: the lanepulse command$' "$rc"; then
      # The two lines install-server.sh added (the comment and the PATH line after it).
      sed -i '/^# LanePulse: the lanepulse command$/{N;d}' "$rc"
    fi
  done
fi
if curl -fsS -m 2 "http://127.0.0.1:${PORT:-8765}/api/health" >/dev/null 2>&1; then
  warn "Something still answers on port ${PORT:-8765}; it may be another LanePulse."
fi

step "Removing the program"
for d in "${VERSIONS[@]}"; do rm -rf "$d"; done
rm -rf "$BASE/current" "$BASE/previous" "$BASE/logs" "$BASE/stopped" "$BASE/.unpack"
rm -f "$BASE/run-server.sh" "$BASE/user-service.sh" "$BASE/system.sh" "$BASE/uninstall-server.sh"
if [ "$MODE" = system ]; then rm -rf /etc/lanepulse; else rm -f "$BASE/lanepulse.conf"; fi
ok "Program files, logs and settings removed from $BASE"
# Where the kept data is, for a later 'uninstall.sh --purge' and for the next install.
[ -z "$PURGE" ] && printf 'DATA="%s"\nBACKUPS="%s"\nMODELS="%s"\n' "$DATA" "$BACKUPS" "$MODELS" > "$KEPT"

if [ -n "$PURGE" ]; then
  rm -f "$KEPT"
  step "Deleting data and models"
  TARGETS=("$DATA" "$MODELS"); [ -z "$KEEP_BACKUPS" ] && TARGETS+=("$BACKUPS")
  [ -n "$KEEP_BACKUPS" ] && [ -z "$BACKUP" ] && info "Backups kept in $BACKUPS"
  for t in "${TARGETS[@]}"; do
    [ -n "$t" ] && [ -e "$t" ] || continue
    if safe_to_delete "$t"; then rm -rf "$t" && ok "Deleted $t"
    else warn "Not deleted, to be safe: $t (it is a system folder, the install folder, or holds this kit). Delete it yourself."; fi
  done
  # The trained models from 'lanepulse train' live next to the models folder.
  if [ -d "$(dirname "$MODELS")/trained" ] && safe_to_delete "$(dirname "$MODELS")/trained"; then rm -rf "$(dirname "$MODELS")/trained"; ok "Deleted $(dirname "$MODELS")/trained"; fi
  if [ "$MODE" = system ] && id lanepulse >/dev/null 2>&1; then
    userdel lanepulse 2>/dev/null && ok "Service account 'lanepulse' removed" || warn "Could not remove the 'lanepulse' account."
  fi
fi

echo
echo "${G}${B}LanePulse is removed.${N}"
if [ -z "$PURGE" ]; then
  echo "  Kept: data in $DATA, models in $MODELS, backups in $BACKUPS."
  echo "  To install again with them:  cd $HERE && $([ "$MODE" = system ] && echo "sudo ")bash install.sh"
  echo "  To delete them too, later:   $([ "$MODE" = system ] && echo "sudo ")bash uninstall.sh --purge"
fi
echo "  The NVIDIA driver and GPU persistence mode are unchanged."
echo "  (the full record is in $LOG)"

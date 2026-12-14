#!/bin/bash
# control.sh start|stop|restart|status|daemon|autostart-install|autostart-remove
# Runs the local control page (control_server.py, http://localhost:8765) detached.
#   start / stop / restart / status   the server process (pid in Training/.control_server.pid)
#   daemon               watchdog in the foreground: starts the server and restarts it if
#                        it ends (used by the Windows logon script; the open wsl.exe session
#                        also keeps WSL alive when no data run is active)
#   autostart-install    crontab @reboot entry (WSL start) + Windows Startup script
#                        darkhorse_control.vbs that runs "control.sh daemon" at logon
#   autostart-remove     removes both
# Environment: PORT (default 8765), RUN_DIR (the data run the page shows; default: the folder named in
# Training/data_run_dir, else /mnt/c/TrainingData/vrun)
T=/home/leaguerobin/DarkHorse/Training
PORT=${PORT:-8765}
[ -n "${RUN_DIR:-}" ] || { [ -s "$T/data_run_dir" ] && RUN_DIR=$(head -1 "$T/data_run_dir"); }
RUN_DIR=${RUN_DIR:-/mnt/c/TrainingData/vrun}
PIDF=$T/.control_server.pid
LOG=$T/control_server.log
SELF=$(readlink -f "$0")

alive() { [ -s "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null && grep -q control_server "/proc/$(cat "$PIDF")/cmdline" 2>/dev/null; }
start() {
  alive && { echo "running (pid $(cat "$PIDF")) on http://localhost:$PORT"; return; }
  cd /home/leaguerobin/DarkHorse || exit 1
  setsid nohup python3 "$T/scripts/control_server.py" --port "$PORT" --run-dir "$RUN_DIR" >> "$LOG" 2>&1 < /dev/null &
  echo $! > "$PIDF"
  sleep 1
  alive && echo "started (pid $(cat "$PIDF")) on http://localhost:$PORT" || { echo "failed, see $LOG"; tail -3 "$LOG"; }
}
stop() {
  alive && kill "$(cat "$PIDF")" && echo "stopped (running jobs keep running)"
  rm -f "$PIDF"
}
startup_file() {
  local appdata
  appdata=$("$(command -v cmd.exe || echo /mnt/c/Windows/System32/cmd.exe)" /c 'echo %APPDATA%' 2>/dev/null | tr -d '\r')
  wslpath "$appdata\\Microsoft\\Windows\\Start Menu\\Programs\\Startup\\darkhorse_control.vbs"
}

case "$1" in
start) start ;;
stop) stop ;;
restart) stop; sleep 1; start ;;
status) alive && echo "running (pid $(cat "$PIDF")) on http://localhost:$PORT" || echo "not running" ;;
daemon)
  start
  while true; do sleep 30; alive || { echo "$(date '+%F %T') server gone, restarting" >> "$LOG"; start >> "$LOG"; }; done
  ;;
autostart-install)
  ENTRY="@reboot PORT=$PORT $SELF start >> $LOG 2>&1"     # the run folder comes from Training/data_run_dir
  ( crontab -l 2>/dev/null | grep -v "control.sh"; echo "$ENTRY" ) | crontab -
  WINF=$(startup_file)
  printf 'Set sh = CreateObject("WScript.Shell")\r\nsh.Run "wsl.exe -d %s -u %s -- bash -lc ""%s daemon""", 0, False\r\n' \
    "${WSL_DISTRO_NAME:-Ubuntu}" "$(id -un)" "$SELF" > "$WINF"
  echo "autostart installed:"
  echo "  WSL start:      crontab @reboot entry (crontab -l)"
  echo "  Windows logon:  $WINF"
  ;;
autostart-remove)
  crontab -l 2>/dev/null | grep -v "control.sh" | crontab -
  rm -f "$(startup_file)"
  echo "autostart removed"
  ;;
*) sed -n 2,13p "$0"; exit 1 ;;
esac

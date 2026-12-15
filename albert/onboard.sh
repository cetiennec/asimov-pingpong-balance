#!/bin/bash
# Run an albert/ script ON Albert's Pi from the Mac: syncs the code, runs it interactively over ssh (prompts work; a dropped
# ssh session ends it like Ctrl+C: arm home, stand() -> balance()), then copies the run's logs back to logs/onboard/.
#   albert/onboard.sh albert.run_policy --supported --gantry --duration 60 --log logs/P5.csv
#   albert/onboard.sh albert.status --mode udp
# Needs: ssh key login as albert@albert.local, Edge's udp-state-host = 127.0.0.1 (the Pi itself). The Mac can still watch:
#   python -m albert.status --mode livekit
set -e
cd "$(dirname "$0")/.."
PI=${ALBERT_PI:-albert@albert.local}
DIR=asimov-pingpong-balance
# calibrations: newer wins (pulled first, -u), so one made on either side is kept; code: this checkout's version always (the Pi may
# hold another branch's newer files, and a mix breaks); never the Pi's logs
rsync -azu -e "ssh -o BatchMode=yes" "$PI:$DIR/albert/*.json" albert/ 2>/dev/null || true
rsync -az --checksum -e "ssh -o BatchMode=yes" --exclude "__pycache__" --exclude "logs" albert asimov_pp "$PI:$DIR/"
rsync -az -e "ssh -o BatchMode=yes" --exclude "*.pt.tmp" --exclude "last.pt" $(ls -d outputs/albert_v3_final outputs/albert_v4 outputs/albert_v2A outputs/albert_bounce_v2 outputs/albert_bounce_v9 2>/dev/null) "$PI:$DIR/outputs/" 2>/dev/null || true
SO=rust/ball_detect/target/aarch64-unknown-linux-gnu/release/libball_detect.so  # the Rust detector (--rust-detector), built by
if [ -f $SO ]; then                                                             # rust/ball_detect/build_pi.sh
  ssh -o BatchMode=yes "$PI" "mkdir -p $DIR/rust/ball_detect/target/release" && rsync -az -e "ssh -o BatchMode=yes" $SO "$PI:$DIR/rust/ball_detect/target/release/"
fi
MOD=$1; shift
ssh -t "$PI" "cd $DIR && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -u -m $MOD $*" || true
mkdir -p logs/onboard
rsync -az -e "ssh -o BatchMode=yes" "$PI:$DIR/logs/" logs/onboard/ && echo "logs copied to logs/onboard/"
if [ "$MOD" = "albert.run_policy" ]; then  # the camera dataset (face blur over every run: minutes) only when asked
  if [ "${ALBERT_EXPORT:-0}" = "1" ]; then
    .venv/bin/python -c "from tools.export_lerobot import export_after_run; export_after_run()" || true
  else
    echo "camera dataset not rebuilt (later, on any Mac: .venv/bin/python -c 'from tools.export_lerobot import export_after_run; export_after_run()')"
  fi
fi
rsync -azu -e "ssh -o BatchMode=yes" "$PI:$DIR/albert/*.json" albert/ 2>/dev/null && echo "calibrations synced back (newer wins)"

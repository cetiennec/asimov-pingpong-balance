#!/bin/bash
# Cross-build libball_detect.so for Albert's Pi 5 (aarch64, glibc >= 2.36) on the Mac: the Pi has no Rust toolchain.
# Needs `rustup target add aarch64-unknown-linux-gnu` and zig as the linker (pip install ziglang, in any venv: ZIG_PY=that python).
# albert/onboard.sh copies the result to the Pi's rust/ball_detect/target/release/ (where albert/ball_detect_rs.py loads it).
set -e
cd "$(dirname "$0")"
ZIG_PY=${ZIG_PY:-python3}
W=$(mktemp -d)/zigcc
cat > "$W" <<EOW
#!/bin/bash
args=(); for x in "\$@"; do case "\$x" in --target=*|-Wl,--fix-cortex-a53-843419) ;; *) args+=("\$x");; esac; done
exec "$ZIG_PY" -m ziglang cc -target aarch64-linux-gnu.2.36 "\${args[@]}"
EOW
chmod +x "$W"
CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER="$W" cargo build --release --target aarch64-unknown-linux-gnu
ls -l target/aarch64-unknown-linux-gnu/release/libball_detect.so

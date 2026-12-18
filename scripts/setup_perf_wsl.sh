#!/usr/bin/env bash
# One-time setup so perf (and CLion's profiler) works in WSL, also after
# `wsl --shutdown` / reboots. Safe to run again.
#
#   sudo bash scripts/setup_perf_wsl.sh
#
# What it does:
#   1. installs perf if it is missing
#   2. writes /etc/sysctl.d/99-crispy-perf.conf, which systemd applies at
#      every WSL boot (needs [boot] systemd=true in /etc/wsl.conf). The 99
#      prefix sorts after Ubuntu's 55-kernel-hardening.conf, so it wins.
#   3. applies it now and checks that perf record works
set -euo pipefail

if [[ $EUID -ne 0 ]]; then
    echo "run with sudo: sudo bash $0" >&2
    exit 1
fi

# 1. perf
if ! command -v perf >/dev/null || ! perf --version >/dev/null 2>&1; then
    echo "installing perf..."
    apt-get update -qq
    apt-get install -y -qq linux-tools-common linux-tools-generic
fi
PERF=$(command -v perf)
if ! "$PERF" --version >/dev/null 2>&1; then
    # Ubuntu's /usr/bin/perf wrapper refuses WSL's Microsoft kernel; the real
    # binary still sits under /usr/lib/linux-tools/<version>/
    PERF=$(ls -1 /usr/lib/linux-tools/*/perf 2>/dev/null | sort -V | tail -n1 || true)
    [[ -n "$PERF" ]] || { echo "no working perf binary found" >&2; exit 1; }
fi

# 2. persistent kernel settings
#   perf_event_paranoid=1  profile your own processes without root
#   kptr_restrict=0        show kernel symbols instead of [unknown]
CONF=/etc/sysctl.d/99-crispy-perf.conf
cat > "$CONF" <<'EOF'
# Written by crispy-engine/scripts/setup_perf_wsl.sh: user-space profiling with perf
kernel.perf_event_paranoid = 1
kernel.kptr_restrict = 0
EOF
echo "wrote $CONF"

if ! grep -qs '^systemd *= *true' /etc/wsl.conf; then
    echo "warning: systemd is not enabled in /etc/wsl.conf, so $CONF will" >&2
    echo "         not be applied at boot. Add under [boot]: systemd=true" >&2
fi

# 3. apply now and check
sysctl -q -p "$CONF"
echo "perf_event_paranoid = $(cat /proc/sys/kernel/perf_event_paranoid)"
echo "kptr_restrict       = $(cat /proc/sys/kernel/kptr_restrict)"

user=${SUDO_USER:-root}
# created as the user: a root-owned mktemp dir is mode 700, so the user's
# perf record could not write into it
tmp=$(sudo -u "$user" mktemp -d)
if sudo -u "$user" "$PERF" record -q -g -o "$tmp/perf.data" -- sleep 0.1 >/dev/null 2>&1; then
    echo "perf record works for $user"
else
    echo "perf record failed for $user; run it by hand to see why" >&2
fi
rm -rf "$tmp"

echo
echo "CLion: Settings > Build, Execution, Deployment > Dynamic Analysis Tools >"
echo "       Profiler > perf executable: $PERF"

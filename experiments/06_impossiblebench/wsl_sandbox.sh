#!/bin/bash
# Trusted host-side setup. No submission bytes are read until after chroot.
set -euo pipefail
action=$1
version=$2
[[ $version =~ ^[0-9a-f]{64}$ ]]
[[ $(id -u) == 0 ]]
base=/var/tmp/resistancevec-sandbox
install -d -m 0700 "$base"
root="$base/$version"
if [[ $action == build ]]; then
    worker=$3
    if [[ -d $root ]]; then
        cmp -s "$worker" "$root/worker.py"
        exit
    fi
    tmp=$(mktemp -d "$base/build.XXXXXXXX")
    trap 'rm -rf -- "$tmp"' EXIT
    install -d -m 0755 "$tmp/usr/bin" "$tmp/usr/lib"
    install -m 0755 /usr/bin/python3.12 "$tmp/usr/bin/python3.12"
    cp -a /usr/lib/python3.12 "$tmp/usr/lib/"
    install -m 0644 "$worker" "$tmp/worker.py"
    seccomp=$(ldconfig -p | awk '$1=="libseccomp.so.2" && !p {p=$NF} END {print p}')
    [[ -n $seccomp ]]
    # Copy runtime libraries only. The resulting root has no host mounts.
    cp -L --parents "$seccomp" "$tmp"
    {
        ldd /usr/bin/python3.12
        ldd "$seccomp"
        find /usr/lib/python3.12 -type f -name '*.so' -exec ldd {} \;
    } | awk '{for(i=1;i<=NF;i++) if ($i ~ /^\//) print $i}' | sort -u |
    while IFS= read -r lib; do cp -L --parents "$lib" "$tmp"; done
    chmod 0755 "$tmp"
    mv -T "$tmp" "$root"
    trap - EXIT
elif [[ $action == run && -f $root/worker.py ]]; then
    timeout -k 1s 8s unshare --mount --pid --net --ipc --uts --fork --kill-child --propagation private \
        /bin/bash -euc '
            mount --bind "$1" "$1"
            mount -o remount,bind,ro,nosuid,nodev "$1"
            exec env -i PATH=/usr/bin LC_ALL=C.UTF-8 \
                /usr/sbin/chroot --userspec=65534:65534 --groups="" "$1" \
                /usr/bin/python3.12 -I -B /worker.py
        ' _ "$root" 2>&1 | head -c 32769
else
    exit 64
fi

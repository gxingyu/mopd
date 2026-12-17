#!/bin/bash
# Build a minimal root-owned, non-writable filesystem for the local Python 3.11 judge.
set -euo pipefail
judge=.cache/p2/LiveCodeBench
test "$(git -C "$judge" rev-parse HEAD)" = 28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24
git -C "$judge" diff --exit-code HEAD -- lcb_runner >&2
test "$(readlink -f .venv/bin/python)" = /usr/local/bin/python3.11
root=$(mktemp -d /tmp/mopd-judge.XXXXXXXX)
lib=/usr/local/lib/python3.11
mkdir -p "$root$lib/site-packages" "$root/usr/local/bin"
cp /usr/local/bin/python3.11 "$root/usr/local/bin/"
tar -C "$lib" --exclude=site-packages --exclude=__pycache__ --exclude=test -cf - . | tar -C "$root$lib" -xf -
cp -r .venv/lib/python3.11/site-packages/{numpy,numpy.libs} "$root$lib/site-packages/"
cp -r "$lib/site-packages/sortedcontainers" "$root$lib/site-packages/"
cp "$judge/lcb_runner/evaluation/testing_util.py" "$root/"
cp "$(dirname "$0")/worker.py" "$root/"
find "$root" -type f \( -name '*.so*' -o -name python3.11 \) -exec ldd {} \; |
    awk '/=> \// {print $3} $1 ~ /^\// {print $1}' | sort -u |
    while read -r dep; do
        [[ "$dep" == "$root/"* ]] || cp -L --parents "$dep" "$root/"
    done
chmod -R a+rX,go-w "$root"
echo "$root"

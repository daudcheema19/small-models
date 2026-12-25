# Source from the repo root before demo/check.py on a machine without Chromium's system libraries.
# Unpacks a few Ubuntu packages into data/ (not committed); no root needed.
LIBS="$PWD/data/browser-libs"
if [ ! -d "$LIBS/usr" ]; then
  mkdir -p "$LIBS"
  (cd "$LIBS" && apt-get download libatomic1 libnspr4 libnss3 libasound2t64 && for d in *.deb; do dpkg -x "$d" .; done)
fi
export LD_LIBRARY_PATH="$LIBS/usr/lib/x86_64-linux-gnu"
export CHROMIUM=$(find ~/.cache/ms-playwright/chromium_headless_shell-* -type f -name chrome-headless-shell | tail -1)

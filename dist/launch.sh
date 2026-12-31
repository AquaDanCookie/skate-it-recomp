#!/bin/sh
# Starts the recomp from the project folder (game data, saves and settings are
# relative to it) and keeps the log of the last run in skateit.log.
cd "$(dirname "$0")/.." || exit 1
[ -f skateit.log ] && mv -f skateit.log skateit.prev.log
exec ./build/linux/skateit "$@" > skateit.log 2>&1

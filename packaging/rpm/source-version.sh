#!/bin/sh
# Run from the source tree root. Print the version used in the Source0 filename.
set -eu

changelog=packaging/debian/changelog
spec=packaging/rpm/specs/flagfft.spec

upstream=$(awk '
    NF {
        if ($1 == "libflagfft" && $2 ~ /^\(([0-9]+:)?[0-9][a-zA-Z0-9.+~-]*\)$/) {
            version = substr($2, 2, length($2) - 2)
            sub(/^[0-9]+:/, "", version)
            # The final hyphen separates the optional Debian revision.
            if (version ~ /-/ && !sub(/-[a-zA-Z0-9+.~]+$/, "", version)) exit
            print version
        }
        exit
    }
' "$changelog") || upstream=

rpm_version=$(awk '
    /^[[:space:]]*Version[[:space:]]*:/ {
        sub(/^[[:space:]]*Version[[:space:]]*:[[:space:]]*/, "")
        sub(/[[:space:]]+$/, "")
        if ($0 ~ /^[a-zA-Z0-9._+~^]+$/) print
        exit
    }
    /^%(description|package)([[:space:]]|$)/ { exit }
' "$spec") || rpm_version=

if [ -z "$upstream" ] || [ "$upstream" != "$rpm_version" ]; then
    printf 'RPM source version check failed: %s upstream=%s, %s Version=%s\n' \
        "$changelog" "${upstream:-<unreadable>}" "$spec" "${rpm_version:-<unreadable>}" >&2
    exit 1
fi
printf '%s\n' "$upstream"

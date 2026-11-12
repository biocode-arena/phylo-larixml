#!/bin/bash
# usage: run.sh <msa.fasta> <out.nwk> <threads>
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IN="$1"; OUT="$2"; T="${3:-8}"
if [ ! -x "$DIR/bin/larix-generic" ]; then bash "$DIR/build.sh" >&2; fi
BIN="$DIR/bin/larix-native"
if [ ! -x "$BIN" ] || ! "$BIN" --selftest >/dev/null 2>&1; then BIN="$DIR/bin/larix-generic"; fi
exec "$BIN" "$IN" "$OUT" "$T"

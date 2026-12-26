#!/bin/sh
# H5TrackStudio.TrackAI.dll (H5 Core plugin shipped in every track mod): csc (.NET 4 compiler, C# 5) against the game's Managed dlls
# + H5 Core's renamed Harmony (H5TrackLoader/H5TL.Harmony.dll in the game folder). Output -> studio/data/plugin/ (the build copies it into each mod).
#   H5_GAME="C:/Program Files (x86)/Steam/steamapps/common/NASCAR Heat 5" sh tools/trackai_addon/build.sh
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
M="${H5_GAME:?set H5_GAME}/NASCARHeat5_Data/Managed"
HARMONY="${H5_GAME}/H5TrackLoader/H5TL.Harmony.dll"   # H5 Core's renamed Harmony (MIT), from the game folder
OUT="$HERE/../../studio/data/plugin"
mkdir -p "$OUT"
set --
for f in "$M"/UnityEngine*.dll; do set -- "$@" "-r:$f"; done
cd "$HERE"
CSC=/c/Windows/Microsoft.NET/Framework64/v4.0.30319/csc.exe
# the plugin itself, then the starter that carries it (Starter.cs says why)
"$CSC" -noconfig -nologo -target:library -optimize -nostdlib -out:H5TrackStudio.TrackAI.Core.dll \
  "-r:$M/mscorlib.dll" "-r:$M/System.dll" "-r:$M/System.Core.dll" "-r:$M/Assembly-CSharp.dll" "-r:$HARMONY" "$@" H5TrackStudio.TrackAI.cs
"$CSC" -noconfig -nologo -target:library -optimize -nostdlib -out:"$OUT/H5TrackStudio.TrackAI.dll" \
  "-r:$M/mscorlib.dll" -resource:H5TrackStudio.TrackAI.Core.dll,core Starter.cs
rm H5TrackStudio.TrackAI.Core.dll
# fixed mtime: every track mod carries a byte-identical file with the same time, so H5 Core never reports a clash
touch -d "2026-12-26 12:00:00" "$OUT/H5TrackStudio.TrackAI.dll"
echo "built $OUT/H5TrackStudio.TrackAI.dll"

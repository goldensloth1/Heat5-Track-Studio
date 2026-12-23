#!/bin/sh
# "Heat 5 Track Studio.exe" (the launcher) with the .NET Framework 4 compiler that comes with Windows.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$HERE/../.."
cd "$HERE"
/c/Windows/Microsoft.NET/Framework64/v4.0.30319/csc.exe -nologo -target:winexe -optimize -win32icon:"$ROOT/setup/icon.ico" \
  -r:System.Windows.Forms.dll -out:"$ROOT/Heat 5 Track Studio.exe" Launcher.cs
echo "built $ROOT/Heat 5 Track Studio.exe"

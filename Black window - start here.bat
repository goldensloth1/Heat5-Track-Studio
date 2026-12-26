@echo off
rem For PCs on which the studio's window stays black: each start of this file draws the window in the next way
rem (normal, safe, software, web browser) and the studio keeps it.
title Heat 5 Track Studio
rem Windows PowerShell by its full path (some PCs have a PATH without it), else PowerShell 7, else whatever PATH finds
set "H5PS=%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe"
if not exist "%H5PS%" set "H5PS=%ProgramFiles%\PowerShell\7\pwsh.exe"
if not exist "%H5PS%" set "H5PS=powershell"
"%H5PS%" -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup\launch.ps1" --graphics next
if errorlevel 1 pause

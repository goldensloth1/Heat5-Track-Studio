@echo off
title Heat 5 Track Studio
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup\launch.ps1" %*
if errorlevel 1 pause

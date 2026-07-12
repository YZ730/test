@echo off
REM Usage:
REM   run_frontend.bat
REM   run_frontend.bat 8000
REM   run_frontend.bat 8000 172.24.18.129
REM   run_frontend.bat 8000 172.24.18.129 http://192.168.137.100:5000
REM
REM Args:
REM   %1 = port, default 3000
REM   %2 = optional WiFi IP override for QR/download URLs
REM   %3 = optional 310B API base URL, default http://192.168.137.100:5000

setlocal
set PORT=%1
if "%PORT%"=="" set PORT=3000
set LAN_IP=%2
set API_BASE=%3
if "%API_BASE%"=="" set API_BASE=http://192.168.137.100:5000

cd /d "%~dp0"

if "%LAN_IP%"=="" (
    python static_frontend_server.py --root frontend_visitor_display --bind 0.0.0.0 --port %PORT% --api-base-url "%API_BASE%"
) else (
    python static_frontend_server.py --root frontend_visitor_display --bind 0.0.0.0 --port %PORT% --public-base-url http://%LAN_IP%:%PORT% --api-base-url "%API_BASE%"
)

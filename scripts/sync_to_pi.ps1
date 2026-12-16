# Sync Wreneye Python package + toml to the Pi (keeps Pi venv intact).
# Usage:
#   .\scripts\sync_to_pi.ps1
#   .\scripts\sync_to_pi.ps1 -PiHost 192.168.137.147 -PiUser jamesdoherty

param(
    [string]$PiHost = "192.168.137.147",
    [string]$PiUser = "jamesdoherty",
    [string]$PiDir = "~/Wreneye"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$remote = "${PiUser}@${PiHost}:${PiDir}"

Write-Host "Syncing wreneye/ + wreneye.toml → $remote"
scp -r "$root\wreneye" "${remote}/"
scp "$root\wreneye.toml" "${remote}/wreneye.toml"
Write-Host "Done. On the Pi: restart  python -m wreneye.edge ..."

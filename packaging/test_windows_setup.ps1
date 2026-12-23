# Installs, starts, updates and removes FlowFRET, as a user would. Runs on GitHub, not on your own computer:
# it removes an installed FlowFRET.
param([Parameter(Mandatory)] [string] $Setup, [Parameter(Mandatory)] [string] $Project)
$ErrorActionPreference = 'Stop'
$app = "$env:LOCALAPPDATA\Programs\FlowFRET"
$links = "$([Environment]::GetFolderPath('Programs'))\FlowFRET.lnk", "$([Environment]::GetFolderPath('Desktop'))\FlowFRET.lnk"
$open = 'HKCU:\Software\Classes\FlowFRET.Project\shell\open\command'
function Assert-That($ok, $text) { if (-not $ok) { throw "Failed: $text" }; "ok: $text" }
function Install-It {
    $p = Start-Process $Setup '/VERYSILENT /SUPPRESSMSGBOXES /NORESTART /LOG=setup.log' -Wait -PassThru
    if ($p.ExitCode) { Get-Content setup.log -Tail 40 }
    Assert-That ($p.ExitCode -eq 0) 'the setup program finishes'
}

if (Test-Path $app) { throw "$app exists already" }
Install-It
Assert-That (Test-Path "$app\LICENSE.txt") 'the license is there'
foreach ($l in $links) { Assert-That (Test-Path $l) "shortcut $l" }
Assert-That ((Get-ItemProperty $open).'(default)' -eq "`"$app\FlowFRET.exe`" `"%1`"") 'projects open with it'

$p = Start-Process "$app\FlowFRET.exe" "`"$Project`"" -PassThru
Start-Sleep 20
$p.Refresh()
Assert-That (-not $p.HasExited) 'the window stays open'
Stop-Process $p -Force
$p.WaitForExit()

Set-Content "$app\_internal\old-library.txt" 'from an older version'
Install-It
Assert-That (-not (Test-Path "$app\_internal\old-library.txt")) 'an update leaves no old libraries'
Assert-That (Test-Path "$app\FlowFRET.exe") 'the program is there after an update'

Start-Process "$app\unins000.exe" '/VERYSILENT /SUPPRESSMSGBOXES /NORESTART' -Wait
for ($i = 0; $i -lt 30 -and (Test-Path $app); $i++) { Start-Sleep 1 }
Assert-That (-not (Test-Path $app)) 'removing it removes the folder'
foreach ($l in $links) { Assert-That (-not (Test-Path $l)) "no shortcut $l" }
Assert-That (-not (Test-Path $open)) 'projects are no longer linked to it'

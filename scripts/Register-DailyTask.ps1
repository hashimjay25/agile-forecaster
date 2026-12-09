param(
    [string]$TaskName = "AgileForecasterDaily",
    [switch]$Unregister
)
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
if ($Unregister) {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm
    return
}
$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    throw "Create the project's Python 3.11 virtual environment first."
}
$action = New-ScheduledTaskAction -Execute $python -Argument "-m agile.pipeline" -WorkingDirectory $root
$trigger = New-ScheduledTaskTrigger -Daily -At "17:15"
# Pin UTC: 17:15 GMT / 18:15 BST, always after normal Agile publication.
$trigger.StartBoundary = [DateTime]::UtcNow.Date.AddDays(1).AddHours(17).AddMinutes(15).ToString("yyyy-MM-ddTHH:mm:ssZ")
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Hours 2)
$principal = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" -LogonType Interactive -RunLevel Limited
$task = New-ScheduledTask -Action $action -Trigger $trigger -Settings $settings -Principal $principal -Description "Local Agile price refresh at 17:15 UTC; runs only while this user is logged in."
Register-ScheduledTask -TaskName $TaskName -InputObject $task

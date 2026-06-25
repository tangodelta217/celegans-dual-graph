# Estado de un vistazo: que jobs corren, cuales terminaron y con que resultado.
# Uso: powershell -ExecutionPolicy Bypass -File scripts/status.ps1
$base = Split-Path -Parent $PSScriptRoot
$results = Join-Path $base "results"

Write-Output "===== TAREAS DESACOPLADAS (tfm_*) ====="
$tasks = Get-ScheduledTask -TaskName "tfm_*" -ErrorAction SilentlyContinue
if ($tasks) {
  foreach ($t in $tasks) {
    $i = Get-ScheduledTaskInfo -TaskName $t.TaskName
    if ($t.State -eq 'Running') { $mark = '[EN EJECUCION]' } else { $mark = "[$($t.State)]" }
    Write-Output ("  {0,-22} {1}  (ultimo resultado: {2})" -f $t.TaskName, $mark, $i.LastTaskResult)
  }
} else { Write-Output "  (ninguna tarea registrada - nada corriendo por el lanzador)" }

Write-Output ""
Write-Output "===== PROCESOS PYTHON VIVOS ====="
$py = Get-Process python -ErrorAction SilentlyContinue
if ($py) { $py | ForEach-Object { Write-Output ("  PID {0}  CPU {1} min  RAM {2} MB" -f $_.Id, [math]::Round($_.CPU/60,1), [math]::Round($_.WorkingSet/1MB)) } }
else { Write-Output "  (ninguno)" }

Write-Output ""
Write-Output "===== RESULTADOS (results/*.done) ====="
$dones = Get-ChildItem -Path $results -Filter "*.done" -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending
if ($dones) {
  foreach ($d in $dones) {
    $code = (Get-Content $d.FullName -ErrorAction SilentlyContinue) -join ' '
    Write-Output ("  {0,-26} {1,-10}  {2}" -f $d.BaseName, $code, $d.LastWriteTime.ToString('MM-dd HH:mm'))
  }
} else { Write-Output "  (sin resultados todavia)" }

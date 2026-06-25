# Job DESACOPLADO del titular real (N=168). Lanzar con:
#   powershell -ExecutionPolicy Bypass -File scripts/run_detached.ps1 -Name tfm_titular -JobScript scripts/titular_job.ps1
# Corre bajo el Programador de tareas (sobrevive a cerrar la app). Reanudable por checkpoint
# (data/processed/titular_real_ckpt.json): si muere, re-lanzar salta lo ya hecho.
$base = "C:\Users\User\Desktop\TFM Master IA"
$env:PYTHONPATH = $base
$env:PYTHONIOENCODING = "utf-8"
$env:TIT_MODE = "real"
$env:TIT_NSTEPS = "2000"
$env:TIT_SEEDS = "5"
$env:TIT_NRAND = "5"
$log = "$base\results\titular_real.log"
$done = "$base\results\titular_real.done"
Remove-Item $done -ErrorAction SilentlyContinue
"=== inicio $(Get-Date -Format o) pid=$PID ===" | Out-File -FilePath $log -Encoding utf8
& "$base\.venv\Scripts\python.exe" "$base\scripts\titular.py" *>> $log
$code = $LASTEXITCODE
"=== fin $(Get-Date -Format o) exit=$code ===" | Add-Content -Path $log
"$code" | Out-File -FilePath $done -Encoding ascii

# Despliega el job de señales CL en GCP.
# Uso: .\gcp\deploy.ps1 -AlertEmail tu@correo.com   (desde la carpeta oil-lab)
param(
  [string]$Project = "market-ml-lab-51c3",
  [string]$Region = "us-central1",
  [Parameter(Mandatory = $true)][string]$AlertEmail
)
# "Continue": en PowerShell 5.1 la salida normal de gcloud por stderr se trataría como error con "Stop".
# Los fallos reales se detectan por $LASTEXITCODE en Invoke-G.
$ErrorActionPreference = "Continue"
$env:CLOUDSDK_CORE_PROJECT = $Project   # no cambia el proyecto por defecto de gcloud
$Bucket = "$Project-oil-signals"
$Job = "oil-signals"
$Sa = "oil-signals-job@$Project.iam.gserviceaccount.com"
function Invoke-G { & gcloud @args; if ($LASTEXITCODE -ne 0) { throw "gcloud $($args -join ' ') falló" } }

Write-Host "== APIs"
Invoke-G services enable run.googleapis.com cloudbuild.googleapis.com cloudscheduler.googleapis.com artifactregistry.googleapis.com monitoring.googleapis.com logging.googleapis.com storage.googleapis.com

Write-Host "== Bucket público para el dashboard"
& gcloud storage buckets describe "gs://$Bucket" --format="value(name)" 2>$null | Out-Null
if ($LASTEXITCODE -ne 0) { Invoke-G storage buckets create "gs://$Bucket" --location $Region --uniform-bucket-level-access }
Invoke-G storage buckets add-iam-policy-binding "gs://$Bucket" --member=allUsers --role=roles/storage.objectViewer --quiet

Write-Host "== Cuenta de servicio"
& gcloud iam service-accounts describe $Sa 2>$null | Out-Null
if ($LASTEXITCODE -ne 0) { Invoke-G iam service-accounts create oil-signals-job --display-name "Oil signals job" }
Invoke-G storage buckets add-iam-policy-binding "gs://$Bucket" --member="serviceAccount:$Sa" --role=roles/storage.objectAdmin --quiet
Invoke-G projects add-iam-policy-binding $Project --member="serviceAccount:$Sa" --role=roles/logging.logWriter --condition=None --quiet | Out-Null

Write-Host "== Copia los scripts de indicadores (oil-lab) al contexto de la imagen"
$ind = Join-Path $PSScriptRoot "job\indicadores"
New-Item -ItemType Directory -Force $ind | Out-Null
foreach ($f in "fetch_data.py", "analyze.py", "signals.py", "build.py", "template.html") {
  Copy-Item (Join-Path $PSScriptRoot "..\$f") $ind -Force
}

Write-Host "== Job de Cloud Run (build con Cloud Build)"
Invoke-G run jobs deploy $Job --source "$PSScriptRoot\job" --region $Region --service-account $Sa `
  --set-env-vars "BUCKET=$Bucket" --max-retries 1 --task-timeout 600s --memory 1Gi --quiet
Invoke-G run jobs add-iam-policy-binding $Job --region $Region --member="serviceAccount:$Sa" --role=roles/run.invoker --quiet | Out-Null

Write-Host "== Cloud Scheduler: lunes a viernes 18:30 Nueva York (tras el cierre de NYMEX)"
$Uri = "https://run.googleapis.com/v2/projects/$Project/locations/$Region/jobs/${Job}:run"
& gcloud scheduler jobs describe "$Job-daily" --location $Region 2>$null | Out-Null
$verb = if ($LASTEXITCODE -eq 0) { "update" } else { "create" }
Invoke-G scheduler jobs $verb http "$Job-daily" --location $Region --schedule "30 18 * * 1-5" --time-zone "America/New_York" `
  --uri $Uri --http-method POST --oauth-service-account-email $Sa --quiet

Write-Host "== Alertas por email (API REST de Cloud Monitoring; no necesita los componentes alpha/beta)"
$token = (& gcloud auth print-access-token).Trim()
$H = @{ Authorization = "Bearer $token"; "x-goog-user-project" = $Project }
$api = "https://monitoring.googleapis.com/v3/projects/$Project"
function Invoke-Mon($Method, $Url, $Body) {
  $args2 = @{ Method = $Method; Uri = $Url; Headers = $H; ContentType = "application/json; charset=utf-8" }
  if ($Body) { $args2.Body = [Text.Encoding]::UTF8.GetBytes($Body) }
  Invoke-RestMethod @args2
}
$chs = (Invoke-Mon GET "$api/notificationChannels").notificationChannels | Where-Object { $_.type -eq "email" -and $_.labels.email_address -eq $AlertEmail }
$ch = if ($chs) { @($chs)[0].name } else {
  (Invoke-Mon POST "$api/notificationChannels" (@{ type = "email"; displayName = "Oil signals email"; labels = @{ email_address = $AlertEmail } } | ConvertTo-Json)).name }
$old = (Invoke-Mon GET "$api/alertPolicies").alertPolicies | Where-Object { $_.displayName -like "CL oil signals*" }
foreach ($p in $old) { Invoke-Mon DELETE "https://monitoring.googleapis.com/v3/$($p.name)" | Out-Null }
foreach ($pol in @(
  @{ name = "CL oil signals - cambio de señal"; filter = "resource.type=`"cloud_run_job`" AND resource.labels.job_name=`"$Job`" AND jsonPayload.event=`"SIGNAL_CHANGE`"";
     doc = "Nueva señal en CL: `${log.extracted_label.msg}`n`nDashboard: https://storage.googleapis.com/$Bucket/index.html`n`nSeñal informativa, no es asesoramiento financiero." },
  @{ name = "CL oil signals - fallo del job"; filter = "resource.type=`"cloud_run_job`" AND resource.labels.job_name=`"$Job`" AND severity>=ERROR";
     doc = "El job $Job ha fallado. Revisa los logs de Cloud Run en el proyecto $Project." }
)) {
  $body = @{
    displayName = $pol.name; combiner = "OR"; enabled = $true
    notificationChannels = @("$ch")
    alertStrategy = @{ notificationRateLimit = @{ period = "300s" }; autoClose = "1800s" }
    documentation = @{ content = $pol.doc; mimeType = "text/markdown" }
    conditions = @(@{ displayName = $pol.name; conditionMatchedLog = @{ filter = $pol.filter; labelExtractors = @{ msg = "EXTRACT(jsonPayload.message)" } } })
  } | ConvertTo-Json -Depth 8
  Invoke-Mon POST "$api/alertPolicies" $body | Out-Null
  Write-Host "   política creada: $($pol.name)"
}

Write-Host "== Primera ejecución"
Invoke-G run jobs execute $Job --region $Region --wait
Write-Host "Dashboard: https://storage.googleapis.com/$Bucket/index.html"

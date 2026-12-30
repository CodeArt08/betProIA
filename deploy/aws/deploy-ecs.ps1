# Déploiement manuel sur AWS ECR / ECS (nécessite AWS CLI et Docker Desktop)
param(
    [Parameter(Mandatory=$true)][string]$AwsAccountId,
    [string]$Region = "eu-west-3",
    [string]$Cluster = "betpro-cluster",
    [string]$Service = "betpro-service",
    [string]$BackendRepo = "betpro-backend",
    [string]$FrontendRepo = "betpro-frontend",
    [string]$ImageTag = "latest"
)

$ErrorActionPreference = "Stop"
$Registry = "$AwsAccountId.dkr.ecr.$Region.amazonaws.com"

aws ecr get-login-password --region $Region | docker login --username AWS --password-stdin $Registry

foreach ($repo in @($BackendRepo, $FrontendRepo)) {
    aws ecr describe-repositories --repository-names $repo --region $Region 2>$null | Out-Null
    if ($LASTEXITCODE -ne 0) {
        aws ecr create-repository --repository-name $repo --region $Region | Out-Null
    }
}

docker build -f backend/Dockerfile -t "${Registry}/${BackendRepo}:${ImageTag}" .
docker push "${Registry}/${BackendRepo}:${ImageTag}"

docker build -f frontend/Dockerfile -t "${Registry}/${FrontendRepo}:${ImageTag}" ./frontend
docker push "${Registry}/${FrontendRepo}:${ImageTag}"

$td = (Get-Content "deploy/aws/task-definition.json" -Raw).Replace("<AWS_ACCOUNT_ID>", $AwsAccountId).Replace("<AWS_REGION>", $Region)
$td | Set-Content "deploy/aws/task-definition.rendered.json" -Encoding UTF8

aws ecs register-task-definition --cli-input-json file://deploy/aws/task-definition.rendered.json --region $Region | Out-Null
aws ecs update-service --cluster $Cluster --service $Service --task-definition betpro-task --force-new-deployment --region $Region | Out-Null

Write-Host "Déploiement lancé sur $Cluster / $Service."

#!/usr/bin/env bash
set -euo pipefail

# Exemple : AWS_ACCOUNT_ID=123456789012 AWS_REGION=eu-west-3 ./deploy/aws/deploy-ecs.sh
AWS_ACCOUNT_ID="${AWS_ACCOUNT_ID:?Renseigner AWS_ACCOUNT_ID}"
AWS_REGION="${AWS_REGION:-eu-west-3}"
ECS_CLUSTER="${ECS_CLUSTER:-betpro-cluster}"
ECS_SERVICE="${ECS_SERVICE:-betpro-service}"
BACKEND_REPO="${ECR_BACKEND_REPO:-betpro-backend}"
FRONTEND_REPO="${ECR_FRONTEND_REPO:-betpro-frontend}"
IMAGE_TAG="${IMAGE_TAG:-latest}"

REGISTRY="${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com"

aws ecr get-login-password --region "$AWS_REGION" | docker login --username AWS --password-stdin "$REGISTRY"

for repo in "$BACKEND_REPO" "$FRONTEND_REPO"; do
  aws ecr describe-repositories --repository-names "$repo" --region "$AWS_REGION" >/dev/null 2>&1 || \
    aws ecr create-repository --repository-name "$repo" --region "$AWS_REGION" >/dev/null
done

docker build -f backend/Dockerfile -t "${REGISTRY}/${BACKEND_REPO}:${IMAGE_TAG}" .
docker push "${REGISTRY}/${BACKEND_REPO}:${IMAGE_TAG}"

docker build -f frontend/Dockerfile -t "${REGISTRY}/${FRONTEND_REPO}:${IMAGE_TAG}" ./frontend
docker push "${REGISTRY}/${FRONTEND_REPO}:${IMAGE_TAG}"

sed -e "s/<AWS_ACCOUNT_ID>/${AWS_ACCOUNT_ID}/g" -e "s/<AWS_REGION>/${AWS_REGION}/g" \
  deploy/aws/task-definition.json > deploy/aws/task-definition.rendered.json

aws ecs register-task-definition --cli-input-json file://deploy/aws/task-definition.rendered.json --region "$AWS_REGION" >/dev/null
aws ecs update-service --cluster "$ECS_CLUSTER" --service "$ECS_SERVICE" --task-definition betpro-task --force-new-deployment --region "$AWS_REGION" >/dev/null

echo "Déploiement lancé sur $ECS_CLUSTER / $ECS_SERVICE."

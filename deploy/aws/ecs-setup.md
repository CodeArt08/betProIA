# Déploiement sur AWS ECS (Fargate)

Ce guide résume la configuration à faire une seule fois pour déployer BetPro automatiquement depuis GitHub Actions (`.github/workflows/ci-cd.yml`) ou manuellement via les scripts `deploy-ecs`.

## Secrets GitHub

À ajouter dans **Settings → Secrets and variables → Actions** :

| Secret | Exemple | Rôle |
|---|---|---|
| `AWS_ACCESS_KEY_ID` | `AKIA...` | Accès IAM (ECR + ECS) |
| `AWS_SECRET_ACCESS_KEY` | `...` | Clé secrète IAM |
| `AWS_REGION` | `eu-west-3` | Région AWS |
| `ECR_BACKEND_REPO` | `betpro-backend` | Dépôt ECR backend |
| `ECR_FRONTEND_REPO` | `betpro-frontend` | Dépôt ECR frontend |
| `ECS_CLUSTER` | `betpro-cluster` | Cluster ECS |
| `ECS_SERVICE` | `betpro-service` | Service ECS Fargate |

Sans ces secrets, la CI continue de passer : elle exécute les tests, le pipeline ML, le build React et un build Docker de validation.

## Ressources AWS nécessaires

1. Groupe CloudWatch Logs `/ecs/betpro`.
2. Deux dépôts ECR : `betpro-backend` et `betpro-frontend`.
3. Un cluster ECS Fargate (`betpro-cluster`) et un service (`betpro-service`).
4. Les rôles IAM `ecsTaskExecutionRole` et `ecsTaskRole`.
5. Optionnel : un bucket S3 comme remote DVC :
   ```bash
   dvc remote add -d s3remote s3://<bucket-betpro>/dvc
   dvc push
   ```

Dans une même task Fargate (`awsvpc`), `frontend` joint `backend` via `BACKEND_HOST=127.0.0.1` (déjà défini dans `task-definition.json`).

## Déploiement manuel

```powershell
.\deploy\aws\deploy-ecs.ps1 -AwsAccountId 123456789012 -Region eu-west-3
```

# BetPro

Application web de prédiction de matchs avec un pipeline MLOps complet (entraînement, versioning, tracking, API, CI/CD, Docker, AWS ECS et suivi de dérive).

```mermaid
flowchart LR
    D["Données (SQLite / CSV)"] --> DVC["DVC"]
    D --> SK["1. Entraînement\nscikit-learn"]
    SK --> MLF["MLflow"]
    SK --> PKL["models/model.pkl"]
    PKL --> API["2. Code\nFastAPI + React"]
    API --> CI["3. CI/CD\nGitHub Actions"]
    CI --> DK["4. Build\nDocker"]
    DK --> ECS["5. Deploy\nAWS ECS"]
    ECS --> U["Utilisateurs"]
    PKL --> EV["6. Monitor\nEvidently AI"]
    EV -->|"Réentraînement si drift"| D
```

## Organisation du projet

- `backend/` — API FastAPI, modèles SQLAlchemy, services de prédiction, tests `pytest` et `Dockerfile`
- `frontend/` — Dashboard React/Vite (avec la vue `/mlops`), configuration Nginx et `Dockerfile`
- `mlops/` — Scripts du pipeline (`prepare_data.py`, `train.py`, `evaluate.py`, `monitoring.py`, `retrain_if_drifted.py`)
- `deploy/aws/` — Task Definition ECS Fargate, scripts de déploiement et guide [ecs-setup.md](deploy/aws/ecs-setup.md)
- `.github/workflows/ci-cd.yml` — Pipeline GitHub Actions (lint, tests, ML, Docker, ECS)
- `dvc.yaml`, `params.yaml` — Définition et paramètres du pipeline reproductible

## Lancer en local

Double-cliquez sur `start_mlops.bat` (API + Frontend + MLflow UI) ou sur `start_all.bat` (API + Frontend).

| Service | URL |
|---|---|
| Dashboard | http://localhost:3000 |
| Vue MLOps | http://localhost:3000/mlops |
| Documentation API | http://localhost:8000/docs |
| Métriques Prometheus | http://localhost:8000/metrics |
| Rapport Evidently | http://localhost:8000/api/mlops/monitoring/report |
| MLflow UI | http://localhost:5000 |

## Commandes utiles

```powershell
# Rejouer le pipeline complet (données -> entraînement -> évaluation -> monitoring)
dvc repro

# Afficher les métriques suivies par DVC
dvc metrics show

# Vérifier le drift et réentraîner uniquement si nécessaire
python mlops/retrain_if_drifted.py

# Lancer les tests
pytest backend/tests -v

# Démarrer toute la stack avec Docker Compose
docker compose up --build
```

## Déploiement AWS ECS

Voir [deploy/aws/ecs-setup.md](deploy/aws/ecs-setup.md). Pour un déploiement manuel :

```powershell
.\deploy\aws\deploy-ecs.ps1 -AwsAccountId 123456789012 -Region eu-west-3
```

## Remarques d'installation (Windows)

- Python 3.11, Node.js 20 LTS, Git (MinGit) et le venv (`betpro-venv`) sont installés dans `D:\dev-tools` pour ménager le disque `C:`.
- Docker Desktop et AWS CLI demandent les droits administrateur :
  ```powershell
  winget install Docker.DockerDesktop
  winget install Amazon.AWSCLI
  ```

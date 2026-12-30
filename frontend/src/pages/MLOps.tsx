import { useEffect, useState } from 'react'
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Cloud,
  Container,
  Database,
  ExternalLink,
  GitBranch,
  Loader2,
  Play,
  RefreshCw,
  Server,
} from 'lucide-react'
import api from '../services/api'

interface StepCardProps {
  label: string
  title: string
  subtitle: string
  ok: boolean
  icon: any
  details: string[]
}

function StepCard({ label, title, subtitle, ok, icon: Icon, details }: StepCardProps) {
  return (
    <div className="bg-gray-800 border border-gray-700 rounded-xl p-4 flex flex-col justify-between">
      <div>
        <div className="flex items-center justify-between mb-3">
          <div className="flex items-center space-x-2">
            <span className="bg-blue-600/20 text-blue-400 text-xs font-bold px-2 py-1 rounded">
              {label}
            </span>
            <Icon className="w-5 h-5 text-blue-400" />
          </div>
          {ok ? (
            <CheckCircle2 className="w-5 h-5 text-emerald-400" />
          ) : (
            <AlertTriangle className="w-5 h-5 text-amber-400" />
          )}
        </div>
        <h3 className="text-base font-semibold text-white">{title}</h3>
        <p className="text-xs text-gray-400 mb-3">{subtitle}</p>
      </div>
      <ul className="space-y-1 text-xs text-gray-300 border-t border-gray-700 pt-2">
        {details.map((line, i) => (
          <li key={i} className="truncate" title={line}>
            {line}
          </li>
        ))}
      </ul>
    </div>
  )
}

export default function MLOps() {
  const [status, setStatus] = useState<any>(null)
  const [experiments, setExperiments] = useState<any>(null)
  const [loading, setLoading] = useState(true)
  const [runningMonitor, setRunningMonitor] = useState(false)
  const [retraining, setRetraining] = useState(false)
  const [message, setMessage] = useState<string | null>(null)

  const refresh = async () => {
    try {
      const [s, e] = await Promise.all([
        api.getMLOpsStatus().catch(() => null),
        api.getMLOpsExperiments().catch(() => null),
      ])
      if (s) setStatus(s)
      if (e) setExperiments(e)
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    refresh()
  }, [])

  const onRunMonitoring = async () => {
    setRunningMonitor(true)
    setMessage(null)
    try {
      await api.runMLOpsMonitoring()
      setMessage('Rapport Evidently mis à jour.')
      await refresh()
    } catch (err: any) {
      setMessage('Erreur : ' + (err.response?.data?.detail || err.message))
    } finally {
      setRunningMonitor(false)
    }
  }

  const onRetrain = async () => {
    setRetraining(true)
    setMessage(null)
    try {
      const res = await api.triggerMLOpsRetrain()
      setMessage(`Modèle mis à jour : ${res.model} (${String(res.mlflow_run_id || '').slice(0, 8)})`)
      await refresh()
    } catch (err: any) {
      setMessage('Erreur : ' + (err.response?.data?.detail || err.message))
    } finally {
      setRetraining(false)
    }
  }

  if (loading) {
    return (
      <div className="flex items-center justify-center h-64 text-gray-300">
        <Loader2 className="w-6 h-6 animate-spin mr-2" />
        Chargement...
      </div>
    )
  }

  const steps = status?.pipeline_steps || {}
  const infra = status?.infra || {}
  const evalMetrics = status?.eval_metrics || {}
  const drift = steps['6_monitor_evidently']?.metrics || {}
  const pct = (val: number | undefined | null, digits = 1) =>
    val != null ? `${(val * 100).toFixed(digits)}%` : 'N/A'

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white">Pipeline MLOps</h1>
          <p className="text-sm text-gray-400">
            Suivi de l'entraînement, du déploiement et de la dérive des données
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <button
            onClick={onRunMonitoring}
            disabled={runningMonitor}
            className="flex items-center space-x-2 px-4 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-700 disabled:opacity-50 text-white text-sm font-medium"
          >
            {runningMonitor ? <Loader2 className="w-4 h-4 animate-spin" /> : <Activity className="w-4 h-4" />}
            <span>Analyser le drift</span>
          </button>
          <button
            onClick={onRetrain}
            disabled={retraining}
            className="flex items-center space-x-2 px-4 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-700 disabled:opacity-50 text-white text-sm font-medium"
          >
            {retraining ? <Loader2 className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4" />}
            <span>Réentraîner</span>
          </button>
          <button
            onClick={refresh}
            className="flex items-center px-3 py-2 rounded-lg bg-gray-700 hover:bg-gray-600 text-white text-sm"
            aria-label="Rafraîchir"
          >
            <RefreshCw className="w-4 h-4" />
          </button>
        </div>
      </div>

      {message && (
        <div className="bg-blue-900/40 border border-blue-500/40 text-blue-200 px-4 py-3 rounded-lg text-sm">
          {message}
        </div>
      )}

      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
        <StepCard
          label="1. Entraînement"
          title="DVC + scikit-learn + MLflow"
          subtitle="Données versionnées et expériences suivies"
          ok={Boolean(steps['1_training']?.dvc_configured && steps['1_training']?.model_pkl_ready)}
          icon={Database}
          details={[
            `Modèle : ${steps['1_training']?.best_model || 'N/A'}`,
            `Score test : ${pct(evalMetrics.test_accuracy, 2)}`,
            `DVC : ${steps['1_training']?.dvc_locked ? 'à jour' : 'à lancer'}`,
          ]}
        />
        <StepCard
          label="2. Code"
          title="model.pkl → FastAPI"
          subtitle="API de prédiction et métriques"
          ok={Boolean(steps['2_code_serving']?.loaded)}
          icon={Server}
          details={[
            `Fichier : ${steps['2_code_serving']?.model_path || 'model.pkl'}`,
            `Variables : ${steps['2_code_serving']?.num_features || 0}`,
            `Classes : ${(steps['2_code_serving']?.classes || []).join(', ') || 'N/A'}`,
          ]}
        />
        <StepCard
          label="3. CI/CD"
          title="GitHub Actions"
          subtitle="Tests, pipeline ML et livraison"
          ok={Boolean(steps['3_cicd']?.configured)}
          icon={GitBranch}
          details={[
            steps['3_cicd']?.workflow_file || 'N/A',
            steps['3_cicd']?.configured ? 'Workflow actif' : 'Non configuré',
          ]}
        />
        <StepCard
          label="4. Build"
          title="Docker"
          subtitle="Backend, frontend et MLflow"
          ok={Boolean(steps['4_build_docker']?.docker_compose && steps['4_build_docker']?.backend_dockerfile)}
          icon={Container}
          details={[
            `docker-compose.yml : ${steps['4_build_docker']?.docker_compose ? 'OK' : 'absent'}`,
            `Dockerfiles : ${steps['4_build_docker']?.backend_dockerfile && steps['4_build_docker']?.frontend_dockerfile ? 'OK' : 'incomplets'}`,
          ]}
        />
        <StepCard
          label="5. Deploy"
          title="AWS ECS"
          subtitle="Conteneurs Fargate et scripts ECR"
          ok={Boolean(steps['5_deploy_aws_ecs']?.task_definition)}
          icon={Cloud}
          details={[
            `Task definition : ${steps['5_deploy_aws_ecs']?.task_definition ? 'prête' : 'absente'}`,
            'Scripts : deploy-ecs.ps1 / .sh',
          ]}
        />
        <StepCard
          label="6. Monitor"
          title="Evidently AI"
          subtitle="Dérive des données et santé serveur"
          ok={Boolean(steps['6_monitor_evidently']?.report_available)}
          icon={Activity}
          details={[
            `Dérive : ${pct(drift.drift_share)} (${drift.drifted_columns ?? '-'}/${drift.total_columns ?? '-'})`,
            `Réentraînement : ${drift.needs_retrain ? 'recommandé' : 'non requis'}`,
          ]}
        />
      </div>

      <div className="bg-gray-800 border border-gray-700 rounded-xl p-5">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
          <h2 className="text-lg font-semibold text-white">Infrastructure</h2>
          <div className="flex gap-4 text-sm">
            <a
              href="/api/mlops/monitoring/report"
              target="_blank"
              rel="noreferrer"
              className="flex items-center space-x-1 text-blue-400 hover:text-blue-300"
            >
              <span>Rapport Evidently</span>
              <ExternalLink className="w-4 h-4" />
            </a>
            <a
              href="/metrics"
              target="_blank"
              rel="noreferrer"
              className="flex items-center space-x-1 text-emerald-400 hover:text-emerald-300"
            >
              <span>Prometheus /metrics</span>
              <ExternalLink className="w-4 h-4" />
            </a>
          </div>
        </div>
        <div className="grid grid-cols-2 md:grid-cols-5 gap-4">
          {[
            ['CPU', `${infra.cpu_percent ?? 'N/A'}%`],
            ['RAM', `${infra.memory_percent ?? 'N/A'}%`],
            ['Disque', `${infra.disk_percent ?? 'N/A'}%`],
            ['model.pkl', `${infra.model_size_mb ?? 0} Mo`],
            ['Base SQLite', `${infra.db_size_mb ?? 0} Mo`],
          ].map(([label, value]) => (
            <div key={label} className="bg-gray-900/60 p-3 rounded-lg">
              <p className="text-xs text-gray-400">{label}</p>
              <p className="text-xl font-bold text-white">{value}</p>
            </div>
          ))}
        </div>
      </div>

      <div className="bg-gray-800 border border-gray-700 rounded-xl p-5 overflow-x-auto">
        <h2 className="text-lg font-semibold text-white mb-4">Derniers runs MLflow</h2>
        {experiments?.runs?.length ? (
          <table className="w-full text-sm text-left text-gray-300">
            <thead className="text-xs uppercase text-gray-400 border-b border-gray-700">
              <tr>
                <th className="py-2 pr-4">Run</th>
                <th className="py-2 pr-4">Modèle</th>
                <th className="py-2 pr-4">CV Accuracy</th>
                <th className="py-2 pr-4">Test Accuracy</th>
                <th className="py-2 pr-4">F1 Macro</th>
                <th className="py-2">Statut</th>
              </tr>
            </thead>
            <tbody>
              {experiments.runs.map((run: any) => (
                <tr key={run.run_id} className="border-b border-gray-700/50">
                  <td className="py-2 pr-4 font-mono text-xs">{String(run.run_id).slice(0, 8)}</td>
                  <td className="py-2 pr-4">{run.params?.model_name || run.run_name || '-'}</td>
                  <td className="py-2 pr-4">{pct(run.metrics?.cv_accuracy_mean, 2)}</td>
                  <td className="py-2 pr-4">{pct(run.metrics?.test_accuracy, 2)}</td>
                  <td className="py-2 pr-4">
                    {run.metrics?.cv_f1_macro_mean != null ? run.metrics.cv_f1_macro_mean.toFixed(4) : '-'}
                  </td>
                  <td className="py-2">
                    <span className="px-2 py-0.5 rounded bg-emerald-500/20 text-emerald-300 text-xs">
                      {run.status}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : (
          <p className="text-sm text-gray-400">
            Aucun run enregistré. Lancez <code className="text-blue-300">dvc repro</code> pour démarrer.
          </p>
        )}
      </div>
    </div>
  )
}

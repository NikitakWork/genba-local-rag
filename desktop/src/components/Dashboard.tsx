import { useTranslation } from 'react-i18next'
import {
  Database,
  Search,
  ShieldCheck,
  Cpu,
  FileText,
  ArrowRight,
  Layers,
} from 'lucide-react'
import type { GenbaHealthResponse, UserRole } from '@/services/api'
import type { View } from './Layout'

type DashboardProps = {
  role: UserRole
  health: GenbaHealthResponse | null
  apiOk: boolean | null
  onNavigate: (to: View) => void
}

export const Dashboard = ({
  role,
  health,
  apiOk,
  onNavigate,
}: DashboardProps): JSX.Element => {
  const { t } = useTranslation()

  const roleDescription =
    role === 'administrator'
      ? t('dashboard.rbac.admin_desc', {
          defaultValue: 'Full access to Operator, Technician, and Administrator documents.',
        })
      : role === 'technician'
        ? t('dashboard.rbac.tech_desc', {
            defaultValue: 'Access to Operator and Technician maintenance documentation.',
          })
        : t('dashboard.rbac.op_desc', {
            defaultValue: 'Access limited to Operator-level shop-floor manuals.',
          })

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h1 className="text-xl font-bold text-industrial-ink tracking-tight">
            {t('dashboard.title', { defaultValue: 'Genba Enterprise RAG' })}
          </h1>
          <p className="text-sm text-industrial-ink-secondary mt-0.5">
            {t('dashboard.subtitle', {
              defaultValue:
                'Local evidence-grounded technical documentation search with RBAC access control',
            })}
          </p>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => onNavigate('documents')}
            className="btn btn-ghost"
          >
            <FileText className="h-4 w-4" aria-hidden="true" />
            {t('nav.documents', { defaultValue: 'Documents' })}
          </button>
          <button
            type="button"
            onClick={() => onNavigate('retrieval')}
            className="btn btn-primary"
          >
            <Search className="h-4 w-4" aria-hidden="true" />
            {t('dashboard.ask_cta', { defaultValue: 'Ask Knowledge Base' })}
            <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
          </button>
        </div>
      </div>

      {/* KPI / Telemetry Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="panel panel-body">
          <div className="flex items-center justify-between text-xs font-medium text-industrial-ink-muted mb-2">
            <span>{t('dashboard.cards.engine', { defaultValue: 'Retrieval Mode' })}</span>
            <Layers className="h-4 w-4 text-industrial-accent" aria-hidden="true" />
          </div>
          <div className="text-sm font-semibold text-industrial-ink">
            {health?.mode === 'offline' ? 'Offline Fixtures' : 'Local Hybrid RAG'}
          </div>
          <div className="text-xs font-mono text-industrial-ink-muted mt-1">
            BM25 + FAISS (RRF)
          </div>
        </div>

        <div className="panel panel-body">
          <div className="flex items-center justify-between text-xs font-medium text-industrial-ink-muted mb-2">
            <span>{t('dashboard.cards.llm', { defaultValue: 'Local LLM & Embedder' })}</span>
            <Cpu className="h-4 w-4 text-industrial-accent" aria-hidden="true" />
          </div>
          <div className="text-sm font-semibold font-mono text-industrial-ink">
            {health?.llm_model ?? 'qwen2.5:3b'}
          </div>
          <div className="text-xs font-mono text-industrial-ink-muted mt-1 truncate">
            {health?.embedding_model ?? 'intfloat/multilingual-e5-base'}
          </div>
        </div>

        <div className="panel panel-body">
          <div className="flex items-center justify-between text-xs font-medium text-industrial-ink-muted mb-2">
            <span>{t('dashboard.cards.corpus', { defaultValue: 'Indexed Corpus' })}</span>
            <Database className="h-4 w-4 text-industrial-accent" aria-hidden="true" />
          </div>
          <div className="text-lg font-bold mono-digit text-industrial-ink">
            {health?.documents_count ?? 0}{' '}
            <span className="text-xs font-normal text-industrial-ink-muted">
              {t('dashboard.cards.docs_unit', { defaultValue: 'docs' })}
            </span>
          </div>
          <div className="text-xs font-mono text-industrial-ink-muted mt-0.5 mono-digit">
            {health?.chunks_count ?? 0}{' '}
            {t('dashboard.cards.chunks_unit', { defaultValue: 'vector chunks' })}
          </div>
        </div>

        <div className="panel panel-body">
          <div className="flex items-center justify-between text-xs font-medium text-industrial-ink-muted mb-2">
            <span>{t('dashboard.cards.rbac', { defaultValue: 'Active RBAC Role' })}</span>
            <ShieldCheck className="h-4 w-4 text-industrial-ok" aria-hidden="true" />
          </div>
          <div className="text-sm font-semibold uppercase tracking-wide text-industrial-ink">
            {t(`roles.${role}`, { defaultValue: role })}
          </div>
          <div className="text-xs text-industrial-ink-muted mt-1 line-clamp-2">
            {roleDescription}
          </div>
        </div>
      </div>

      {/* Capabilities / Architecture Overview */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <div className="panel panel-body">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-industrial-ink-secondary mb-2">
            {t('dashboard.modules.corpus', { defaultValue: '1. Document Ingestion' })}
          </h3>
          <p className="text-xs text-industrial-ink-secondary leading-relaxed">
            {t('dashboard.modules.corpus_desc', {
              defaultValue:
                'Ingest PDF, TXT, CSV, and XLSX technical manuals with SHA-256 deduplication and role-level access tags.',
            })}
          </p>
        </div>

        <div className="panel panel-body">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-industrial-ink-secondary mb-2">
            {t('dashboard.modules.retrieval', { defaultValue: '2. Hybrid Search + RBAC' })}
          </h3>
          <p className="text-xs text-industrial-ink-secondary leading-relaxed">
            {t('dashboard.modules.retrieval_desc', {
              defaultValue:
                'Combines BM25 keyword matching and dense multilingual-e5-base FAISS vectors via Reciprocal Rank Fusion with strict pre-retrieval RBAC filtering.',
            })}
          </p>
        </div>

        <div className="panel panel-body">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-industrial-ink-secondary mb-2">
            {t('dashboard.modules.qa', { defaultValue: '3. Grounded Q&A & Abstention' })}
          </h3>
          <p className="text-xs text-industrial-ink-secondary leading-relaxed">
            {t('dashboard.modules.qa_desc', {
              defaultValue:
                'Local Ollama inference cites exact source chunks and automatically abstains when evidence is missing or restricted.',
            })}
          </p>
        </div>
      </div>

      {/* System Status Bar */}
      <div className="panel panel-body flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div className="flex items-center gap-3 text-sm">
          <span
            className={`h-2.5 w-2.5 rounded-full ${
              apiOk === true
                ? 'bg-industrial-ok'
                : apiOk === false
                  ? 'bg-industrial-danger'
                  : 'bg-industrial-warn'
            }`}
            aria-hidden="true"
          />
          <span className="font-medium text-industrial-ink">
            {apiOk === true
              ? t('dashboard.status.backend', { defaultValue: 'Backend API: Connected' })
              : apiOk === false
                ? t('dashboard.status.offline', { defaultValue: 'Backend API: Offline' })
                : t('status.checking', { defaultValue: 'Checking...' })}
          </span>
          <span className="text-xs font-mono text-industrial-ink-muted">
            {apiOk === true
              ? 'http://127.0.0.1:8003'
              : t('dashboard.status.mode', { defaultValue: 'unreachable' })}
          </span>
        </div>
        <span className="text-xs font-mono text-industrial-ink-muted">
          v{health?.version ?? '0.1.0'}
        </span>
      </div>
    </div>
  )
}

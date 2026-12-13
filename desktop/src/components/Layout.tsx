import { useEffect, useState } from 'react'
import { useTranslation } from 'react-i18next'
import {
  LayoutDashboard,
  FileText,
  Search,
  Shield,
  Cpu,
  Database,
} from 'lucide-react'
import { Dashboard } from './Dashboard'
import { Documents } from './Documents'
import { Retrieval } from './Retrieval'
import { LanguageSwitcher } from './LanguageSwitcher'
import { genbaHealth, type GenbaHealthResponse, type UserRole } from '@/services/api'

export type View = 'dashboard' | 'documents' | 'retrieval'

type NavItem = { to: View; labelKey: string; defaultLabel: string; icon: React.ElementType }

const NAV: NavItem[] = [
  { to: 'dashboard', labelKey: 'nav.dashboard', defaultLabel: 'Dashboard', icon: LayoutDashboard },
  { to: 'documents', labelKey: 'nav.documents', defaultLabel: 'Documents', icon: FileText },
  { to: 'retrieval', labelKey: 'nav.retrieval', defaultLabel: 'Q&A & Retrieval', icon: Search },
]

const ROLES: { id: UserRole; label: string; badgeClass: string }[] = [
  {
    id: 'operator',
    label: 'Operator',
    badgeClass: 'bg-slate-100 text-slate-800 border-slate-300',
  },
  {
    id: 'technician',
    label: 'Technician',
    badgeClass: 'bg-blue-50 text-blue-800 border-blue-200',
  },
  {
    id: 'administrator',
    label: 'Admin',
    badgeClass: 'bg-emerald-50 text-emerald-800 border-emerald-200',
  },
]

type LayoutProps = {
  view: View
  onNavigate: (to: View) => void
  role: UserRole
  onRoleChange: (role: UserRole) => void
}

export const Layout = ({ view, onNavigate, role, onRoleChange }: LayoutProps): JSX.Element => {
  const { t } = useTranslation()
  const [health, setHealth] = useState<GenbaHealthResponse | null>(null)
  const [apiOk, setApiOk] = useState<boolean | null>(null)

  useEffect(() => {
    let active = true
    const check = async (): Promise<void> => {
      try {
        const res = await genbaHealth()
        if (active) {
          setHealth(res)
          setApiOk(res.status === 'ok')
        }
      } catch {
        if (active) {
          setHealth(null)
          setApiOk(false)
        }
      }
    }
    void check()
    const timer = window.setInterval(() => {
      void check()
    }, 8000)
    return () => {
      active = false
      window.clearInterval(timer)
    }
  }, [])

  const isLocalRag = health?.mode !== 'offline'

  return (
    <div className="flex h-screen overflow-hidden bg-industrial-bg text-industrial-ink">
      {/* Sidebar */}
      <aside className="w-64 border-r border-industrial-border bg-industrial-surface flex flex-col shrink-0">
        <div className="flex items-center gap-3 px-5 py-4 border-b border-industrial-border">
          <img
            src="/favicon.svg"
            alt="GENBA"
            className="w-8 h-8 rounded-sm shrink-0"
          />
          <div className="min-w-0">
            <div className="text-sm font-bold text-industrial-ink tracking-tight leading-tight">
              GENBA
            </div>
            <div className="text-[11px] text-industrial-ink-muted truncate">
              Enterprise Knowledge RAG
            </div>
          </div>
        </div>

        <nav className="flex-1 px-3 py-4 space-y-1 overflow-y-auto">
          <div className="px-3 pb-1.5 text-[10px] font-semibold uppercase tracking-wider text-industrial-ink-muted">
            {t('nav.workspace', { defaultValue: 'Workspace' })}
          </div>
          {NAV.map((item) => {
            const Icon = item.icon
            const active = view === item.to
            return (
              <button
                key={item.to}
                type="button"
                onClick={() => onNavigate(item.to)}
                className={`flex w-full items-center gap-3 rounded-sm px-3 py-2 text-sm font-medium transition-colors ${
                  active
                    ? 'bg-industrial-accent-soft text-industrial-accent'
                    : 'text-industrial-ink-secondary hover:bg-industrial-elevated hover:text-industrial-ink'
                }`}
              >
                <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
                <span className="truncate">
                  {t(item.labelKey, { defaultValue: item.defaultLabel })}
                </span>
              </button>
            )
          })}
        </nav>

        {/* Bottom runtime summary */}
        <div className="p-4 border-t border-industrial-border bg-industrial-elevated/40 space-y-2.5">
          <div className="flex items-center justify-between text-[11px]">
            <span className="text-industrial-ink-muted flex items-center gap-1.5">
              <Cpu className="h-3.5 w-3.5" aria-hidden="true" />
              LLM
            </span>
            <span className="font-mono font-medium text-industrial-ink">
              {health?.llm_model ?? 'qwen2.5:3b'}
            </span>
          </div>
          <div className="flex items-center justify-between text-[11px]">
            <span className="text-industrial-ink-muted flex items-center gap-1.5">
              <Database className="h-3.5 w-3.5" aria-hidden="true" />
              Index
            </span>
            <span className="font-mono text-industrial-ink-secondary">
              {health ? `${health.documents_count ?? 0} docs · ${health.chunks_count ?? 0} chunks` : '—'}
            </span>
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <main className="flex-1 flex flex-col overflow-hidden min-w-0">
        <header className="border-b border-industrial-border bg-industrial-surface px-6 py-3 flex flex-wrap items-center justify-between gap-4 shrink-0 z-10">
          {/* Mode indicator badge */}
          <div className="flex items-center gap-3">
            <div
              className={`inline-flex items-center gap-2 px-2.5 py-1 rounded-sm border text-xs font-medium ${
                apiOk === true
                  ? 'bg-industrial-ok-soft border-emerald-200 text-emerald-800'
                  : apiOk === false
                    ? 'bg-industrial-danger-soft border-red-200 text-red-800'
                    : 'bg-industrial-warn-soft border-amber-200 text-amber-800'
              }`}
            >
              <span
                className={`h-2 w-2 rounded-full ${
                  apiOk === true
                    ? 'bg-industrial-ok'
                    : apiOk === false
                      ? 'bg-industrial-danger'
                      : 'bg-industrial-warn'
                }`}
                aria-hidden="true"
              />
              <span id="api-status" aria-live="polite" className="font-mono text-[11px]">
                {apiOk === true
                  ? isLocalRag
                    ? 'Local RAG · Hybrid BM25+FAISS'
                    : 'Offline Fixtures Mode'
                  : apiOk === false
                    ? t('status.offline', { defaultValue: 'API Offline' })
                    : t('status.checking', { defaultValue: 'Connecting...' })}
              </span>
            </div>
          </div>

          {/* RBAC Role Switcher + Language */}
          <div className="flex items-center gap-3">
            <div
              className="flex items-center gap-1.5 bg-industrial-elevated p-1 rounded-sm border border-industrial-border"
              role="group"
              aria-label={t('rbac.role_switcher', { defaultValue: 'Active RBAC Role' })}
            >
              <span className="flex items-center gap-1 px-2 text-[11px] font-semibold uppercase tracking-wider text-industrial-ink-muted">
                <Shield className="h-3.5 w-3.5 text-industrial-accent" aria-hidden="true" />
                <span className="hidden sm:inline">RBAC:</span>
              </span>
              {ROLES.map((r) => {
                const selected = role === r.id
                return (
                  <button
                    key={r.id}
                    type="button"
                    onClick={() => onRoleChange(r.id)}
                    aria-pressed={selected}
                    className={`px-2.5 py-1 text-xs font-medium rounded-xs transition-all ${
                      selected
                        ? 'bg-industrial-surface text-industrial-ink shadow-sm border border-industrial-border-strong'
                        : 'text-industrial-ink-muted hover:text-industrial-ink'
                    }`}
                  >
                    {t(`roles.${r.id}`, { defaultValue: r.label })}
                  </button>
                )
              })}
            </div>

            <LanguageSwitcher />
          </div>
        </header>

        <div className="flex-1 overflow-y-auto p-6 md:p-8">
          <div className="max-w-6xl mx-auto">
            {view === 'dashboard' && (
              <Dashboard role={role} health={health} apiOk={apiOk} onNavigate={onNavigate} />
            )}
            {view === 'documents' && <Documents role={role} />}
            {view === 'retrieval' && <Retrieval role={role} />}
          </div>
        </div>
      </main>
    </div>
  )
}

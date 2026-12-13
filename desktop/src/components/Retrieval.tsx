import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  FileText,
  Search,
  ShieldAlert,
  ShieldCheck,
} from 'lucide-react'
import {
  genbaAnalyze,
  isApiError,
  type GenbaAnalyzeResponse,
  type GenbaApiError,
  type UserRole,
} from '@/services/api'

type RetrievalProps = {
  role: UserRole
}

export const Retrieval = ({ role }: RetrievalProps): JSX.Element => {
  const { t } = useTranslation()
  const [query, setQuery] = useState('')
  const [topK, setTopK] = useState(5)
  const [response, setResponse] = useState<GenbaAnalyzeResponse | null>(null)
  const [expandedCitations, setExpandedCitations] = useState<Record<number, boolean>>({})
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const handleRun = async (e: React.FormEvent): Promise<void> => {
    e.preventDefault()
    if (!query.trim()) return
    setLoading(true)
    setError(null)
    setExpandedCitations({})
    try {
      const res = await genbaAnalyze(query, topK, role, 'mixed')
      setResponse(res)
    } catch (err) {
      if (isApiError(err)) {
        setError((err as GenbaApiError).message)
      } else if (err instanceof Error) {
        setError(err.message)
      } else {
        setError(String(err))
      }
    } finally {
      setLoading(false)
    }
  }

  const toggleCitation = (rank: number): void => {
    setExpandedCitations((prev) => ({
      ...prev,
      [rank]: !prev[rank],
    }))
  }

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4">
        <div>
          <h1 className="text-xl font-bold text-industrial-ink tracking-tight">
            {t('retrieval.title', { defaultValue: 'Evidence-Grounded Q&A' })}
          </h1>
          <p className="text-sm text-industrial-ink-secondary mt-0.5">
            {t('retrieval.subtitle', {
              defaultValue: 'Hybrid BM25 + FAISS retrieval and local LLM synthesis under role',
            })}{' '}
            <span className="font-mono font-semibold text-industrial-ink uppercase">
              {role}
            </span>
          </p>
        </div>
      </div>

      {/* Query Form */}
      <form onSubmit={handleRun} className="panel panel-body space-y-4">
        <div className="grid grid-cols-1 md:grid-cols-12 gap-4 items-end">
          <div className="md:col-span-8">
            <label className="label" htmlFor="rag-query-input">
              {t('retrieval.query', { defaultValue: 'Technical Question' })}
            </label>
            <input
              id="rag-query-input"
              type="text"
              className="input"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder={t('retrieval.query_placeholder', {
                defaultValue: 'Ask a question about equipment specs, maintenance, or procedures…',
              })}
            />
          </div>
          <div className="md:col-span-2">
            <label className="label" htmlFor="rag-topk-input">
              {t('retrieval.top_k', { defaultValue: 'Top K' })}
            </label>
            <input
              id="rag-topk-input"
              type="number"
              className="input mono-digit"
              value={topK}
              onChange={(e) => setTopK(Math.min(20, Math.max(1, parseInt(e.target.value, 10) || 5)))}
              min="1"
              max="20"
            />
          </div>
          <div className="md:col-span-2">
            <button type="submit" className="btn btn-primary w-full py-2.5" disabled={loading}>
              <Search className="h-4 w-4" aria-hidden="true" />
              {loading
                ? t('retrieval.running', { defaultValue: 'Analyzing…' })
                : t('retrieval.run', { defaultValue: 'Ask RAG' })}
            </button>
          </div>
        </div>
      </form>

      {/* Error */}
      {error && (
        <div className="panel panel-body flex items-start gap-3 border-red-200 bg-industrial-danger-soft">
          <ShieldAlert className="h-5 w-5 text-industrial-danger shrink-0 mt-0.5" aria-hidden="true" />
          <div>
            <div className="text-xs font-semibold uppercase tracking-wider text-red-900">
              {t('retrieval.error_title', { defaultValue: 'Request Failed' })}
            </div>
            <p className="text-sm text-red-800 mt-0.5">{error}</p>
          </div>
        </div>
      )}

      {/* Result */}
      {response && (
        <div className="space-y-5">
          {/* Answer / Abstention Card */}
          {response.abstention ? (
            <div className="panel border-amber-300 bg-industrial-warn-soft overflow-hidden">
              <div className="px-5 py-3.5 border-b border-amber-200 flex flex-wrap items-center justify-between gap-2 bg-amber-100/60">
                <div className="flex items-center gap-2">
                  <AlertTriangle className="h-4 w-4 text-industrial-warn" aria-hidden="true" />
                  <span className="text-xs font-bold uppercase tracking-wider text-amber-900">
                    {t('retrieval.abstention_title', {
                      defaultValue: 'Abstention · Insufficient Data',
                    })}
                  </span>
                </div>
                <span className="px-2 py-0.5 rounded-xs text-[11px] font-mono font-semibold bg-amber-200/80 text-amber-950">
                  NO HALLUCINATION GUARD
                </span>
              </div>
              <div className="p-5 space-y-2">
                <p className="text-sm font-medium text-amber-950 leading-relaxed">
                  {response.answer}
                </p>
                <p className="text-xs text-amber-800">
                  {t('retrieval.abstention_hint', {
                    defaultValue:
                      'No matching evidence was found within the documents accessible to your current RBAC role.',
                  })}
                </p>
              </div>
            </div>
          ) : (
            <div className="panel overflow-hidden">
              <div className="px-5 py-3.5 border-b border-industrial-border flex flex-wrap items-center justify-between gap-2 bg-industrial-surface">
                <div className="flex items-center gap-2">
                  <CheckCircle2 className="h-4 w-4 text-industrial-ok" aria-hidden="true" />
                  <span className="text-xs font-semibold uppercase tracking-wider text-industrial-ink">
                    {t('retrieval.answer_title', { defaultValue: 'Evidence-Grounded Answer' })}
                  </span>
                </div>
                <div className="flex items-center gap-2">
                  <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-xs text-[11px] font-mono bg-industrial-ok-soft text-emerald-800 border border-emerald-200">
                    <ShieldCheck className="h-3 w-3" aria-hidden="true" />
                    {response.retrieved_chunks}{' '}
                    {t('retrieval.chunks_used', { defaultValue: 'chunks' })}
                  </span>
                  <span className="px-2 py-0.5 rounded-xs text-[11px] font-mono bg-industrial-elevated text-industrial-ink-secondary uppercase">
                    {role}
                  </span>
                </div>
              </div>
              <div className="p-5">
                <div className="text-sm text-industrial-ink leading-relaxed whitespace-pre-wrap">
                  {response.answer}
                </div>
              </div>
            </div>
          )}

          {/* Citations */}
          {response.citations && response.citations.length > 0 && (
            <div className="panel overflow-hidden">
              <div className="px-5 py-3.5 border-b border-industrial-border flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <FileText className="h-4 w-4 text-industrial-accent" aria-hidden="true" />
                  <span className="panel-title">
                    {t('retrieval.citations_title', { defaultValue: 'Source Citations' })}
                  </span>
                </div>
                <span className="text-xs font-mono text-industrial-ink-muted">
                  {response.citations.length}{' '}
                  {t('retrieval.sources_count', { defaultValue: 'sources' })}
                </span>
              </div>

              <div className="divide-y divide-industrial-border">
                {response.citations.map((cit) => {
                  const isOpen = !!expandedCitations[cit.rank]
                  const fullText = cit.content || cit.content_snippet
                  return (
                    <div key={`${cit.rank}_${cit.source}_${cit.chunk_index}`} className="p-4">
                      <button
                        type="button"
                        onClick={() => toggleCitation(cit.rank)}
                        className="w-full text-left flex items-start justify-between gap-4 group"
                      >
                        <div className="flex items-start gap-3 min-w-0">
                          <span className="inline-flex items-center justify-center px-2 py-0.5 rounded-xs bg-industrial-accent-soft text-industrial-accent border border-blue-200 text-xs font-mono font-semibold shrink-0">
                            [{cit.rank}]
                          </span>
                          <div className="min-w-0">
                            <div className="text-sm font-medium text-industrial-ink group-hover:text-industrial-accent transition-colors truncate">
                              {cit.source}
                            </div>
                            <div className="text-xs font-mono text-industrial-ink-muted mt-0.5 flex flex-wrap items-center gap-3">
                              <span>
                                {t('retrieval.chunk_label', { defaultValue: 'Chunk' })} #{cit.chunk_index}
                              </span>
                              {cit.page > 0 && (
                                <span>
                                  {t('retrieval.page_label', { defaultValue: 'Page' })} {cit.page}
                                </span>
                              )}
                              {typeof cit.score === 'number' && (
                                <span className="mono-digit">
                                  score: {cit.score.toFixed(4)}
                                </span>
                              )}
                            </div>
                            {!isOpen && (
                              <p className="text-xs text-industrial-ink-secondary mt-2 line-clamp-2">
                                {cit.content_snippet}
                              </p>
                            )}
                          </div>
                        </div>
                        <span className="inline-flex items-center gap-1 text-xs font-medium text-industrial-ink-muted group-hover:text-industrial-ink shrink-0 mt-0.5">
                          {isOpen ? (
                            <>
                              {t('retrieval.hide_fragment', { defaultValue: 'Hide' })}
                              <ChevronUp className="h-4 w-4" aria-hidden="true" />
                            </>
                          ) : (
                            <>
                              {t('retrieval.show_fragment', { defaultValue: 'Expand' })}
                              <ChevronDown className="h-4 w-4" aria-hidden="true" />
                            </>
                          )}
                        </span>
                      </button>

                      {isOpen && (
                        <div className="mt-3 ml-10 p-3.5 rounded-sm bg-industrial-elevated border border-industrial-border text-xs text-industrial-ink leading-relaxed whitespace-pre-wrap font-mono">
                          {fullText}
                        </div>
                      )}
                    </div>
                  )
                })}
              </div>
            </div>
          )}

          {/* Evidence Gaps */}
          {response.gaps && response.gaps.length > 0 && !response.abstention && (
            <div className="panel panel-body bg-industrial-elevated/50">
              <div className="text-xs font-semibold uppercase tracking-wider text-industrial-ink-muted mb-2">
                {t('retrieval.gaps_title', { defaultValue: 'Coverage Notes' })}
              </div>
              <ul className="space-y-1 text-xs text-industrial-ink-secondary list-disc list-inside">
                {response.gaps.map((g, idx) => (
                  <li key={idx}>{g.description}</li>
                ))}
              </ul>
            </div>
          )}
        </div>
      )}
    </div>
  )
}

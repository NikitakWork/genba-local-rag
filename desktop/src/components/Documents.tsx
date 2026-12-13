import { useCallback, useEffect, useRef, useState } from 'react'
import { useTranslation } from 'react-i18next'
import {
  CheckCircle2,
  FileText,
  Lock,
  RefreshCw,
  ShieldAlert,
  Upload,
} from 'lucide-react'
import {
  genbaListDocuments,
  genbaUploadDocument,
  type GenbaDocumentItem,
  type UserRole,
} from '@/services/api'

type DocumentsProps = {
  role: UserRole
}

const ROLE_BADGE: Record<string, string> = {
  operator: 'bg-slate-100 text-slate-700 border-slate-200',
  technician: 'bg-blue-50 text-blue-700 border-blue-200',
  administrator: 'bg-emerald-50 text-emerald-700 border-emerald-200',
}

export const Documents = ({ role }: DocumentsProps): JSX.Element => {
  const { t } = useTranslation()
  const fileInputRef = useRef<HTMLInputElement | null>(null)
  const [docs, setDocs] = useState<GenbaDocumentItem[]>([])
  const [loading, setLoading] = useState(true)
  const [uploading, setUploading] = useState(false)
  const [uploadRole, setUploadRole] = useState<UserRole>(role)
  const [uploadNotice, setUploadNotice] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    setUploadRole(role)
  }, [role])

  const loadDocuments = useCallback(async (): Promise<void> => {
    setLoading(true)
    setError(null)
    try {
      const items = await genbaListDocuments(5000, role)
      setDocs(items)
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setLoading(false)
    }
  }, [role])

  useEffect(() => {
    void loadDocuments()
  }, [loadDocuments])

  const handleFiles = async (files: FileList | null): Promise<void> => {
    if (!files || files.length === 0) return
    setUploading(true)
    setError(null)
    setUploadNotice(null)
    try {
      const uploadedNames: string[] = []
      for (const file of Array.from(files)) {
        const res = await genbaUploadDocument(file, uploadRole)
        uploadedNames.push(`${res.filename} (${res.chunks} chunks, ${res.role})`)
      }
      setUploadNotice(
        t('documents.upload_success', {
          defaultValue: `Indexed: ${uploadedNames.join(', ')}`,
        }),
      )
      await loadDocuments()
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setUploading(false)
      if (fileInputRef.current) {
        fileInputRef.current.value = ''
      }
    }
  }

  const handleDrop = (e: React.DragEvent<HTMLDivElement>): void => {
    e.preventDefault()
    void handleFiles(e.dataTransfer.files)
  }

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4">
        <div>
          <h1 className="text-xl font-bold text-industrial-ink tracking-tight">
            {t('documents.title', { defaultValue: 'Document Index' })}
          </h1>
          <p className="text-sm text-industrial-ink-secondary mt-0.5">
            {t('documents.subtitle', {
              defaultValue: 'Documents visible to active RBAC role',
            })}{' '}
            <span className="font-mono font-semibold text-industrial-ink uppercase">
              ({role})
            </span>
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <div className="flex items-center gap-2 bg-industrial-surface border border-industrial-border rounded-sm px-2.5 py-1.5">
            <Lock className="h-3.5 w-3.5 text-industrial-ink-muted" aria-hidden="true" />
            <span className="text-xs text-industrial-ink-muted">
              {t('documents.access_level', { defaultValue: 'Access level:' })}
            </span>
            <select
              value={uploadRole}
              onChange={(e) => setUploadRole(e.target.value as UserRole)}
              className="text-xs font-medium bg-transparent text-industrial-ink focus:outline-none"
              aria-label={t('documents.access_level', { defaultValue: 'Document access level' })}
            >
              <option value="operator">operator</option>
              <option value="technician">technician</option>
              <option value="administrator">administrator</option>
            </select>
          </div>

          <button
            type="button"
            className="btn btn-primary"
            disabled={uploading}
            onClick={() => fileInputRef.current?.click()}
          >
            <Upload className="h-4 w-4" aria-hidden="true" />
            {uploading
              ? t('documents.uploading', { defaultValue: 'Indexing...' })
              : t('documents.upload', { defaultValue: 'Upload Document' })}
          </button>

          <button
            type="button"
            className="btn btn-ghost"
            onClick={() => void loadDocuments()}
            disabled={loading}
            title={t('documents.refresh', { defaultValue: 'Refresh' })}
          >
            <RefreshCw className={`h-4 w-4 ${loading ? 'animate-spin' : ''}`} aria-hidden="true" />
          </button>
        </div>
      </div>

      <input
        ref={fileInputRef}
        type="file"
        accept=".pdf,.txt,.csv,.xlsx,.xls"
        className="hidden"
        onChange={(e) => {
          void handleFiles(e.target.files)
        }}
      />

      {/* Drop Zone */}
      <div
        className="drop-zone"
        role="button"
        tabIndex={0}
        onClick={() => fileInputRef.current?.click()}
        onKeyDown={(e) => {
          if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault()
            fileInputRef.current?.click()
          }
        }}
        onDragOver={(e) => e.preventDefault()}
        onDrop={handleDrop}
      >
        <Upload className="h-7 w-7 text-industrial-accent mb-2.5" aria-hidden="true" />
        <p className="text-sm font-medium text-industrial-ink">
          {t('documents.drop', {
            defaultValue: 'Drag and drop a technical document here, or click to browse',
          })}
        </p>
        <p className="text-xs text-industrial-ink-muted mt-1">
          {t('documents.supported', {
            defaultValue: 'PDF, TXT, CSV, XLSX · Automatically chunked & indexed into BM25 + FAISS',
          })}
        </p>
      </div>

      {uploadNotice && (
        <div className="panel panel-body flex items-center gap-2.5 border-emerald-200 bg-industrial-ok-soft">
          <CheckCircle2 className="h-4 w-4 text-industrial-ok shrink-0" aria-hidden="true" />
          <span className="text-xs font-medium text-emerald-900">{uploadNotice}</span>
        </div>
      )}

      {error && (
        <div className="panel panel-body flex items-center gap-2.5 border-red-200 bg-industrial-danger-soft">
          <ShieldAlert className="h-4 w-4 text-industrial-danger shrink-0" aria-hidden="true" />
          <span className="text-xs font-medium text-red-900">{error}</span>
        </div>
      )}

      {/* Documents Table */}
      <div className="panel overflow-hidden">
        <div className="px-5 py-3.5 border-b border-industrial-border flex items-center justify-between bg-industrial-surface">
          <span className="text-xs font-semibold uppercase tracking-wider text-industrial-ink-secondary">
            {t('documents.table_title', { defaultValue: 'Indexed Corpus' })}
          </span>
          <span className="text-xs font-mono text-industrial-ink-muted">
            {docs.length} {t('documents.visible_count', { defaultValue: 'accessible' })}
          </span>
        </div>
        <div className="overflow-x-auto">
          <table className="table">
            <thead>
              <tr>
                <th>{t('documents.name', { defaultValue: 'Document' })}</th>
                <th className="w-36">{t('documents.status', { defaultValue: 'Index Status' })}</th>
                <th className="w-32">{t('documents.role', { defaultValue: 'RBAC Role' })}</th>
                <th className="w-36">{t('documents.type', { defaultValue: 'Format' })}</th>
                <th className="w-40">{t('documents.ingested', { defaultValue: 'Ingested' })}</th>
              </tr>
            </thead>
            <tbody>
              {!loading && docs.length === 0 && (
                <tr>
                  <td colSpan={5} className="text-center text-industrial-ink-muted py-10 text-sm">
                    {t('documents.empty', {
                      defaultValue: 'No documents accessible for this role yet.',
                    })}
                  </td>
                </tr>
              )}
              {docs.map((d) => (
                <tr key={d.doc_id} className="hover:bg-industrial-elevated/40 transition-colors">
                  <td>
                    <div className="flex items-center gap-2.5">
                      <FileText className="h-4 w-4 text-industrial-ink-muted shrink-0" aria-hidden="true" />
                      <div className="min-w-0">
                        <div className="font-medium text-industrial-ink truncate">
                          {d.filename}
                        </div>
                        <div className="text-[11px] font-mono text-industrial-ink-muted">
                          {d.doc_id}
                        </div>
                      </div>
                    </div>
                  </td>
                  <td>
                    <span className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-xs text-[11px] font-medium bg-industrial-ok-soft text-emerald-800 border border-emerald-200">
                      <span className="h-1.5 w-1.5 rounded-full bg-industrial-ok" aria-hidden="true" />
                      {t('documents.indexed_badge', { defaultValue: 'BM25 + FAISS' })}
                    </span>
                  </td>
                  <td>
                    <span
                      className={`inline-flex items-center px-2 py-0.5 rounded-xs text-[11px] font-mono font-medium uppercase border ${
                        ROLE_BADGE[d.role] ?? ROLE_BADGE.operator
                      }`}
                    >
                      {d.role}
                    </span>
                  </td>
                  <td className="text-industrial-ink-muted font-mono text-xs">{d.mime_type}</td>
                  <td className="text-industrial-ink-secondary text-xs font-mono mono-digit">
                    {d.extracted_at ? d.extracted_at.slice(0, 19).replace('T', ' ') : '—'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  )
}

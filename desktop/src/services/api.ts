export const API_BASE_URL = 'http://127.0.0.1:8003'

export type UserRole = 'operator' | 'technician' | 'administrator'
export const DEFAULT_ROLE: UserRole = 'operator'

export interface GenbaApiError extends Error {
  status?: number
}

export function isApiError(err: unknown): err is GenbaApiError {
  return err instanceof Error && 'status' in err
}

export interface GenbaHealthResponse {
  status: string
  service?: string
  version?: string
  mode?: 'local_rag' | 'offline' | string
  retrieval?: string
  llm_model?: string
  embedding_model?: string
  documents_count?: number
  chunks_count?: number
}

export interface GenbaRetrieveResult {
  id: string
  score: number
  source: string
  snippet: string
  metadata: Record<string, unknown>
}

export interface GenbaRetrieveResponse {
  results: GenbaRetrieveResult[]
}

export interface GenbaCitation {
  rank: number
  source: string
  document_id?: string
  page: number
  chunk_index: number
  score?: number
  content: string
  content_snippet: string
}

export interface GenbaGap {
  question: string
  description: string
  suggested_sources: string[]
}

export interface GenbaAnalyzeResponse {
  question: string
  language: string
  abstention: boolean
  answer: string
  citations: GenbaCitation[]
  retrieved_chunks: number
  results: BackendSearchHit[]
  gaps: GenbaGap[]
  metadata: Record<string, unknown>
}

export interface GenbaDocumentItem {
  doc_id: string
  filename: string
  mime_type: string
  sha256: string
  extracted_at: string
  page_count: number
  role: string
}

export interface GenbaUploadResponse {
  document_id: string
  filename: string
  mime_type: string
  sha256: string
  chunks: number
  role: string
  status: string
}

export interface BackendSearchHit {
  rank: number
  score: number
  chunk: {
    content: string
    chunk_index: number
    metadata: Record<string, unknown>
  }
  document: {
    doc_id: string
    filename: string
    mime_type?: string
    role: string
  }
}

interface BackendSearchResponse {
  query: string
  language: string
  role: string
  results: BackendSearchHit[]
  total_found: number
  abstention: boolean
}

export async function genbaHealth(timeoutMs: number = 3000): Promise<GenbaHealthResponse> {
  const res = await fetch(`${API_BASE_URL}/api/v1/health`, {
    signal: AbortSignal.timeout(timeoutMs),
  })
  if (!res.ok) {
    const err = new Error(`Genba API error: ${res.status}`) as GenbaApiError
    err.status = res.status
    throw err
  }
  return res.json()
}

export async function genbaRetrieve(
  query: string,
  topK: number,
  timeoutMs: number = 10000,
  role: UserRole = DEFAULT_ROLE,
): Promise<GenbaRetrieveResponse> {
  const res = await fetch(
    `${API_BASE_URL}/api/v1/search?q=${encodeURIComponent(query)}&k=${topK}`,
    {
      headers: { 'X-Role': role },
      signal: AbortSignal.timeout(timeoutMs),
    },
  )
  if (!res.ok) {
    const err = new Error(`Genba API error: ${res.status}`) as GenbaApiError
    err.status = res.status
    throw err
  }
  const data = (await res.json()) as BackendSearchResponse
  return {
    results: (data.results ?? []).map((item) => ({
      id: `${item.document.doc_id}_${item.chunk.chunk_index}_${item.rank}`,
      score: item.score,
      source: item.document.filename || item.document.doc_id,
      snippet: item.chunk.content,
      metadata: {
        ...item.chunk.metadata,
        doc_id: item.document.doc_id,
        role: item.document.role,
        mime_type: item.document.mime_type,
      },
    })),
  }
}

export async function genbaAnalyze(
  question: string,
  topK: number = 5,
  role: UserRole = DEFAULT_ROLE,
  language: string = 'mixed',
  timeoutMs: number = 90000,
): Promise<GenbaAnalyzeResponse> {
  const form = new FormData()
  form.append('question', question)
  form.append('k', String(topK))
  form.append('language', language)

  const res = await fetch(`${API_BASE_URL}/api/v1/analyze`, {
    method: 'POST',
    headers: { 'X-Role': role },
    body: form,
    signal: AbortSignal.timeout(timeoutMs),
  })
  if (!res.ok) {
    let detail = `Genba API error: ${res.status}`
    try {
      const body = (await res.json()) as { detail?: string }
      if (body.detail) detail = body.detail
    } catch {
      // ignore json parse error
    }
    const err = new Error(detail) as GenbaApiError
    err.status = res.status
    throw err
  }
  return res.json()
}

export async function genbaListDocuments(
  timeoutMs: number = 5000,
  role: UserRole = DEFAULT_ROLE,
): Promise<GenbaDocumentItem[]> {
  const res = await fetch(`${API_BASE_URL}/api/v1/documents`, {
    headers: { 'X-Role': role },
    signal: AbortSignal.timeout(timeoutMs),
  })
  if (!res.ok) {
    const err = new Error(`Genba API error: ${res.status}`) as GenbaApiError
    err.status = res.status
    throw err
  }
  const data = (await res.json()) as { documents?: GenbaDocumentItem[] }
  return data.documents ?? []
}

export async function genbaUploadDocument(
  file: File,
  role: UserRole = DEFAULT_ROLE,
  timeoutMs: number = 30000,
): Promise<GenbaUploadResponse> {
  const form = new FormData()
  form.append('file', file)
  const res = await fetch(`${API_BASE_URL}/api/v1/documents`, {
    method: 'POST',
    headers: { 'X-Role': role },
    body: form,
    signal: AbortSignal.timeout(timeoutMs),
  })
  if (!res.ok) {
    let detail = `Genba upload error: ${res.status}`
    try {
      const body = (await res.json()) as { detail?: string }
      if (body.detail) detail = body.detail
    } catch {
      // ignore
    }
    const err = new Error(detail) as GenbaApiError
    err.status = res.status
    throw err
  }
  return res.json()
}

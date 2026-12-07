const BASE = '/api'

async function parse(res) {
  let data = null
  try { data = await res.json() } catch { /* non-JSON body */ }
  if (!res.ok) {
    const d = data?.detail ?? data
    const msg = (typeof d === 'string' ? d : d?.error || d?.message || d?.answer) || `Request failed (${res.status})`
    throw new Error(msg)
  }
  return data
}

export async function uploadPdf(file) {
  const form = new FormData()
  form.append('file', file)
  return parse(await fetch(`${BASE}/uploadpdf`, { method: 'POST', body: form }))
}

function ask(path, query, pdfUuid) {
  const body = { query }
  if (pdfUuid) body.pdf_uuid = pdfUuid
  return fetch(`${BASE}${path}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  }).then(parse)
}

export const askTraditional = (q, id) => ask('/answer/traditional', q, id)
export const askHybrid = (q, id) => ask('/answer/hybrid', q, id)

// { reachable, ok, problems, warnings }. "ok" means everything (MongoDB + both keys) is set up correctly.
export async function checkHealth() {
  try {
    const res = await fetch(`${BASE}/health`)
    if (!res.ok) return { reachable: false, ok: false, problems: [], warnings: [] }
    const h = await res.json().catch(() => ({}))
    return { reachable: true, ok: h.overall_health !== false, problems: h.problems || [], warnings: h.warnings || [] }
  } catch {
    return { reachable: false, ok: false, problems: [], warnings: [] }
  }
}

export async function listDocuments() {
  return (await parse(await fetch(`${BASE}/documents`))).documents
}

export async function deleteDocument(id) {
  return parse(await fetch(`${BASE}/documents/${id}`, { method: 'DELETE' }))
}

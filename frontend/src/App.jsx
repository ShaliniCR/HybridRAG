import { useEffect, useRef, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { HybridFlow, TraditionalFlow } from './Flow'
import { SAMPLES, SAMPLE_DOC } from './samples'
import { askHybrid, askTraditional, checkHealth, deleteDocument, listDocuments, uploadPdf } from './api'

const PANES = [
  { key: 'trad', title: 'Traditional RAG', sub: 'Vector search → one LLM call' },
  { key: 'hybrid', title: 'Hybrid AI RAG', sub: 'Agent picks: table query · document search · both' },
]

function Answer({ a, question, pane }) {
  if (!a) return null
  if (a.loading) return <div className="msg bot typing">Thinking…</div>
  return (
    <div className={`msg bot ${a.error ? 'err' : ''}`}>
      <div className="atext md"><ReactMarkdown remarkPlugins={[remarkGfm]}>{a.text}</ReactMarkdown></div>
      {!a.error && (
        <details className="flow-toggle">
          <summary>How was this answered?</summary>
          {pane === 'hybrid' ? <HybridFlow question={question} answer={a} /> : <TraditionalFlow question={question} answer={a} />}
        </details>
      )}
    </div>
  )
}

export default function App() {
  const [docs, setDocs] = useState([])
  const [activeId, setActiveId] = useState(null) // null = all documents
  const [turns, setTurns] = useState([]) // { q, trad, hybrid }
  const [input, setInput] = useState('')
  const [uploading, setUploading] = useState(false)
  const [online, setOnline] = useState(null)
  const [health, setHealth] = useState(null) // { reachable, ok, problems, warnings }
  const [notice, setNotice] = useState(null)
  const [theme, setTheme] = useState(() => {
    try { return localStorage.getItem('hybridrag.theme') === 'dark' ? 'dark' : 'light' } catch { return 'light' }
  })
  // Document bar: open or collapsed to a slim rail. Remembered; defaults to collapsed on narrow windows.
  const [sideOpen, setSideOpen] = useState(() => {
    try {
      const saved = localStorage.getItem('hybridrag.side')
      if (saved) return saved === 'open'
    } catch { /* ignore */ }
    return window.innerWidth >= 1100
  })
  const [samplesOpen, setSamplesOpen] = useState(true) // closes itself after the first question to give the answers room
  const fileRef = useRef(null)
  const endRefs = useRef({})

  useEffect(() => {
    document.documentElement.dataset.theme = theme
    try { localStorage.setItem('hybridrag.theme', theme) } catch { /* ignore */ }
  }, [theme])

  useEffect(() => {
    try { localStorage.setItem('hybridrag.side', sideOpen ? 'open' : 'closed') } catch { /* ignore */ }
  }, [sideOpen])

  async function refreshDocs() {
    try {
      const list = await listDocuments()
      setDocs(list.map((d) => ({ id: d.pdf_uuid, name: d.filename, tables: d.table_count })))
    } catch { /* backend or MongoDB offline: keep current list */ }
  }

  useEffect(() => {
    let alive = true
    const tick = async () => {
      const h = await checkHealth()
      if (alive) { setHealth(h); setOnline(h.reachable) }
    }
    tick()
    const id = setInterval(tick, 10000)
    return () => { alive = false; clearInterval(id) }
  }, [])

  useEffect(() => { refreshDocs() }, [online])

  useEffect(() => {
    PANES.forEach((p) => endRefs.current[p.key]?.scrollIntoView({ behavior: 'smooth' }))
  }, [turns])

  const activeDoc = docs.find((d) => d.id === activeId)
  const busy = turns.some((t) => t.trad?.loading || t.hybrid?.loading)

  async function onFiles(e) {
    const files = [...e.target.files]
    e.target.value = ''
    for (const file of files) {
      setUploading(true)
      setNotice(null)
      try {
        const r = await uploadPdf(file)
        await refreshDocs()
        setActiveId(r.pdf_uuid)
      } catch (err) {
        setNotice(`Upload failed for ${file.name}: ${err.message}`)
      }
    }
    setUploading(false)
  }

  async function removeDoc(id) {
    try {
      await deleteDocument(id)
      if (activeId === id) setActiveId(null)
      await refreshDocs()
    } catch (err) {
      setNotice(`Delete failed: ${err.message}`)
    }
  }

  function patch(idx, key, value) {
    setTurns((ts) => ts.map((t, i) => (i === idx ? { ...t, [key]: value } : t)))
  }

  function send(e) {
    e.preventDefault()
    ask(input)
  }

  function ask(text) {
    const q = text.trim()
    if (!q || busy) return
    setInput('')
    setSamplesOpen(false)
    const idx = turns.length
    setTurns((ts) => [...ts, { q, trad: { loading: true }, hybrid: { loading: true } }])
    const done = (key) => (r) => patch(idx, key, { text: r.answer, error: !r.success, sources: r.sources, trace: r.trace, timings: r.timings, mongo: r.mongo, llmIo: r.llm_io, llmTrace: r.llm_trace, usage: r.usage })
    const fail = (key) => (err) => patch(idx, key, { text: err.message, error: true })
    askTraditional(q, activeId).then(done('trad')).catch(fail('trad'))
    askHybrid(q, activeId).then(done('hybrid')).catch(fail('hybrid'))
  }

  return (
    <div className="app">
      <aside className={`sidebar ${sideOpen ? '' : 'collapsed'}`}>
        <div className="brand">
          <i />
          <span className="brand-name">Shalini's HybridRAG</span>
          <button
            type="button"
            className="collapse-btn"
            onClick={() => setSideOpen((o) => !o)}
            title={sideOpen ? 'Collapse document bar' : 'Show documents'}
            aria-label={sideOpen ? 'Collapse document bar' : 'Show documents'}
            aria-expanded={sideOpen}
          >
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
              <path d={sideOpen ? 'M15 5l-7 7 7 7' : 'M9 5l7 7-7 7'} />
            </svg>
          </button>
        </div>
        <div className="side-head">
          <span>Documents</span>
          <button className="icon-btn" title="Upload PDF" onClick={() => fileRef.current?.click()} disabled={uploading}>
            {uploading ? '…' : '+'}
          </button>
          <input ref={fileRef} type="file" accept="application/pdf" multiple hidden onChange={onFiles} />
        </div>
        <ul className="doc-list">
          <li className={`doc ${activeId === null ? 'active' : ''}`} onClick={() => setActiveId(null)}>
            <span className="doc-name">All documents</span>
          </li>
          {docs.map((d) => (
            <li key={d.id} className={`doc ${activeId === d.id ? 'active' : ''}`} onClick={() => setActiveId(d.id)} title={`${d.name} · ${d.tables} tables`}>
              <span className="doc-name">{d.name}</span>
              {SAMPLE_DOC.match.test(d.name) && (
                <a
                  className="doc-link"
                  href={SAMPLE_DOC.url}
                  target="_blank"
                  rel="noopener noreferrer"
                  title="Open the original PDF"
                  aria-label="Open the original PDF"
                  onClick={(e) => e.stopPropagation()}
                >
                  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
                    <path d="M14 4h6v6M20 4l-9 9M18 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h5" />
                  </svg>
                </a>
              )}
              <button className="x" title="Delete document" onClick={(e) => { e.stopPropagation(); removeDoc(d.id) }}>×</button>
            </li>
          ))}
          {docs.length === 0 && <li className="empty">No documents yet. Click + to upload a PDF.</li>}
        </ul>
      </aside>

      <main className="main">
        <header className="top">
          <div>
            <h1>Traditional RAG <b>vs</b> Hybrid AI RAG</h1>
            <p className="scope">Asking: {activeDoc ? activeDoc.name : 'all documents'}</p>
          </div>
          <div className="top-right">
            <span
              className={`status ${online === null ? '' : online && health?.ok ? 'ok' : 'down'}`}
              title={[...(health?.problems || []), ...(health?.warnings || [])].join('\n') || undefined}
            >
              {online === null ? 'checking…' : !online ? 'backend offline' : health?.ok ? 'backend online' : 'setup problem'}
            </span>
            <button
              type="button"
              className="theme-btn"
              onClick={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}
              title={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
              aria-label="Toggle dark mode"
            >
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                <path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z" />
              </svg>
            </button>
          </div>
        </header>

        {online && health && (health.problems.length > 0 || health.warnings.length > 0) && (
          <div className={`setup-banner ${health.problems.length ? 'bad' : 'warn'}`} role="status">
            <strong>{health.problems.length ? 'Fix your setup:' : 'Heads up:'}</strong>
            <ul>{[...health.problems, ...health.warnings].map((m) => <li key={m}>{m}</li>)}</ul>
          </div>
        )}
        {notice && <div className="notice" onClick={() => setNotice(null)}>{notice}</div>}

        <div className="panes">
          {PANES.map((p) => (
            <section key={p.key} className="pane">
              <div className="pane-head">
                <strong>{p.title}</strong>
                <span>{p.sub}</span>
              </div>
              <div className="chat">
                {turns.length === 0 && <div className="hint">Ask a question: both pipelines answer it side by side.</div>}
                {turns.map((t, i) => (
                  <div key={i} className="turn">
                    <div className="msg user">{t.q}</div>
                    <Answer a={t[p.key]} question={t.q} pane={p.key} />
                  </div>
                ))}
                <div ref={(el) => { endRefs.current[p.key] = el }} />
              </div>
            </section>
          ))}
        </div>

        <details className="samples" open={samplesOpen} onToggle={(e) => setSamplesOpen(e.currentTarget.open)}>
          <summary>
            Sample questions <span>(for the FIFA World Cup PDF) · click to ask both pipelines</span>
            <a className="view-link" href={SAMPLE_DOC.url} target="_blank" rel="noopener noreferrer" onClick={(e) => e.stopPropagation()}>
              View the PDF ↗
            </a>
          </summary>
          <div className="sample-groups">
            {SAMPLES.map((g) => (
              <div key={g.type} className="sample-group">
                <div className={`sample-label ${g.type}`}>{g.label}<span> · {g.hint}</span></div>
                <div className="sample-chips">
                  {g.questions.map((q) => (
                    <button key={q} type="button" className={`sample ${g.type}`} disabled={busy} onClick={() => ask(q)}>{q}</button>
                  ))}
                </div>
              </div>
            ))}
          </div>
        </details>

        <form className="composer" onSubmit={send}>
          <input value={input} onChange={(e) => setInput(e.target.value)} placeholder="Ask about your documents — sent to both pipelines…" />
          <button type="submit" disabled={busy || !input.trim()}>Send</button>
        </form>
      </main>
    </div>
  )
}

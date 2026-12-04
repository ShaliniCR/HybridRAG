// Full transparency view: what is retrieved from MongoDB, exactly what is sent to Claude, and what comes back.

const fmt = (ms) => (ms == null ? '' : ms >= 1000 ? `${(ms / 1000).toFixed(1)} s` : `${ms} ms`)
const pretty = (o) => JSON.stringify(o, null, 2)

function Node({ tone, icon, title, meta, children }) {
  return (
    <div className={`fnode ${tone}`}>
      <div className="fdot">{icon}</div>
      <div className="fbody">
        <div className="fhead">
          <span className="ftitle">{title}</span>
          {meta && <span className="fmeta">{meta}</span>}
        </div>
        {children}
      </div>
    </div>
  )
}

// Collapsible block of raw text/JSON, exactly as sent or received.
function Raw({ label, text, open = false, tone }) {
  const body = typeof text === 'string' ? text : pretty(text)
  return (
    <details className={`raw ${tone || ''}`} open={open}>
      <summary>{label} <span>· {body.length.toLocaleString()} chars</span></summary>
      <pre>{body}</pre>
    </details>
  )
}

// MongoDB operation, shown like a shell command.
function Op({ children, note }) {
  return (
    <div className="op">
      <div className="op-label">MongoDB</div>
      <pre>{children}</pre>
      {note && <div className="op-note">{note}</div>}
    </div>
  )
}

// The vector half of a search, as MongoDB ran it ($vectorSearch on Atlas, or the in-app fallback).
function VectorOp({ mg, step }) {
  const prefix = step ? `${step}) ` : ''
  if (mg.vector_pipeline) {
    return (
      <Op note={`${prefix}Atlas Vector Search: ${mg.num_candidates} nearest candidates considered, best ones kept (cosine similarity)`}>
        {`db.${mg.collection}.aggregate(\n${pretty(mg.vector_pipeline)}\n)`}
      </Op>
    )
  }
  return (
    <Op note={`${prefix}fallback: cosine-ranked ${mg.scanned ?? '?'} stored embeddings in the app (Atlas vector index not ready)`}>
      {`db.${mg.collection}.find(\n${pretty(mg.filter)},\n{ embedding: 1 }\n)`}
    </Op>
  )
}

function Chunk({ c, i, plain = false }) {
  const stored = {
    _id: { $oid: c.chunk_id },
    pdf_uuid: c.pdf_uuid,
    filename: c.filename,
    page: c.page,
    kind: c.kind,
    text: `<${(c.text || '').length} chars, shown above>`,
    embedding: `[${c.embedding_dims} floats, not shown]`,
  }
  const retrieval = [
    c.rank != null && `rank #${c.rank}`,
    c.score != null && `cosine ${c.score}`,
    c.vector_rank != null && `vector #${c.vector_rank}`,
    c.keyword_rank != null && `keyword #${c.keyword_rank}`,
    c.rrf != null && `RRF ${c.rrf}`,
  ].filter(Boolean)
  return (
    <details className="chunk">
      <summary>
        <b>#{i + 1}</b> · p.{c.page}{!plain && <> <span className={`kind ${c.kind}`}>{c.kind}</span></>}
        {retrieval.length > 0 && <span className="cmeta">{retrieval.join(' · ')}</span>}
        <span className="cprev">{(c.text || '').replace(/\s+/g, ' ').slice(0, 110)}…</span>
      </summary>
      <div className="cbody">
        <div className="clabel">Full chunk text ({(c.text || '').length} chars)</div>
        <pre className="ctext">{c.text}</pre>
        <div className="clabel">As stored in MongoDB ({c.collection || 'hrag_chunks'})</div>
        <pre className="cjson">{pretty(stored)}</pre>
      </div>
    </details>
  )
}

function Rows({ rows, total }) {
  if (!rows?.length) return <div className="fnote">No rows returned.</div>
  const cols = [...new Set(rows.flatMap((r) => Object.keys(r)))]
  const cell = (v) => (v && typeof v === 'object' ? JSON.stringify(v) : String(v ?? ''))
  return (
    <div className="mini-wrap tall">
      <table className="mini">
        <thead><tr>{cols.map((c) => <th key={c}>{c === '_id' ? 'group (_id)' : c}</th>)}</tr></thead>
        <tbody>{rows.map((r, i) => <tr key={i}>{cols.map((c) => <td key={c}>{cell(r[c])}</td>)}</tr>)}</tbody>
      </table>
      <div className="fnote">{total} row{total === 1 ? '' : 's'} returned</div>
    </div>
  )
}

const tok = (a, b, cached) => (a != null ? `${a} in${cached ? ` (${cached} cached)` : ''} · ${b ?? 0} out tokens` : null)

export function routeOf(trace) {
  const t = new Set((trace || []).map((s) => s.tool))
  if (t.has('query_table') && t.has('search_documents')) return { key: 'hybrid', label: 'Hybrid question · table + text' }
  if (t.has('query_table')) return { key: 'data', label: 'Data question · table query' }
  if (t.has('search_documents')) return { key: 'text', label: 'Text question · document search' }
  return { key: 'none', label: 'Answered directly' }
}

/* ───────────── right pane: the agent ───────────── */
export function HybridFlow({ question, answer }) {
  const trace = answer.trace || []
  const msgs = answer.llmTrace || []
  const system = msgs.find((m) => m.role === 'system')
  const toolMsgs = msgs.filter((m) => m.role === 'tool')
  const turns = msgs.filter((m) => m.role === 'assistant')
  let toolIdx = 0
  let turnNo = 0
  const u = answer.usage
  const cachedTotal = msgs.reduce((n, m) => n + (m.cache_read || 0), 0)

  const nodes = []
  nodes.push(
    <Node key="q" tone="q" icon="?" title="Your question"><div className="fquote">{question}</div></Node>,
    <Node key="sent" tone="llm" icon="↑" title="Sent to Claude" meta={u?.model}>
      <div className="fnote">Claude receives the system instructions (including the catalog of extracted tables) and your question, plus the two tool definitions.</div>
      {system && <Raw label="System prompt" text={system.content} />}
      <Raw label="User message" text={question} open />
    </Node>,
  )

  msgs.forEach((m, mi) => {
    if (m.role !== 'assistant') return
    turnNo += 1
    const calls = m.tool_calls || []
    if (calls.length) {
      nodes.push(
        <Node key={`t${mi}`} tone="llm" icon="↓" title={`Claude replied (turn ${turnNo}): wants tools`} meta={tok(m.input_tokens, m.output_tokens, m.cache_read)}>
          {m.text && <div className="fthought">“{m.text}”</div>}
          <Raw label="Raw tool request(s)" text={calls} open />
        </Node>,
      )
      calls.forEach(() => {
        const s = trace[toolIdx]
        const back = toolMsgs[toolIdx]
        toolIdx += 1
        if (!s) return
        if (s.tool === 'query_table') {
          nodes.push(
            <Node key={`s${toolIdx}`} tone="table" icon="▦" title="Table query" meta={[s.table, fmt(s.ms)].filter(Boolean).join(' · ')}>
              <Op note={`runs on ${s.collection}; validated read-only, result capped at 100 rows`}>
                {`db.${s.collection}.aggregate(\n${pretty(s.executed_pipeline || s.args?.pipeline)}\n)`}
              </Op>
              {s.error ? <div className="ferr">MongoDB / guard error: {s.error} (Claude retries with a fix)</div>
                : <><div className="fnote">MongoDB returned:</div><Rows rows={s.rows} total={s.row_count} /></>}
              {back && <Raw label="Sent back to Claude (tool result)" text={back.content} tone="back" />}
            </Node>,
          )
        } else {
          const mg = s.mongo || {}
          nodes.push(
            <Node key={`s${toolIdx}`} tone="search" icon="⌕" title="Document search" meta={[`top ${s.args?.top_k ?? 5}`, fmt(s.ms)].join(' · ')}>
              <div className="fnote">Query written by Claude:</div>
              <div className="fquote">{s.args?.query}</div>
              <VectorOp mg={mg} step="1" />
              <Op note={`2) ${mg.keyword_hits ?? 0} keyword hits, then both rankings are fused (RRF) → top ${s.passages?.length ?? 0}`}>
                {`db.${mg.collection}.find(\n${pretty(mg.keyword_query)}\n).sort({ score: { $meta: "textScore" } })`}
              </Op>
              <div className="fnote">MongoDB returned {s.passages?.length ?? 0} chunk{s.passages?.length === 1 ? '' : 's'} (click to expand):</div>
              {(s.passages || []).map((c, j) => <Chunk key={j} c={{ ...c, collection: mg.collection }} i={j} />)}
              {back && <Raw label="Sent back to Claude (tool result)" text={back.content} tone="back" />}
            </Node>,
          )
        }
      })
    } else {
      nodes.push(
        <Node key={`f${mi}`} tone="llm" icon="↓" title={`Claude replied (turn ${turnNo}): final answer`} meta={tok(m.input_tokens, m.output_tokens, m.cache_read)}>
          <Raw label="Raw response" text={m.text} open />
        </Node>,
      )
    }
  })

  if (!msgs.length) nodes.push(<Node key="x" tone="llm" icon="↓" title="Claude replied"><div className="fnote">No conversation trace available.</div></Node>)
  nodes.push(
    <Node key="a" tone="a" icon="✓" title="Answer shown"
      meta={[u && `total ${u.input_tokens} in${cachedTotal ? ` (${cachedTotal} cached)` : ''} · ${u.output_tokens} out tokens`, answer.timings?.total_ms && fmt(answer.timings.total_ms)].filter(Boolean).join(' · ')} />,
  )
  return <div className="flow">{nodes}</div>
}

/* ───────────── left pane: traditional RAG ───────────── */
export function TraditionalFlow({ question, answer }) {
  const src = answer.sources || []
  const io = answer.llmIo
  const mg = answer.mongo || {}
  return (
    <div className="flow">
      <Node tone="q" icon="?" title="Your question"><div className="fquote">{question}</div></Node>
      <Node tone="search" icon="⌕" title="Embed question + search MongoDB" meta={fmt(answer.timings?.retrieve_ms)}>
        <div className="fnote">The question is embedded with Gemini, then MongoDB finds the most similar chunks. Nothing else: no tools, no keyword search.</div>
        <VectorOp mg={mg} />
        <div className="fnote">MongoDB returned {src.length} chunk{src.length === 1 ? '' : 's'} (click to expand):</div>
        {src.map((c, j) => <Chunk key={j} c={{ ...c, collection: mg.collection }} i={j} plain />)}
      </Node>
      <Node tone="llm" icon="↑" title="Sent to Claude" meta={io && `${io.model} · ${io.input_tokens} input tokens`}>
        <div className="fnote">
          Claude sees <b>only these {src.length} chunks</b>. Anything in the other chunks is invisible to it, so counts and totals that need the whole document can be incomplete.
        </div>
        {io && <Raw label="System prompt" text={io.system} />}
        {io && <Raw label="User message (the chunks + your question)" text={io.prompt} />}
      </Node>
      <Node tone="llm" icon="↓" title="Claude returned" meta={[io && `${io.output_tokens} output tokens`, fmt(answer.timings?.llm_ms)].filter(Boolean).join(' · ')}>
        {io && <Raw label="Raw response" text={io.response} open />}
      </Node>
      <Node tone="a" icon="✓" title="Answer shown"
        meta={[io && `total ${io.input_tokens} in · ${io.output_tokens} out tokens`,
          answer.timings && fmt((answer.timings.retrieve_ms || 0) + (answer.timings.llm_ms || 0))].filter(Boolean).join(' · ')} />
    </div>
  )
}

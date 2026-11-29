import { useRef, useState } from 'react'
import { FileText, Sparkles, UploadCloud, X } from 'lucide-react'
import { useNavigate } from 'react-router-dom'
import { Button, Card, DataState, Field, PageTitle } from '../components/ui'
import { api, integration } from '../services/api'
import { useRemote } from '../services/useRemote'

const MAX_FILE = 10 * 1024 * 1024
const MAX_TOTAL = 32 * 1024 * 1024

function documentIssue(files) {
  if (files.length > 12) return 'Select up to 12 source documents.'
  if (files.some(file => !/\.(pdf|txt|md|csv)$/i.test(file.name))) return 'Use PDF, TXT, MD, or CSV documents.'
  if (files.some(file => !file.size || file.size > MAX_FILE)) return 'Each document must be nonempty and at most 10 MB.'
  if (files.reduce((total, file) => total + file.size, 0) > MAX_TOTAL) return 'Document uploads must total at most 32 MB.'
  if (new Set(files.map(file => file.name.toLowerCase())).size !== files.length) return 'Document filenames must be unique.'
  return null
}

const fileKey = file => JSON.stringify([file.name, file.size, file.lastModified])

export default function Builder() {
  const [files, setFiles] = useState([])
  const [dragging, setDragging] = useState(false)
  const picker = useRef(null)
  const health = useRemote(api.health)
  const navigate = useNavigate()
  const [submission, setSubmission] = useState(null)

  const fileError = documentIssue(files)

  async function generate(event) {
    event.preventDefault()
    if (!health.data?.execution_enabled || !files.length || fileError || submission?.pending) return
    const fields = new FormData(event.currentTarget)
    const number = key => fields.get(key) ? Number(fields.get(key)) : null
    const body = new FormData()
    body.set('config', JSON.stringify({
      name: fields.get('name'), brief: fields.get('brief'),
      min_cases: number('minimumEvaluations'), max_iters: number('maximumIterations'),
      runtime_seconds: number('runtimeBudget'), max_llm_calls: number('requestBudget'),
      max_tokens: number('tokenBudget'), request_timeout: number('requestTimeout'),
      judge_mode: fields.get('judgeMode'), structured_citations: fields.get('structuredCitations') === 'on',
    }))
    files.forEach(file => body.append('documents', file))
    setSubmission({ pending: true })
    try {
      const run = await api.create(body)
      navigate('/workspace/history/' + encodeURIComponent(run.id))
    } catch (error) {
      setSubmission({ error: error.message })
    }
  }

  const reason = health.loading ? 'Checking API availability.'
    : health.error ? integration.reason
    : !health.data?.execution_enabled ? 'Factory execution is disabled on the API.'
    : !files.length ? 'Add at least one source document.' : fileError

  function addFiles(incoming) {
    setFiles(current => [...new Map([...current, ...incoming].map(file => [fileKey(file), file])).values()])
  }

  return <>
    <PageTitle title="Agent Builder" description="Define your agent, attach its source material, and configure the factory run." />
    <form className="split builder" onSubmit={generate}>
      <div className="stack">
        <Card title="Agent definition">
          <div className="stack">
            <Field label="Run name"><input name="name" required maxLength={80} placeholder="e.g. Policy assistant" /></Field>
            <Field label="Natural language brief"><textarea name="brief" rows={6} required maxLength={6000} placeholder="Describe what the agent should answer, who will use it, and when it should defer." /></Field>
          </div>
        </Card>
        <Card title="Source documents" description="Attach up to 12 PDF, TXT, MD, or CSV files, with a 10 MB limit per file.">
          <input type="file" ref={picker} hidden multiple accept=".pdf,.txt,.md,.csv" onChange={event => {
            addFiles(event.target.files)
            event.target.value = ''
          }} />
          <button type="button" className={'dropzone' + (dragging ? ' dragging' : '')} onClick={() => picker.current?.click()}
            onDragOver={event => { event.preventDefault(); setDragging(true) }}
            onDragLeave={() => setDragging(false)}
            onDrop={event => {
              event.preventDefault()
              setDragging(false)
              addFiles(event.dataTransfer.files)
            }}>
            <UploadCloud size={25} /><strong>Choose documents</strong><span>or drag and drop them here</span>
          </button>
          <p className="sr-only" role="status">{files.length} documents selected</p>
          {fileError && <DataState error={fileError} />}
          {files.length > 0 && <ul className="file-list">{files.map(file => <li key={fileKey(file)}>
            <FileText size={18} aria-hidden="true" /><span>{file.name}</span>
            <Button variant="icon" aria-label={'Remove ' + file.name} onClick={() => setFiles(current => current.filter(item => fileKey(item) !== fileKey(file)))}><X size={17} /></Button>
          </li>)}</ul>}
        </Card>
      </div>
      <div className="stack">
        <Card title="Run configuration">
          <div className="stack">
            <label className="check"><input type="checkbox" name="interactiveIntake" disabled /><span><strong>Interactive intake</strong><small>Available through the CLI terminal.</small></span></label>
            <label className="check"><input type="checkbox" name="humanApproval" disabled /><span><strong>Human approval checkpoint</strong><small>Available through the CLI terminal.</small></span></label>
            <Field label="Minimum evaluation count"><input type="number" name="minimumEvaluations" min={20} max={160} step={1} defaultValue={20} required /></Field>
            <Field label="Judge mode"><select name="judgeMode" defaultValue="deterministic"><option value="deterministic">Deterministic</option><option value="llm">LLM-grounded</option></select></Field>
            <label className="check"><input type="checkbox" name="structuredCitations" /><span><strong>Structured citations</strong><small>Require a structured response with evidence references.</small></span></label>
            <Field label="Maximum optimization iterations"><input type="number" name="maximumIterations" min={0} max={3} step={1} defaultValue={1} required /></Field>
          </div>
        </Card>
        <Card title="Resource budgets" description="Leave blank to use backend defaults.">
          <div className="stack">
            <Field label="Runtime budget (seconds)"><input type="number" name="runtimeBudget" min={1} max={86400} step={1} placeholder="Backend default" /></Field>
            <Field label="Request budget"><input type="number" name="requestBudget" min={1} step={1} placeholder="Backend default" /></Field>
            <Field label="Request timeout (seconds)"><input type="number" name="requestTimeout" min={0.1} max={3600} step={0.1} placeholder="120" /></Field>
            <Field label="Token budget"><input type="number" name="tokenBudget" min={1} step={1} placeholder="Backend default" /></Field>
          </div>
        </Card>
        <div className="action-box"><Button variant="primary" type="submit" disabled={Boolean(reason || submission?.pending)} aria-describedby={reason ? "generate-reason" : undefined}><Sparkles size={17} /> {submission?.pending ? 'Submitting?' : 'Generate Agent'}</Button>{reason && <p id="generate-reason">{reason}</p>}
          <DataState error={submission?.error} /></div>
      </div>
    </form>
  </>
}
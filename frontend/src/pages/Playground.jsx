import { useCallback, useEffect, useRef, useState } from 'react'
import Markdown from 'react-markdown'
import { Copy, FileText, LoaderCircle, MessageSquare, Send, Trash2 } from 'lucide-react'
import { Button, Card, DataState, Empty, Field, PageTitle, Status } from '../components/ui'
import { api } from '../services/api'
import { artifact } from '../services/artifactViews'
import { useRemote } from '../services/useRemote'

const EMPTY = []

function Evidence({ chunks }) {
  return <div className="stack">{chunks.map(chunk => <details key={chunk.chunk_id} className="chat-evidence">
    <summary>{chunk.doc_id}{chunk.page != null ? ' · Page ' + chunk.page : ''} <small>{chunk.chunk_id}</small></summary>
    <p className="chat-passage">{chunk.text}</p>
  </details>)}</div>
}

function ResponseEvidence({ response }) {
  const chunks = response?.retrieved_evidence ?? EMPTY
  const sources = response?.sources ?? EMPTY
  const tools = response?.tool_calls ?? EMPTY
  const issues = response?.validation_issues ?? EMPTY
  return <div className="stack">
    <Card title="Source citations">
      {sources.length ? <div className="stack">{sources.map(source => {
        const passages = chunks.filter(chunk => chunk.doc_id === source)
        return <section className="citation-card" key={source}>
          <h3><FileText size={16} /> {source}</h3>
          {passages.length > 0 && <Evidence chunks={passages} />}
        </section>
      })}</div> : <Empty icon={FileText} title="No cited sources">{response ? 'The runner returned no citations for this answer.' : 'Select a response to inspect its citations.'}</Empty>}
    </Card>
    {chunks.some(chunk => !sources.includes(chunk.doc_id)) && <Card title="Other retrieved evidence" description="Passages retrieved for this question.">
      <Evidence chunks={chunks.filter(chunk => !sources.includes(chunk.doc_id))} />
    </Card>}
    {tools.length > 0 && <Card title="Tool execution">
      <div className="stack">{tools.map((tool, index) => <details key={index} className="chat-evidence">
        <summary>{tool.name}</summary>
        <pre className="artifact-pre">{JSON.stringify({ arguments: tool.arguments, result: tool.result }, null, 2)}</pre>
      </details>)}</div>
    </Card>}
    {issues.length > 0 && <Card title="Citation validation issues">
      <ul className="event-list">{issues.map((issue, index) => <li key={index}>
        <strong>{(issue.reason ?? 'Unknown issue').replaceAll('_', ' ')}</strong>
        {issue.id && <p>Evidence ID {issue.id}</p>}{issue.claim && <p>{issue.claim}</p>}
      </li>)}</ul>
    </Card>}
  </div>
}

export default function Playground() {
  const list = useRemote(api.runs)
  const agents = (list.data ?? []).filter(run => run.agent_available)
  const [agentId, setAgentId] = useState('')
  const [drafts, setDrafts] = useState({})
  const [threads, setThreads] = useState({})
  const [inspected, setInspected] = useState(null)
  const [copyStatus, setCopyStatus] = useState('')
  const request = useRef(null)
  const nextId = useRef(0)
  const transcript = useRef(null)
  const health = useRemote(api.health)
  const loadAgent = useCallback(signal => agentId ? api.artifact(agentId, 'agent', signal) : Promise.resolve(null), [agentId])
  const details = useRemote(loadAgent)
  const definition = artifact(details.data)
  const conversation = threads[agentId] ?? EMPTY
  const last = conversation.at(-1)
  const processing = last?.pending === true
  const displayed = conversation.find(turn => turn.id === inspected)?.response ?? conversation.findLast(turn => turn.response)?.response
  const draft = drafts[agentId] ?? ''
  const disabledReason = health.loading ? 'Checking API availability.'
    : health.error ? 'Connect the ForgeAI API to send a question.'
    : !health.data?.execution_enabled ? 'Model execution is disabled on the API.'
    : !agentId ? 'Select a saved agent.'
    : details.loading ? 'Loading the saved agent.'
    : !definition ? 'The saved agent definition is unavailable.' : null
  const canSend = !disabledReason && !processing && Boolean(draft.trim())

  useEffect(() => () => request.current?.abort(), [])
  useEffect(() => {
    if (conversation.length && transcript.current) transcript.current.scrollTop = transcript.current.scrollHeight
  }, [conversation])

  function updateDraft(value) {
    setDrafts(current => ({ ...current, [agentId]: value }))
  }

  async function send(event) {
    event.preventDefault()
    if (!canSend || request.current) return
    const question = draft.trim()
    const id = ++nextId.current
    const controller = new AbortController()
    request.current = controller
    updateDraft('')
    setInspected(null)
    setCopyStatus('')
    setThreads(current => ({ ...current, [agentId]: [...(current[agentId] ?? []), { id, question, pending: true }] }))
    let outcome
    try {
      outcome = { response: await api.chat(agentId, question, controller.signal) }
    } catch (failure) {
      outcome = { error: failure.message }
    } finally {
      request.current = null
    }
    if (!controller.signal.aborted) {
      setThreads(current => ({
        ...current, [agentId]: current[agentId].map(turn => turn.id === id ? { id, question, ...outcome } : turn),
      }))
    }
  }

  async function copy(text) {
    try {
      await navigator.clipboard.writeText(text)
      setCopyStatus('Response copied.')
    } catch {
      setCopyStatus('Clipboard access is unavailable. Select the response to copy it.')
    }
  }

  return <>
    <PageTitle title="Agent Playground" description="Test independent questions against a saved agent. Each request uses only the question you send." />
    <DataState loading={list.loading} error={list.error}>
      <div className="split">
        <div className="stack">
          <Card title="Conversation">
            <div className="chat-toolbar">
              <Field label="Agent"><select value={agentId} disabled={!agents.length || processing} onChange={event => {
                setAgentId(event.target.value)
                setInspected(null)
                setCopyStatus('')
              }}>
                <option value="">{agents.length ? 'Choose a saved agent' : 'No saved agents available'}</option>
                {agents.map(agent => <option key={agent.id} value={agent.id}>{agent.name}</option>)}
              </select></Field>
              <Button disabled={processing || (!draft && !conversation.length)} onClick={() => {
                setThreads(current => ({ ...current, [agentId]: [] }))
                setInspected(null)
                setCopyStatus('')
                updateDraft('')
              }}><Trash2 size={16} /> Clear conversation</Button>
            </div>
            {conversation.length ? <ol className="chat-transcript" ref={transcript} aria-label="Conversation">
              {conversation.map(turn => <li key={turn.id} className="chat-turn">
                <div className="chat-question"><strong>You</strong><p>{turn.question}</p></div>
                {turn.pending && <p className="feedback" role="status"><LoaderCircle size={17} className="animate-spin" /> Processing question…</p>}
                {turn.error && <DataState error={turn.error} />}
                {turn.response && <div className="chat-answer">
                  <div className="chat-response-header"><strong>Agent</strong>
                    {turn.response.refused === true && <Status>Refused</Status>}
                    {typeof turn.response.latency_ms === 'number' && <small>{(turn.response.latency_ms / 1000).toLocaleString(undefined, { maximumFractionDigits: 2 })} s</small>}
                  </div>
                  <article className="markdown"><Markdown disallowedElements={['img']}>{turn.response.answer}</Markdown></article>
                  <div className="chat-response-actions">
                    <Button aria-label="Copy response" onClick={() => copy(turn.response.answer)}><Copy size={15} /> Copy</Button>
                    <Button aria-pressed={displayed === turn.response} onClick={() => setInspected(turn.id)}>Inspect evidence</Button>
                  </div>
                </div>}
              </li>)}
            </ol> : <Empty icon={MessageSquare} title="No messages yet">Choose an agent and ask a question about its documents.</Empty>}
            <p role="status" className="action-note">{copyStatus}</p>
            <form className="stack" onSubmit={send}>
              <Field label="Message"><textarea rows={3} maxLength={2000} value={draft} onChange={event => updateDraft(event.target.value)}
                onKeyDown={event => {
                  if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
                    event.preventDefault()
                    if (canSend) event.currentTarget.form.requestSubmit()
                  }
                }} placeholder="Ask about a source document" /></Field>
              <div className="action-box">
                <Button variant="primary" type="submit" disabled={!canSend} aria-describedby="send-hint"><Send size={16} /> Send message</Button>
                <p id="send-hint" className="action-note">{disabledReason ?? 'Enter to send · Shift+Enter for a new line'}</p>
              </div>
            </form>
          </Card>
        </div>
        <div className="stack">
          {agentId && <Card title="Agent details">
            <DataState loading={details.loading} error={details.error}>
              {definition ? <div className="stack">
                <div><strong>{definition.name}</strong>{definition.version != null && <p className="action-note">Version {definition.version}</p>}</div>
                {definition.retrieval?.method && <p>Retrieval · {definition.retrieval.method}</p>}
                <p>Available tools · {definition.tools?.length ? definition.tools.join(', ') : 'None configured'}</p>
                {definition.system_prompt && <details className="chat-evidence"><summary>Saved instructions</summary><p className="chat-passage">{definition.system_prompt}</p></details>}
              </div> : <Empty title="Agent definition unavailable">Choose a run with a readable saved agent.</Empty>}
            </DataState>
          </Card>}
          <ResponseEvidence response={displayed} />
        </div>
      </div>
    </DataState>
  </>
}
import { useCallback, useState } from 'react'
import { Link, useParams, useSearchParams } from 'react-router-dom'
import { api } from '../services/api'
import { artifact, dateLabel, displayStatus, evaluationView, optimizationView, percent, resourceRows, runRows, scoreRows, unavailableNote } from '../services/artifactViews'
import { isActive, useRemote } from '../services/useRemote'
import { Button, Card, DataState, Empty, Field } from '../components/ui'
import { Overview, Pipeline } from './Factory'
import { HistoryPage, Reports } from './Workspace'

const listActive = runs => runs.some(isActive)
const bundleActive = bundle => isActive(bundle.run)

export function ConnectedOverview() {
  const state = useRemote(api.runs, listActive)
  return <Overview runs={runRows(state.data)} {...state} />
}

export function ConnectedHistory() {
  const state = useRemote(api.runs, listActive)
  return <HistoryPage runs={runRows(state.data)} {...state} />
}

export function RunView({ type, children, fixedId }) {
  const [params, setParams] = useSearchParams()
  const list = useRemote(api.runs, listActive)
  const id = fixedId ?? params.get('run') ?? list.data?.[0]?.id
  const read = useCallback(async signal => {
    if (!id) return {}
    const kinds = type === 'report' ? ['report', 'scorecard', 'optimization'] : [type]
    const [run, ...values] = await Promise.all([api.run(id, signal), ...kinds.map(kind => api.artifact(id, kind, signal))])
    return { run, ...Object.fromEntries(kinds.map((kind, index) => [kind, values[index]])) }
  }, [id, type])
  const state = useRemote(read, bundleActive)
  const data = state.data
  return <>
    {!fixedId && <Card>
      <div className="filters">
        <Field label="Run"><select value={id ?? ''} disabled={!list.data?.length} onChange={event => setParams({ run: event.target.value })}>
          {(!list.data?.length || !list.data.some(run => run.id === id)) && <option value={id ?? ''}>{id ?? 'No runs available'}</option>}
          {list.data?.map(run => <option key={run.id} value={run.id}>{run.name} · {displayStatus(run.status)}</option>)}
        </select></Field>
        <Button onClick={() => { list.refresh(); state.refresh() }}>Refresh</Button>
      </div>
      <DataState loading={list.loading} error={list.error} />
    </Card>}
    {children({ data, loading: state.loading, error: state.error, refresh: state.refresh, id })}
  </>
}

function PipelineContent({ data, loading, error, refresh, id, fixed }) {
  const [cancellation, setCancellation] = useState(null)
  const run = data?.run
  const raw = data?.events
  const events = raw?.events.map((event, index) => ({
    id: (event.timestamp ?? '') + ':' + index,
    timestamp: dateLabel(event.timestamp),
    message: event.message ?? [event.stage, event.status, event.error].filter(Boolean).join(' · '),
  })) ?? []
  const stages = {}
  const mapping = {
    'load docs and chunk': 'Document ingestion', intake: 'Intake', groundability: 'Groundability validation',
    'generate agent': 'Agent generation', 'generate and filter evaluations': 'Evaluation generation and QA',
    human_checkpoint: 'Human checkpoint', 'optimize agent': 'Evaluation and optimization', 'write report': 'Report generation',
  }
  for (const event of raw?.events ?? []) {
    if (mapping[event.stage] && event.status) stages[mapping[event.stage]] = { status: displayStatus(event.status) }
  }
  async function cancel() {
    setCancellation({ pending: true })
    try {
      await api.cancel(id)
      setCancellation(null)
      refresh()
    } catch (failure) {
      setCancellation({ error: failure.message })
    }
  }
  const requirements = artifact(run?.requirements)
  const agent = artifact(run?.agent)
  const brief = artifact(run?.brief)
  const runStatus = run && { ...run, status: displayStatus(run.status), stages, humanApproval: Boolean(stages['Human checkpoint']) }
  return <>
    <Pipeline run={runStatus} events={events} loading={loading} error={error} />
    {run && <>
      <Card title={run.name} description={run.reason ?? run.error ?? undefined}>
        <p className="action-note">Suite readiness {run.suite_ready == null ? 'unavailable' : run.suite_ready ? 'ready' : 'incomplete'} · Evaluation {displayStatus(run.evaluation_execution_status)}</p>
        <div className="filters">
          <Link className="text-link" to={'/workspace/evaluations?run=' + encodeURIComponent(id)}>Evaluations</Link>
          <Link className="text-link" to={'/workspace/optimization?run=' + encodeURIComponent(id)}>Optimization</Link>
          <Link className="text-link" to={'/workspace/reports?run=' + encodeURIComponent(id)}>Report</Link>
          {fixed && <Button onClick={refresh}>Refresh</Button>}
          {run.can_cancel && <Button disabled={cancellation?.pending} onClick={cancel}>Cancel run</Button>}
        </div>
        <DataState error={cancellation?.error} />
      </Card>
      {fixed && <Card title="Run artifacts">
        {brief && <><h3>Brief</h3><p>{brief}</p></>}
        {[['Requirements', requirements], ['Agent definition', agent]].map(([title, value]) => value &&
          <details key={title}><summary>{title}</summary><pre className="artifact-pre">{JSON.stringify(value, null, 2)}</pre></details>)}
        {!brief && !requirements && !agent && <Empty title="Run artifacts unavailable">Brief, requirements, and agent details appear as the run produces them.</Empty>}
        {unavailableNote(run.brief, run.requirements, run.agent) && <p role="status">Some artifacts are unreadable or still being written.</p>}
      </Card>}
      {artifact(raw?.output) && <Card title="Process output"><pre className="artifact-pre">{artifact(raw.output)}</pre></Card>}
      {raw?.state === 'unreadable' && <p role="status">The event log is currently unreadable.</p>}
    </>}
  </>
}

export function ConnectedPipeline() {
  const { runId } = useParams()
  return <RunView type="events" fixedId={runId}>{props => <PipelineContent {...props} key={props.id} fixed={Boolean(runId)} />}</RunView>
}

export function ReportView() {
  return <RunView type="report">{({ data, loading, error, id }) => {
    const card = artifact(data?.scorecard)
    const markdown = artifact(data?.report)
    const scores = scoreRows(data?.run?.scores).map(row => ({ ...row, value: percent(row.value / 100) }))
    return <Reports loading={loading} error={error} report={{
      markdown, scores,
      resources: resourceRows(artifact(data?.optimization?.resources) ?? card?.resource_usage),
      download: markdown != null && id ? api.download(id) : null,
      note: unavailableNote(data?.report, data?.scorecard),
    }} />
  }}</RunView>
}

export function connectedQuality(Page, type) {
  const transform = type === 'evaluations' ? evaluationView : optimizationView
  return function ConnectedQuality() {
    return <RunView type={type}>{({ data, loading, error, id }) =>
      <Page key={id} {...transform(data?.[type])} loading={loading} error={error} />
    }</RunView>
  }
}
import { Activity, Boxes, ClipboardCheck, FileText, GitBranch, ListChecks, Plus, ScrollText, ShieldCheck, SlidersHorizontal, Sparkles, Target } from 'lucide-react'
import { Link, useParams } from 'react-router-dom'
import { Card, DataState, Empty, PageTitle, Status } from '../components/ui'

const stages = [
  { title: 'Document ingestion', description: 'Read and index source files for retrieval.', icon: FileText },
  { title: 'Intake', description: 'Resolve missing details in the agent brief.', icon: ListChecks },
  { title: 'Groundability validation', description: 'Check which requirements the documents support.', icon: ShieldCheck },
  { title: 'Agent generation', description: 'Assemble the agent instructions and configuration.', icon: Boxes },
  { title: 'Evaluation generation and QA', description: 'Create evaluation cases, then verify their evidence and coverage.', icon: ClipboardCheck },
  { title: 'Human checkpoint', description: 'Pause for approval when enabled in the builder.', icon: Target, optional: true },
  { title: 'Evaluation and optimization', description: 'Judge the baseline and compare candidate revisions.', icon: SlidersHorizontal },
  { title: 'Report generation', description: 'Summarize the retained agent, evaluation results, and resource usage.', icon: ScrollText },
]

const metrics = [
  { title: 'Factory runs', icon: Activity },
  { title: 'Agents generated', icon: Boxes },
  { title: 'Evaluations recorded', icon: ClipboardCheck },
  { title: 'Latest final score', icon: Target },
]

export function Overview({ runs = [], data, loading, error }) {
  const values = [
    data ? runs.length : null,
    data ? runs.filter(run => run.agent_available).length : null,
    data && runs.some(run => typeof run.evaluationCount === 'number')
      ? runs.reduce((total, run) => total + (run.evaluationCount ?? 0), 0) : null,
    runs[0]?.score,
  ]
  return <>
    <PageTitle title="Overview" description="Your workspace for building and evaluating grounded AI agents." />
    <section className="hero">
      <div className="hero-copy">
        <h2>Build agents you<br className="hidden sm:block" /> can evaluate.</h2>
        <p>ForgeAI turns source documents and a natural language brief into an agent with a traceable evaluation and optimization workflow.</p>
        <Link to="/workspace/builder" className="button primary"><Plus size={18} /> Create agent</Link>
      </div>
      <div className="hero-art" aria-hidden="true"><div className="orbit orbit-outer" /><div className="orbit orbit-inner" /><div className="hero-mark"><Sparkles size={49} strokeWidth={1.35} /></div></div>
    </section>
    <div className="metrics">{metrics.map(({ title, icon: Icon }, index) => <Card key={title} className="metric">
      <div><span>{title}</span><Icon size={18} aria-hidden="true" /></div>
      <strong className={index === 3 && values[index] ? "overview-score" : undefined}>{values[index] ?? "\u2014"}</strong>
    </Card>)}</div>
    <div className="overview-grid">
      <Card title="Recent runs" description="Activity from your factory workspace.">
        <DataState loading={loading} error={error}>
          {runs.length ? <ul className="workflow-mini">{runs.slice(0, 5).map(run => <li key={run.id}>
            <Link className="text-link" to={'/workspace/history/' + encodeURIComponent(run.id)}>{run.name}</Link>
            <Status>{run.status}</Status>
          </li>)}</ul> : <Empty title="No runs available" icon={Activity}>Recorded runs will appear here.</Empty>}
        </DataState>
        <Link className="text-link" to="/workspace/history">View run history</Link>
      </Card>
      <Card title="Factory workflow" description="Follow an agent from source material to report.">
        <ol className="workflow-mini">{[
          ['Ground in source material', FileText], ['Generate an agent', Boxes],
          ['Evaluate and optimize', GitBranch], ['Review the report', ScrollText],
        ].map(([label, Icon]) => <li key={label}><span><Icon size={17} /></span>{label}</li>)}</ol>
        <Link className="text-link" to="/workspace/pipeline">View pipeline</Link>
      </Card>
    </div>
  </>
}

export function Pipeline({ run, events = [], loading, error }) {
  const { runId } = useParams()
  const visibleStages = stages.filter(stage => !stage.optional || run?.humanApproval || !run)
  return <>
    <PageTitle title={runId ? 'Run detail' : 'Pipeline Monitor'}
      description={runId ? 'Run reference ' + runId : 'Track each factory stage and inspect live events.'}
      action={<Status>{run?.status ?? 'No connected run'}</Status>} />
    <DataState loading={loading} error={error}>
      <div className="split">
        <Card title="Factory stages" description="Select a stage to see what it does.">
          <ol className="stages">{visibleStages.map(({ title, description, icon: Icon, optional }) => <li key={title}>
            <details>
              <summary>
                <span className="stage-icon"><Icon size={18} aria-hidden="true" /></span><strong>{title}</strong>
                <Status>{run?.stages?.[title]?.status ?? (optional && !run ? 'Optional' : 'Unavailable')}</Status>
              </summary>
              <p>{description}</p>
            </details>
          </li>)}</ol>
        </Card>
        <Card title="Live event log" description="Stage updates and checkpoint events appear here.">
          {events.length ? <ol className="event-list" aria-label="Run events">{events.map(event => <li key={event.id}><time>{event.timestamp}</time> {event.message}</li>)}</ol> :
            <Empty icon={Activity} title="No events available">Connect a run to view its event stream.</Empty>}
        </Card>
      </div>
    </DataState>
  </>
}
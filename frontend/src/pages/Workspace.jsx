import { lazy, useState } from 'react'
import { Download, FileText } from 'lucide-react'
import { Link } from 'react-router-dom'
import { Button, Card, DataState, DataTable, Empty, Filters, PageTitle, Status } from '../components/ui'

const Markdown = lazy(() => import('react-markdown'))

export function HistoryPage({ runs = [], loading, error }) {
  const [query, setQuery] = useState('')
  const [status, setStatus] = useState('')
  const options = [...new Set(runs.map(run => run.status).filter(Boolean))].sort()
  const rows = runs.filter(run => (!status || run.status === status) &&
    [run.id, run.name].some(value => String(value ?? '').toLowerCase().includes(query.trim().toLowerCase())))
  const columns = [
    { key: 'name', label: 'Run', render: run => <Link className="text-link" to={'/workspace/history/' + encodeURIComponent(run.id)}>{run.name ?? run.id}</Link> },
    { key: 'status', label: 'Status', render: run => <Status>{run.status ?? 'Unavailable'}</Status> },
    { key: 'date', label: 'Date' }, { key: 'evaluationCount', label: 'Evaluations' }, { key: 'score', label: 'Score' },
  ]

  return <>
    <PageTitle title="Run History" description="Find factory runs and open their pipeline details." />
    <Card title="Factory runs">
      <Filters query={query} setQuery={setQuery} filter={status} setFilter={setStatus} options={options} label="Run status" />
      <DataState loading={loading} error={error}>
        <DataTable columns={columns} rows={rows} emptyTitle={runs.length ? 'No matching runs' : 'No runs available'}
          emptyDescription={runs.length ? 'Change the search or status filter.' : 'Recorded factory runs will appear here when available.'} />
      </DataState>
    </Card>
  </>
}

export function Reports({ report, loading, error }) {
  return <>
    <PageTitle title="Reports" description="Read the generated report and review its scorecard and resource usage."
      action={report?.download
        ? <a className="button secondary" href={report.download}><Download size={16} /> Download report</a>
        : <Button disabled aria-describedby="download-reason"><Download size={16} /> Download report</Button>} />
    {!report?.download && <p className="action-note" id="download-reason">A generated report is required for download.</p>}
    {report?.note && <p role="status">{report.note}</p>}
    <DataState loading={loading} error={error}>
      <div className="split">
        <Card title="Run report">
          {report?.markdown ? <article className="markdown"><Markdown disallowedElements={["img"]}>{report.markdown}</Markdown></article> :
            <Empty title="No report available" icon={FileText}>Generated Markdown reports will appear here when the API supplies them.</Empty>}
        </Card>
        <div className="stack">
          {[
            ['Scorecard', report?.scores, 'No scores available', 'Baseline and final scores will appear when recorded.'],
            ['Resource usage', report?.resources, 'No usage available', 'Runtime, request, and token totals will appear when recorded.'],
          ].map(([title, entries, emptyTitle, description]) => <Card key={title} title={title}>
            {entries?.length ? <dl className="details">{entries.map(item => <div key={item.label}><dt>{item.label}</dt><dd>{item.value}</dd></div>)}</dl> :
              <Empty title={emptyTitle}>{description}</Empty>}
          </Card>)}
        </div>
      </div>
    </DataState>
  </>
}
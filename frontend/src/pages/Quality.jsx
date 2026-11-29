import { useState } from 'react'
import Chart from '../components/Charts'
import { Button, Card, DataState, DataTable, Empty, Filters, PageTitle } from '../components/ui'

export function Evaluations({ evaluations = [], scores = [], distribution = [], note, loading, error }) {
  const [query, setQuery] = useState('')
  const [category, setCategory] = useState('')
  const [selectedId, setSelectedId] = useState(null)
  const selected = evaluations.find(item => item.id === selectedId)
  const options = [...new Set(evaluations.map(item => item.category).filter(Boolean))].sort()
  const rows = evaluations.filter(item =>
    (!category || item.category === category) &&
    [item.question, item.answer, item.category].some(value => value?.toLowerCase().includes(query.trim().toLowerCase()) || !query.trim()),
  )
  const columns = [
    { key: 'question', label: 'Question', render: row => <button className="text-link" type="button" onClick={() => setSelectedId(row.id)}>{row.question}</button> },
    { key: 'category', label: 'Category' }, { key: 'status', label: 'Result' }, { key: 'score', label: 'Score' },
  ]

  return <>
    <PageTitle title="Evaluations" description="Compare baseline and final results, then inspect the evidence behind each evaluation." />
    {note && <p role="status">{note}</p>}
    <DataState loading={loading} error={error}>
      <div className="equal-grid">
        <Chart title="Baseline and final scores (%)" data={scores} />
        <Chart title="Category distribution" data={distribution} />
      </div>
      <Card title="Evaluation questions">
        <Filters query={query} setQuery={setQuery} filter={category} setFilter={setCategory} options={options} label="Category" />
        <DataTable columns={columns} rows={rows} emptyTitle={evaluations.length ? 'No matching evaluations' : 'No evaluations available'}
          emptyDescription={evaluations.length ? 'Change the search or category filter.' : 'Evaluation records will appear once the API supplies run results.'} />
      </Card>
      {selected && <Card title="Evaluation detail">
        <dl className="details">
          <dt>Question</dt><dd>{selected.question}</dd>
          <dt>Answer</dt><dd>{selected.answer ?? '—'}</dd>
          <dt>Expected facts</dt><dd>{selected.expectedFacts?.join(', ') || '—'}</dd>
          <dt>Citations</dt><dd>{selected.citations?.join(', ') || '—'}</dd>
          <dt>Failure reasons</dt><dd>{selected.failureReasons?.join(', ') || '—'}</dd>
        </dl>
        <Button onClick={() => setSelectedId(null)}>Close detail</Button>
      </Card>}
    </DataState>
  </>
}

export function Optimization({ iterations = [], changes = [], failures = [], resources = [], mode, note, loading, error }) {
  return <>
    <PageTitle title="Optimization" description="Review iteration scores, applied changes, and resource consumption." />
    {note && <p role="status">{note}</p>}
    <DataState loading={loading} error={error}>
      <div className="equal-grid">
        <Chart title="Iteration scores (%)" description={mode ? "Judge mode ? " + mode : "Historical judge mode may be unavailable."} data={iterations} />
        <Chart title="Failure categories" data={failures} />
      </div>
      <Card title="Changes applied" description="See which changes were kept or reverted.">
        <DataTable rows={changes} columns={[{ key: 'iteration', label: 'Iteration' }, { key: 'change', label: 'Change' }, { key: 'decision', label: 'Decision' }]}
          emptyTitle="No changes available" emptyDescription="Optimization decisions will appear when a run provides them." />
      </Card>
      <Card title="Resource consumption">
        {resources.length ? <dl className="details">{resources.map(resource => <div key={resource.label}><dt>{resource.label}</dt><dd>{resource.value}</dd></div>)}</dl> :
          <Empty title="No resource usage available">Runtime, requests, and token usage will appear when recorded.</Empty>}
      </Card>
    </DataState>
  </>
}
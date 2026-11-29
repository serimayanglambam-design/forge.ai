export const artifact = entry => entry?.state === 'available' ? entry.data : null
export const percent = value => typeof value === 'number' ? (value * 100).toLocaleString(undefined, { maximumFractionDigits: 1 }) + '%' : null
export const displayStatus = value => typeof value === 'string' ? value.replaceAll('_', ' ').replace(/^./, char => char.toUpperCase()) : 'Unavailable'
export const dateLabel = value => value ? new Date(value).toLocaleString() : null

export function unavailableNote(...entries) {
  return entries.some(entry => entry?.state === 'unreadable') ? 'Some artifacts are unreadable or still being written.' : null
}

const seriesLabels = {
  deterministic: 'Deterministic', llm_grounded_quality: 'LLM-grounded quality',
  optimization: 'Optimization', historical: 'Historical pass rate',
}

export function scoreRows(scores) {
  return Object.entries(scores?.series ?? {}).flatMap(([key, modes]) =>
    ['baseline', 'final'].filter(phase => typeof modes[phase] === 'number')
      .map(phase => ({ label: seriesLabels[key] + ' · ' + phase, value: modes[phase] * 100 })))
}

export function runRows(runs = []) {
  return runs.map(run => ({
    ...run,
    rawStatus: run.status,
    status: displayStatus(run.status),
    date: dateLabel(run.date),
    evaluationCount: run.evaluation_count,
    score: scoreRows(run.scores).filter(row => row.label.endsWith('final')).map(row =>
      row.label.replace(' · final', '') + ' ' + percent(row.value / 100)).join(' · ') || null,
  }))
}

export function evaluationView(data) {
  const cases = artifact(data?.cases) ?? []
  const baseline = artifact(data?.baseline_quality) ?? artifact(data?.baseline) ?? []
  const final = artifact(data?.final) ?? []
  const byId = rows => new Map(rows.filter(Boolean).map(row => [row.case_id, row]))
  const baselineMap = byId(baseline)
  const finalMap = byId(final)
  const categories = new Map()
  const evaluations = cases.filter(row => row?.id && typeof row.question === 'string').map(row => {
    const category = row.category ?? 'Unavailable'
    categories.set(category, (categories.get(category) ?? 0) + 1)
    const result = finalMap.get(row.id) ?? baselineMap.get(row.id)
    return {
      id: row.id, category, question: row.question, answer: result?.answer,
      expectedFacts: row.expected_key_facts ?? [], citations: result?.cited_sources ?? [],
      failureReasons: [result?.failure_category, result?.passed === false && result.notes].filter(Boolean),
      status: typeof result?.passed === 'boolean'
        ? (result.passed ? 'Passed' : 'Failed') + (finalMap.has(row.id) ? ' · final' : ' · baseline') : 'Unjudged',
      score: percent(result?.score),
    }
  })
  return {
    evaluations,
    scores: scoreRows(data?.scores),
    distribution: [...categories].map(([label, value]) => ({ label, value })),
    note: unavailableNote(data?.cases, data?.baseline, data?.baseline_quality, data?.final),
  }
}

export function resourceRows(data) {
  const labels = {
    elapsed_seconds: 'Runtime (seconds)', total_requests: 'Requests',
    actual_tokens: 'Measured tokens', estimated_tokens: 'Estimated tokens',
  }
  return Object.entries(labels).filter(([key]) => typeof data?.[key] === 'number')
    .map(([key, label]) => ({ label, value: data[key].toLocaleString() }))
}

export function optimizationView(data) {
  const card = artifact(data?.scorecard)
  const changes = artifact(data?.changes) ?? []
  const records = card?.iterations ?? changes
  const mode = data?.scores?.judge_mode
  const failures = Object.entries(card?.failure_counts ?? {}).map(([label, value]) => ({ label, value }))
  const iterations = records.filter(record => typeof (record?.pass_rate ?? record?.score_after) === 'number')
    .map(record => ({ label: record.iteration === 0 ? 'Baseline' : 'Iteration ' + record.iteration, value: (record.pass_rate ?? record.score_after) * 100 }))
  return {
    iterations, failures, mode,
    changes: records.filter(record => record?.iteration > 0).map(record => ({
      id: record.iteration, iteration: record.iteration,
      change: record.change_applied ?? record.change?.reason,
      decision: record.kept_status ?? (record.reverted === true ? 'Reverted' : record.reverted === false ? 'Kept' : null),
    })),
    resources: resourceRows(artifact(data?.resources) ?? card?.resource_usage),
    note: unavailableNote(data?.changes, data?.scorecard, data?.resources),
  }
}
const baseUrl = (import.meta.env.VITE_FORGEAI_API_URL || 'http://localhost:8000').replace(/\/$/, '')

export const integration = {
  ready: true,
  reason: 'Connect the ForgeAI API to enable this action.',
}

export async function request(path, { body, headers, timeoutMs, ...options } = {}) {
  const multipart = body instanceof FormData
  const deadline = AbortSignal.timeout(timeoutMs ?? (multipart ? 60000 : 12000))
  const signal = options.signal ? AbortSignal.any([options.signal, deadline]) : deadline
  const response = await fetch(baseUrl + path, {
    ...options, signal,
    headers: { ...(body && !multipart && { 'Content-Type': 'application/json' }), ...headers },
    body: body && !multipart ? JSON.stringify(body) : body,
  })
  const isJson = response.headers.get('content-type')?.includes('json')
  if (!response.ok) {
    const payload = isJson ? await response.json().catch(() => null) : null
    throw new Error(payload?.error?.message ?? 'ForgeAI API request failed (' + response.status + ').')
  }
  if (response.status === 204) return null
  return isJson ? response.json() : response.text()
}

const runPath = id => '/api/runs/' + encodeURIComponent(id)
export const api = {
  health: signal => request('/api/health', { signal }),
  runs: signal => request('/api/runs', { signal }),
  run: (id, signal) => request(runPath(id), { signal }),
  artifact: (id, kind, signal) => request(runPath(id) + '/' + kind, { signal }),
  create: (body, signal) => request('/api/runs', { method: 'POST', body, signal }),
  chat: (id, question, signal) => request(runPath(id) + '/chat', {
    method: 'POST', body: { question }, signal, timeoutMs: 65000,
  }),
  cancel: (id, signal) => request(runPath(id) + '/cancel', { method: 'POST', signal }),
  download: id => baseUrl + runPath(id) + '/report/download',
}
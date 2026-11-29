import { useEffect, useState } from 'react'

export function isActive(run) {
  return ['running', 'cancelling'].includes(run?.status) ||
    (run?.status === 'incomplete' && !run.api_owned && run.activity_recent)
}

const NEVER_POLL = () => false

export function useRemote(load, poll = NEVER_POLL) {
  const [version, setVersion] = useState(0)
  const [state, setState] = useState({ load, loading: true })

  useEffect(() => {
    const controller = new AbortController()
    let timer
    let attempts = 0

    async function refresh() {
      try {
        const data = await load(controller.signal)
        if (controller.signal.aborted) return
        setState({ load, data, loading: false })
        if (++attempts < 45 && poll(data)) timer = setTimeout(refresh, 3000)
      } catch (error) {
        if (!controller.signal.aborted) setState({ load, error: error.message, loading: false })
      }
    }

    refresh()
    return () => {
      controller.abort()
      clearTimeout(timer)
    }
  }, [load, poll, version])

  return { ...(state.load === load ? state : { loading: true }), refresh: () => setVersion(value => value + 1) }
}
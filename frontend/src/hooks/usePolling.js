import { useCallback, useEffect, useRef, useState } from 'react'

// Calls `fn` immediately and then every `interval` ms (pauses while the tab is hidden).
// Returns { data, error, loading, refresh, setData }.
export function usePolling(fn, interval = 0, deps = []) {
  const [data, setData] = useState(null)
  const [error, setError] = useState(null)
  const [loading, setLoading] = useState(true)
  const fnRef = useRef(fn)
  fnRef.current = fn
  const intervalRef = useRef(interval)
  intervalRef.current = interval

  const refresh = useCallback(async () => {
    try {
      const d = await fnRef.current()
      setData(d)
      setError(null)
      return d
    } catch (e) {
      setError(e)
      return null
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    let alive = true
    let timer
    const tick = async () => {
      if (!alive) return
      if (!document.hidden) await refresh()
      if (alive && intervalRef.current > 0) timer = setTimeout(tick, intervalRef.current)
    }
    tick()
    return () => {
      alive = false
      clearTimeout(timer)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [refresh, interval, ...deps])

  return { data, error, loading, refresh, setData }
}

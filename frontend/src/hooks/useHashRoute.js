import { useEffect, useState } from 'react'

// Tiny hash router: "#/live" -> "live". Works when the app is served from any path.
export function useHashRoute(defaultRoute = 'overview') {
  const read = () => window.location.hash.replace(/^#\/?/, '').split('?')[0] || defaultRoute
  const [route, setRoute] = useState(read)
  useEffect(() => {
    const onChange = () => setRoute(read())
    window.addEventListener('hashchange', onChange)
    return () => window.removeEventListener('hashchange', onChange)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])
  return route
}

export const navigate = (route) => {
  window.location.hash = `#/${route}`
}

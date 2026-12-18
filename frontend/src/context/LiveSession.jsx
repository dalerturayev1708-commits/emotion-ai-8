import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react'
import { wsUrl } from '../services/api'
import { useLocalStorage } from '../hooks/useLocalStorage'

// One live session for the whole app: the camera keeps running while you move
// between Live Detection, Analytics and Demo Mode. Frames are captured in the
// browser, sent to the backend over a WebSocket and analysed in memory only —
// nothing is recorded or stored on disk.

const LiveContext = createContext(null)
export const useLive = () => useContext(LiveContext)

export const LIVE_DEFAULTS = {
  smoothing: 0.6, // EMA factor (0 = raw model output)
  maxFps: 12, // frames sent per second (upper bound)
  captureWidth: 640, // width of frames sent to the backend
  jpegQuality: 0.8,
  mirror: true,
  uncertainBelow: 0.35, // show "uncertain" when the top probability is below this
  deviceId: '',
}

const HISTORY_CAP = 20000

function cameraErrorMessage(err) {
  const name = err?.name || ''
  if (name === 'NotAllowedError' || name === 'SecurityError')
    return 'Camera permission was denied. Allow camera access in the browser address bar and try again.'
  if (name === 'NotFoundError' || name === 'OverconstrainedError') return 'No camera was found (or the selected camera is unavailable).'
  if (name === 'NotReadableError') return 'The camera is being used by another application. Close it and try again.'
  if (!navigator.mediaDevices?.getUserMedia)
    return 'This browser cannot access the camera here. Open the app via http://localhost (not an IP address) or use HTTPS.'
  return `Could not start the camera: ${err?.message || name || 'unknown error'}`
}

export function LiveSessionProvider({ children }) {
  const [settings, updateSettings] = useLocalStorage('emotion8.live', LIVE_DEFAULTS)
  const [status, setStatus] = useState('idle') // idle | starting | running | error
  const [error, setError] = useState(null)
  const [devices, setDevices] = useState([])
  const [stream, setStream] = useState(null)
  const [hello, setHello] = useState(null)
  const [latest, setLatest] = useState(null)
  const [fps, setFps] = useState(0)
  const [tick, setTick] = useState(0)
  const [sessionStart, setSessionStart] = useState(null)

  const runningRef = useRef(false)
  const wsRef = useRef(null)
  const videoRef = useRef(null)
  const canvasRef = useRef(null)
  const streamRef = useRef(null)
  const lastSendRef = useRef(0)
  const stampsRef = useRef([])
  const historyRef = useRef([])
  const settingsRef = useRef(settings)
  settingsRef.current = settings

  const listDevices = useCallback(async () => {
    try {
      const all = await navigator.mediaDevices.enumerateDevices()
      setDevices(all.filter((d) => d.kind === 'videoinput'))
    } catch {
      setDevices([])
    }
  }, [])

  useEffect(() => {
    if (!navigator.mediaDevices?.enumerateDevices) return
    listDevices()
    navigator.mediaDevices.addEventListener?.('devicechange', listDevices)
    return () => navigator.mediaDevices.removeEventListener?.('devicechange', listDevices)
  }, [listDevices])

  const sendFrame = useCallback(() => {
    if (!runningRef.current) return
    const ws = wsRef.current
    const video = videoRef.current
    if (!ws || ws.readyState !== WebSocket.OPEN || !video || video.readyState < 2) {
      setTimeout(sendFrame, 100)
      return
    }
    const s = settingsRef.current
    const wait = Math.max(0, 1000 / s.maxFps - (performance.now() - lastSendRef.current))
    setTimeout(() => {
      if (!runningRef.current) return
      const vw = video.videoWidth || 640
      const vh = video.videoHeight || 480
      const w = Math.min(s.captureWidth, vw)
      const h = Math.round((vh / vw) * w)
      const canvas = canvasRef.current || (canvasRef.current = document.createElement('canvas'))
      canvas.width = w
      canvas.height = h
      canvas.getContext('2d').drawImage(video, 0, 0, w, h)
      canvas.toBlob(
        async (blob) => {
          if (!blob || !runningRef.current || ws.readyState !== WebSocket.OPEN) return
          lastSendRef.current = performance.now()
          ws.send(await blob.arrayBuffer())
        },
        'image/jpeg',
        s.jpegQuality,
      )
    }, wait)
  }, [])

  const handleResult = useCallback(
    (r) => {
      const now = performance.now()
      const stamps = stampsRef.current
      stamps.push(now)
      while (stamps.length && now - stamps[0] > 2000) stamps.shift()
      setFps(stamps.length > 1 ? ((stamps.length - 1) * 1000) / (now - stamps[0]) : 0)
      setLatest(r)
      const h = historyRef.current
      h.push({ t: Date.now(), probs: r.probs, top: r.top?.key || null, prob: r.top?.prob ?? null, face: !!r.face })
      if (h.length > HISTORY_CAP) h.splice(0, h.length - HISTORY_CAP)
      setTick((x) => x + 1)
      sendFrame()
    },
    [sendFrame],
  )

  const connect = useCallback(() => {
    const ws = new WebSocket(wsUrl('/ws/live'))
    ws.binaryType = 'arraybuffer'
    wsRef.current = ws
    ws.onopen = () => {
      ws.send(JSON.stringify({ type: 'config', smoothing: settingsRef.current.smoothing }))
      sendFrame()
    }
    ws.onmessage = (ev) => {
      let msg
      try {
        msg = JSON.parse(ev.data)
      } catch {
        return
      }
      if (msg.type === 'hello') {
        setHello(msg)
        setStatus('running')
        setError(null)
      } else if (msg.type === 'result') handleResult(msg)
      else if (msg.type === 'error') {
        setError(msg.error)
        sendFrame()
      }
    }
    ws.onerror = () => {}
    ws.onclose = () => {
      if (wsRef.current !== ws || !runningRef.current) return
      setError('Connection to the backend was lost — reconnecting…')
      setTimeout(() => runningRef.current && wsRef.current === ws && connect(), 1500)
    }
  }, [handleResult, sendFrame])

  const stop = useCallback(() => {
    runningRef.current = false
    const ws = wsRef.current
    wsRef.current = null
    if (ws) ws.close()
    streamRef.current?.getTracks().forEach((t) => t.stop())
    streamRef.current = null
    if (videoRef.current) videoRef.current.srcObject = null
    setStream(null)
    setStatus('idle')
    setLatest(null)
    setFps(0)
  }, [])

  const start = useCallback(
    async (deviceId) => {
      if (runningRef.current) stop()
      setError(null)
      setStatus('starting')
      const id = deviceId ?? settingsRef.current.deviceId
      try {
        if (!navigator.mediaDevices?.getUserMedia) throw new Error('getUserMedia unavailable')
        const media = await navigator.mediaDevices.getUserMedia({
          audio: false,
          video: { deviceId: id ? { exact: id } : undefined, width: { ideal: 1280 }, height: { ideal: 720 } },
        })
        streamRef.current = media
        const video = videoRef.current || (videoRef.current = document.createElement('video'))
        video.muted = true
        video.playsInline = true
        video.srcObject = media
        await video.play()
        runningRef.current = true
        setStream(media)
        setSessionStart((s) => s || Date.now())
        listDevices()
        connect()
      } catch (err) {
        runningRef.current = false
        setStatus('error')
        setError(cameraErrorMessage(err))
      }
    },
    [connect, listDevices, stop],
  )

  useEffect(() => () => stop(), [stop])

  // Push smoothing changes to the backend immediately.
  useEffect(() => {
    const ws = wsRef.current
    if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: 'config', smoothing: settings.smoothing }))
  }, [settings.smoothing])

  const selectDevice = useCallback(
    (deviceId) => {
      updateSettings({ deviceId })
      if (runningRef.current) start(deviceId)
    },
    [start, updateSettings],
  )

  const clearHistory = useCallback(() => {
    historyRef.current = []
    setSessionStart(runningRef.current ? Date.now() : null)
    setTick((x) => x + 1)
  }, [])

  const value = useMemo(
    () => ({
      status,
      error,
      devices,
      stream,
      hello,
      latest,
      fps,
      tick,
      settings,
      updateSettings,
      start,
      stop,
      selectDevice,
      history: historyRef.current,
      historyRef,
      clearHistory,
      sessionStart,
      running: status === 'running' || status === 'starting',
    }),
    [status, error, devices, stream, hello, latest, fps, tick, settings, updateSettings, start, stop, selectDevice, clearHistory, sessionStart],
  )
  return <LiveContext.Provider value={value}>{children}</LiveContext.Provider>
}

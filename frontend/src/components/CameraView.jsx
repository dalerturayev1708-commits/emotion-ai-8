import { Camera, CameraOff, Loader2, ScanFace } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { useLive } from '../context/LiveSession'
import { classOf } from '../services/classes'

// Live camera preview with the detected face box and predicted label overlay.
export default function CameraView({ className = '', showHud = true, onStart }) {
  const live = useLive()
  const { stream, latest, settings, status, error, fps, hello } = live
  const videoRef = useRef(null)
  const wrapRef = useRef(null)
  const [stage, setStage] = useState(null)

  useEffect(() => {
    const v = videoRef.current
    if (!v) return
    v.srcObject = stream || null
    if (stream) v.play().catch(() => {})
  }, [stream])

  // Compute where the (letter-boxed) video actually sits inside the container.
  useEffect(() => {
    const wrap = wrapRef.current
    const v = videoRef.current
    if (!wrap || !v) return
    const update = () => {
      const cw = wrap.clientWidth
      const ch = wrap.clientHeight
      const va = v.videoWidth && v.videoHeight ? v.videoWidth / v.videoHeight : 16 / 9
      let w = cw
      let h = cw / va
      if (h > ch) {
        h = ch
        w = ch * va
      }
      setStage({ left: (cw - w) / 2, top: (ch - h) / 2, width: w, height: h })
    }
    update()
    const ro = new ResizeObserver(update)
    ro.observe(wrap)
    v.addEventListener('loadedmetadata', update)
    return () => {
      ro.disconnect()
      v.removeEventListener('loadedmetadata', update)
    }
  }, [stream])

  const face = latest?.face
  const top = latest?.top
  const c = top ? classOf(top.key) : null
  const mirror = settings.mirror
  const boxColor = c ? c.color : '#6366f1'

  return (
    <div ref={wrapRef} className={`camera ${mirror ? 'mirror' : ''} ${className}`}>
      <video ref={videoRef} muted playsInline autoPlay />
      {stream && <div className="scanline" />}

      {stream && stage && face && (
        <div className="stage" style={{ position: 'absolute', ...stage, margin: 0 }}>
          <div
            className="face-box"
            style={{
              '--box-color': boxColor,
              left: `${(mirror ? 1 - face.x - face.w : face.x) * 100}%`,
              top: `${face.y * 100}%`,
              width: `${face.w * 100}%`,
              height: `${face.h * 100}%`,
            }}
          >
            <div className="face-tag">{c ? `${c.en} ${Math.round(top.prob * 100)}%` : hello?.model_loaded ? 'Face' : 'Face · no model'}</div>
          </div>
        </div>
      )}

      {stream && latest?.status === 'no_face' && <div className="no-face">NO FACE DETECTED</div>}

      {stream && showHud && (
        <div className="cam-hud">
          <span className="badge ok">
            <i className="dot live" /> LIVE
          </span>
          <span className="badge">{fps.toFixed(1)} FPS</span>
          {latest?.timing_ms && <span className="badge">{Math.round(latest.timing_ms.total)} ms</span>}
          {hello?.detector && <span className="badge cyan">{hello.detector === 'mediapipe' ? 'MediaPipe' : 'OpenCV'} face detection</span>}
          <span className="spacer" />
          {hello && !hello.model_loaded && <span className="badge warn">No trained model</span>}
        </div>
      )}

      {!stream && (
        <div className="cam-center">
          {status === 'starting' ? (
            <>
              <div className="empty-icon">
                <Loader2 size={30} className="spin" style={{ animation: 'spin 1s linear infinite' }} />
              </div>
              <div>Starting camera… allow access if the browser asks.</div>
            </>
          ) : (
            <>
              <div className="empty-icon">{error ? <CameraOff size={30} /> : <ScanFace size={30} />}</div>
              <div style={{ maxWidth: 440 }}>
                {error || 'Camera is off. Frames are analysed in memory only and are never saved.'}
              </div>
              {onStart && (
                <button className="btn primary lg" onClick={onStart}>
                  <Camera size={18} /> START CAMERA
                </button>
              )}
            </>
          )}
        </div>
      )}
    </div>
  )
}

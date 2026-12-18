import { useEffect, useRef, useState } from 'react'
import { classOf } from '../services/classes'

// One reaction picture: a real GIF/WebP, or a silent looping video (MP4/MOV/WebM).
export function ReactionMedia({ src, video, alt, ...rest }) {
  return video ? (
    <video src={src} aria-label={alt} autoPlay loop muted playsInline disablePictureInPicture {...rest} />
  ) : (
    <img src={src} alt={alt} draggable={false} {...rest} />
  )
}

// Shows the reaction GIF with a cross-fade between reactions. The next GIF is
// preloaded first, so the swap never flashes an empty frame. If a class has no
// GIF (or it fails to load) an animated emoji fallback is shown instead.
export default function GifReaction({ reaction, size = 'md' }) {
  const [layers, setLayers] = useState([]) // [{id, src|null, video, key}]
  const timer = useRef(null)

  useEffect(() => {
    if (!reaction) return
    let cancelled = false
    const show = (src) => {
      if (cancelled) return
      setLayers((ls) => [...ls.slice(-1), { id: reaction.id, src, video: reaction.gifVideo, key: reaction.key }])
      clearTimeout(timer.current)
      timer.current = setTimeout(() => setLayers((ls) => ls.slice(-1)), 650)
    }
    if (!reaction.gif) {
      show(null)
      return
    }
    const media = reaction.gifVideo ? document.createElement('video') : new Image()
    if (reaction.gifVideo) {
      media.muted = true
      media.preload = 'auto'
      media.onloadeddata = () => show(reaction.gif)
    } else media.onload = () => show(reaction.gif)
    media.onerror = () => show(null)
    media.src = reaction.gif
    return () => {
      cancelled = true
      media.onloadeddata = media.onload = media.onerror = null
      if (reaction.gifVideo) media.removeAttribute('src')
    }
  }, [reaction])

  useEffect(() => () => clearTimeout(timer.current), [])

  const top = layers[layers.length - 1]
  return (
    <div className={`gif-stage ${size}`} style={{ '--rc': top ? classOf(top.key).color : 'var(--primary)' }}>
      {layers.length === 0 && (
        <div className="gif-layer gif-idle">
          <span className="gif-fallback-emoji idle">🤖</span>
        </div>
      )}
      {layers.map((l, i) => (
        <div key={l.id} className={`gif-layer ${i === layers.length - 1 ? 'in' : 'out'}`}>
          {l.src ? (
            <ReactionMedia src={l.src} video={l.video} alt={`${classOf(l.key).en} reaction animation`} />
          ) : (
            <div className="gif-fallback" style={{ '--rc': classOf(l.key).color }}>
              <span className="gif-fallback-emoji">{classOf(l.key).emoji}</span>
            </div>
          )}
        </div>
      ))}
    </div>
  )
}

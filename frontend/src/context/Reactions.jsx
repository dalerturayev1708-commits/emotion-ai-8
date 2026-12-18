import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react'
import { api, apiUrl } from '../services/api'
import { useLocalStorage } from '../hooks/useLocalStorage'
import { useLive } from './LiveSession'

// AI Mood Reactions ("EMOTION BOT").
// Watches the live predictions and, when a *stable* change of the visible
// expression happens, shows a GIF + an Uzbek line and speaks it.
//
//   frame -> confident? (top prob >= minConfidence)
//         -> same expression for >= stableFrames frames AND >= stableMs
//         -> different from the last expression we reacted to
//         -> cooldown passed and nothing is being spoken
//         -> REACT (no-repeat random phrase + GIF, voice)
//
// Voice engines, in order (setting "auto"):
//   1. recorded  - Uzbek audio pre-generated offline with Meta MMS-TTS (reactions/audio)
//   2. browser   - a speechSynthesis voice whose language is Uzbek (uz-*) if the OS/browser has one
//   3. text only - the line is shown, nothing is spoken (never read Uzbek with an English voice by accident)

const ReactionContext = createContext(null)
export const useReactions = () => useContext(ReactionContext)

export const REACTION_DEFAULTS = {
  enabled: true,
  muted: false,
  volume: 0.9,
  rate: 1.0,
  engine: 'auto', // auto | recorded | browser | off
  browserVoice: '', // voiceURI; '' = first Uzbek voice
  minConfidence: 0.5,
  stableFrames: 6,
  stableMs: 700,
  cooldownSec: 5,
  resetAfterSec: 10, // face gone this long -> next stable expression reacts again even if unchanged
}

const HISTORY_MAX = 40
const UZ_LANG = /^uz([-_]|$)/i

function shuffled(n, avoidFirst) {
  const a = Array.from({ length: n }, (_, i) => i)
  for (let i = n - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1))
    ;[a[i], a[j]] = [a[j], a[i]]
  }
  if (n > 1 && a[0] === avoidFirst) [a[0], a[1]] = [a[1], a[0]]
  return a
}

// "Shuffle bag": every item is used once per round, and a new round never
// starts with the item that ended the previous one -> no immediate repeats.
function drawFrom(bags, key, n) {
  if (!n) return -1
  let bag = bags.get(key)
  if (!bag || bag.n !== n || bag.queue.length === 0) {
    bag = { n, queue: shuffled(n, bag?.last), last: bag?.last }
    bags.set(key, bag)
  }
  const idx = bag.queue.shift()
  bag.last = idx
  return idx
}

export function ReactionProvider({ children }) {
  const live = useLive()
  const { latest, running } = live
  const [settings, updateSettings] = useLocalStorage('emotion8.reactions', REACTION_DEFAULTS)
  const [library, setLibrary] = useState(null)
  const [libraryError, setLibraryError] = useState(null)
  const [current, setCurrent] = useState(null)
  const [history, setHistory] = useState([])
  const [voice, setVoice] = useState({ state: 'idle' }) // idle | playing | done | muted | text | blocked | error
  const [voices, setVoices] = useState([])
  const [monitor, setMonitor] = useState({ phase: 'off' })

  const settingsRef = useRef(settings)
  settingsRef.current = settings
  const libraryRef = useRef(null)
  libraryRef.current = library
  const voicesRef = useRef([])
  voicesRef.current = voices

  const audioRef = useRef(null)
  const speakingRef = useRef(false)
  const watchdogRef = useRef(null)
  const playIdRef = useRef(null)
  const phraseBags = useRef(new Map())
  const gifBags = useRef(new Map())
  const track = useRef({ key: null, since: 0, frames: 0, misses: 0, lastFaceAt: 0, lastReactedKey: null, lastReactionAt: 0 })
  const seqRef = useRef(0)

  // ---------------------------------------------------------------- library
  const reload = useCallback(async () => {
    try {
      const data = await api.reactions()
      setLibrary(data)
      setLibraryError(null)
      return data
    } catch (e) {
      setLibraryError(e.message)
      return null
    }
  }, [])
  useEffect(() => {
    reload()
  }, [reload])

  // ---------------------------------------------------------------- browser voices
  useEffect(() => {
    const synth = window.speechSynthesis
    if (!synth) return
    const load = () => setVoices(synth.getVoices())
    load()
    synth.addEventListener?.('voiceschanged', load)
    return () => synth.removeEventListener?.('voiceschanged', load)
  }, [])

  const uzVoices = useMemo(() => voices.filter((v) => UZ_LANG.test(v.lang)), [voices])

  // ---------------------------------------------------------------- playback
  const stopVoice = useCallback(() => {
    const a = audioRef.current
    if (a) {
      a.onended = a.onerror = null
      a.pause()
    }
    window.speechSynthesis?.cancel()
    clearTimeout(watchdogRef.current)
    speakingRef.current = false
  }, [])

  const pickEngine = useCallback((phrase) => {
    const s = settingsRef.current
    const browserVoice =
      voicesRef.current.find((v) => v.voiceURI === s.browserVoice) || voicesRef.current.find((v) => UZ_LANG.test(v.lang)) || null
    if (s.engine === 'off') return { engine: 'text', reason: 'Voice is switched off' }
    if (s.engine === 'recorded' || s.engine === 'auto') {
      if (phrase.audio) return { engine: 'recorded' }
      if (s.engine === 'recorded') return { engine: 'text', reason: 'No recorded audio for this line - run generate_voice.py' }
    }
    if (browserVoice && window.speechSynthesis) return { engine: 'browser', voice: browserVoice }
    return { engine: 'text', reason: 'No Uzbek voice available on this device' }
  }, [])

  const play = useCallback(
    (reaction) => {
      stopVoice()
      const s = settingsRef.current
      const phrase = reaction.phrase
      if (s.muted) {
        setVoice({ state: 'muted', id: reaction.id })
        return
      }
      const choice = pickEngine(phrase)
      if (choice.engine === 'text') {
        setVoice({ state: 'text', id: reaction.id, reason: choice.reason })
        return
      }
      let finished = false
      const done = (state, extra) => {
        if (finished) return
        finished = true
        if (playIdRef.current !== reaction.id) return // an older line that was interrupted
        clearTimeout(watchdogRef.current)
        speakingRef.current = false
        setVoice((v) => (v.id === reaction.id ? { ...v, state, ...extra } : v))
      }
      // Safety net: some audio devices/browsers never fire "ended"; never let a
      // stuck voice block the next reactions.
      const expectMs = ((phrase.audio?.duration || phrase.text.length * 0.09) / s.rate) * 1000 + 3000
      clearTimeout(watchdogRef.current)
      watchdogRef.current = setTimeout(() => done('done'), expectMs)
      speakingRef.current = true
      playIdRef.current = reaction.id
      if (choice.engine === 'recorded') {
        const a = audioRef.current || (audioRef.current = new Audio())
        a.src = apiUrl(phrase.audio.url)
        a.volume = s.volume
        a.preservesPitch = true
        a.playbackRate = s.rate
        a.onended = () => done('done')
        a.onerror = () => done('error', { reason: 'The audio file could not be played' })
        setVoice({ state: 'playing', id: reaction.id, engine: 'recorded', label: libraryRef.current?.voice?.model || 'Recorded Uzbek voice' })
        a.play().catch((err) =>
          done(err?.name === 'NotAllowedError' ? 'blocked' : 'error', {
            reason: err?.name === 'NotAllowedError' ? 'The browser blocked autoplay - click anywhere on the page once' : err?.message,
          }),
        )
      } else {
        const u = new SpeechSynthesisUtterance(phrase.text)
        u.voice = choice.voice
        u.lang = choice.voice.lang
        u.volume = s.volume
        u.rate = s.rate
        u.onend = () => done('done')
        u.onerror = (e) => done(e.error === 'not-allowed' ? 'blocked' : 'error', { reason: e.error })
        setVoice({ state: 'playing', id: reaction.id, engine: 'browser', label: `${choice.voice.name} (${choice.voice.lang})` })
        window.speechSynthesis.speak(u)
      }
    },
    [pickEngine, stopVoice],
  )

  // ---------------------------------------------------------------- react
  const react = useCallback(
    (key, { confidence = null, source = 'live', phraseId = null } = {}) => {
      const lib = libraryRef.current
      const entry = lib?.classes?.[key]
      const phrases = entry?.phrases || []
      if (!phrases.length) return null
      const phrase = (phraseId && phrases.find((p) => p.id === phraseId)) || phrases[drawFrom(phraseBags.current, key, phrases.length)]
      const gifs = entry.gifs || []
      const gif = gifs.length ? gifs[drawFrom(gifBags.current, key, gifs.length)] : null
      const reaction = {
        id: ++seqRef.current,
        key,
        phrase,
        text: phrase.text,
        gif: gif ? apiUrl(gif.url) : null,
        gifName: gif?.name || null,
        gifVideo: !!gif?.video,
        confidence,
        source,
        at: Date.now(),
      }
      const t = track.current
      t.lastReactedKey = source === 'live' ? key : t.lastReactedKey
      t.lastReactionAt = Date.now()
      setCurrent(reaction)
      setHistory((h) => [reaction, ...h].slice(0, HISTORY_MAX))
      play(reaction)
      return reaction
    },
    [play],
  )

  const test = useCallback((key, phraseId = null) => react(key, { source: 'test', phraseId }), [react])

  const replay = useCallback(() => {
    if (current) play(current)
  }, [current, play])

  // ---------------------------------------------------------------- change detection
  useEffect(() => {
    const s = settingsRef.current
    const t = track.current
    const now = Date.now()
    if (!s.enabled) {
      setMonitor({ phase: 'disabled' })
      return
    }
    if (!running || !latest) {
      t.key = null
      t.frames = 0
      setMonitor({ phase: 'off' })
      return
    }
    if (latest.status === 'no_model') {
      setMonitor({ phase: 'no_model' })
      return
    }
    if (latest.status !== 'prediction' || !latest.top) {
      t.misses += 1
      if (t.misses >= 3) {
        t.key = null
        t.frames = 0
      }
      if (t.lastFaceAt && now - t.lastFaceAt > s.resetAfterSec * 1000) t.lastReactedKey = null
      setMonitor({ phase: 'no_face' })
      return
    }
    t.lastFaceAt = now
    const { key, prob } = latest.top
    if (prob < s.minConfidence) {
      t.misses += 1
      if (t.misses >= 3) {
        t.key = null
        t.frames = 0
      }
      setMonitor({ phase: 'uncertain', key, prob })
      return
    }
    t.misses = 0
    if (key !== t.key) {
      t.key = key
      t.since = now
      t.frames = 1
    } else t.frames += 1

    const progress = Math.min(1, Math.min(t.frames / s.stableFrames, (now - t.since) / s.stableMs))
    if (progress < 1) {
      setMonitor({ phase: 'observing', key, prob, progress })
      return
    }
    if (key === t.lastReactedKey) {
      setMonitor({ phase: 'stable', key, prob, progress: 1 })
      return
    }
    const cooldownLeft = s.cooldownSec * 1000 - (now - t.lastReactionAt)
    if (cooldownLeft > 0 || speakingRef.current) {
      setMonitor({ phase: speakingRef.current ? 'speaking' : 'cooldown', key, prob, progress: 1, cooldownLeft: Math.max(0, cooldownLeft) })
      return
    }
    react(key, { confidence: prob, source: 'live' })
    setMonitor({ phase: 'reacted', key, prob, progress: 1 })
  }, [latest, running, settings.enabled, react])

  // Camera stopped: forget the tracked expression so the next session starts fresh.
  useEffect(() => {
    if (!running) {
      track.current.lastReactedKey = null
      track.current.key = null
    }
  }, [running])

  // Muting or disabling stops anything that is currently being spoken.
  useEffect(() => {
    if (settings.muted || !settings.enabled) {
      stopVoice()
      setVoice((v) => (v.state === 'playing' ? { ...v, state: settings.muted ? 'muted' : 'done' } : v))
    }
  }, [settings.muted, settings.enabled, stopVoice])

  // Live volume / speed changes for the audio element.
  useEffect(() => {
    const a = audioRef.current
    if (a) {
      a.volume = settings.volume
      a.playbackRate = settings.rate
    }
  }, [settings.volume, settings.rate])

  useEffect(() => () => stopVoice(), [stopVoice])

  const voiceInfo = useMemo(() => {
    const lib = library?.voice
    const recorded = lib?.available ? lib : null
    const browserVoice = voices.find((v) => v.voiceURI === settings.browserVoice) || uzVoices[0] || null
    let active
    if (settings.engine === 'off') active = 'Text only (voice switched off)'
    else if ((settings.engine === 'auto' || settings.engine === 'recorded') && recorded)
      active = `Recorded Uzbek voice · ${recorded.model}`
    else if (settings.engine !== 'recorded' && browserVoice) active = `Browser voice · ${browserVoice.name} (${browserVoice.lang})`
    else active = 'Text only (no Uzbek voice available)'
    return { recorded, browserVoices: voices, uzVoices, browserVoice, active }
  }, [library, voices, uzVoices, settings.engine, settings.browserVoice])

  const value = useMemo(
    () => ({
      settings,
      updateSettings,
      library,
      libraryError,
      reload,
      current,
      history,
      clearHistory: () => setHistory([]),
      voice,
      voiceInfo,
      monitor,
      test,
      replay,
      stopVoice: () => {
        stopVoice()
        setVoice((v) => ({ ...v, state: 'done' }))
      },
    }),
    [settings, updateSettings, library, libraryError, reload, current, history, voice, voiceInfo, monitor, test, replay, stopVoice],
  )
  return <ReactionContext.Provider value={value}>{children}</ReactionContext.Provider>
}

// The 8 expression classes. Order = model output index (must match backend/utils/config.py).
// Colours: a categorical palette validated for colour-vision deficiency on the
// dark surface (adjacent pairs in this order are distinguishable). Labels are
// always shown next to colours, so identity never depends on colour alone.
export const CLASSES = [
  { key: 'angry', en: 'Angry', uz: 'Jahldor', color: '#eb6263', emoji: '😠' },
  { key: 'neutral', en: 'Neutral', uz: 'Neytral', color: '#00a888', emoji: '😐' },
  { key: 'sad', en: 'Sad', uz: 'Xafa', color: '#338ced', emoji: '😢' },
  { key: 'happy', en: 'Happy', uz: 'Xursand', color: '#d28e05', emoji: '😄' },
  { key: 'sigma', en: 'Sigma', uz: 'Sigma', color: '#e24d8b', emoji: '😎' },
  { key: 'disgust', en: 'Disgust', uz: 'Nafrat', color: '#0aac23', emoji: '🤢' },
  { key: 'fear', en: 'Fear', uz: "Qo'rquv", color: '#9887ef', emoji: '😨' },
  { key: 'surprise', en: 'Surprise', uz: 'Hayrat', color: '#e76624', emoji: '😮' },
]

export const CLASS_BY_KEY = Object.fromEntries(CLASSES.map((c) => [c.key, c]))
export const classOf = (key) => CLASS_BY_KEY[key] || { key, en: key, uz: key, color: '#8b93a7', emoji: '•' }

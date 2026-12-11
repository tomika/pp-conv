import { readFileSync } from 'node:fs'
import detect from '@audio/beat-detect'

function refineTempo(estimate, onsets) {
  if (!estimate || onsets.length < 20) return estimate
  let bpm = estimate
  let best = -1
  // Compare local phases so gradual timing changes do not cancel evidence across a song.
  for (let step = -60; step <= 60; step++) {
    const candidate = estimate + step * 0.05
    const blocks = new Map()
    for (const onset of onsets) {
      const index = Math.floor(onset / 16)
      const block = blocks.get(index) || [0, 0]
      const angle = onset * candidate * Math.PI / 30
      block[0] += Math.cos(angle)
      block[1] += Math.sin(angle)
      blocks.set(index, block)
    }
    const score = Array.from(blocks.values()).reduce((sum, block) => sum + Math.hypot(...block), 0)
    if (score > best) {
      bpm = candidate
      best = score
    }
  }
  return bpm
}

const bytes = readFileSync(process.argv[2])
let rate = 0
for (let offset = 12; offset + 8 <= bytes.length;) {
  const chunk = bytes.toString('ascii', offset, offset + 4)
  const size = bytes.readUInt32LE(offset + 4)
  const start = offset + 8
  if (chunk === 'fmt ') rate = bytes.readUInt32LE(start + 4)
  if (chunk === 'data' && rate) {
    const pcm = new Int16Array(bytes.buffer, bytes.byteOffset + start, Math.floor(size / 2))
    const result = detect(Float32Array.from(pcm, value => value / 32768), { fs: rate })
    const bpm = refineTempo(result.bpm, result.onsets)
    const phase = result.beats[0] || 0
    const beats = Array.from(result.beats, beat => phase + (beat - phase) * (result.bpm / bpm))
    process.stdout.write(JSON.stringify({ bpm, confidence: result.confidence, beats }))
    break
  }
  offset = start + size + size % 2
}

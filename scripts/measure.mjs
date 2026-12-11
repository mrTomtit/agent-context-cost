// Recomputes the numbers from data/usage.jsonl — no model calls, no text.
// Row fields: sid (hashed session), ts (ms), ctx (context tokens billed),
// inp (uncached input), cache (prefix-cache reads), out (generated tokens),
// ch (chars of the conversation before that request).
import { readFileSync } from 'node:fs'

const WINDOW = 1_048_576 // DeepSeek-V4.1-Flash context window
const file = process.argv[2] ?? new URL('../data/usage.jsonl', import.meta.url).pathname
const rows = readFileSync(file, 'utf8')
  .split('\n').filter(Boolean).map((l) => JSON.parse(l))
  .sort((x, y) => x.ts - y.ts)

// Fit: context tokens ≈ S + a × chars, by least squares over all requests.
const n = rows.length
const mx = rows.reduce((s, r) => s + r.ch, 0) / n
const my = rows.reduce((s, r) => s + r.ctx, 0) / n
let sxy = 0, sxx = 0, sst = 0, sse = 0
for (const r of rows) { sxy += (r.ch - mx) * (r.ctx - my); sxx += (r.ch - mx) ** 2 }
const a = sxy / sxx
const S = my - a * mx
for (const r of rows) { sse += (r.ctx - (S + a * r.ch)) ** 2; sst += (r.ctx - my) ** 2 }
const r2 = 1 - sse / sst

// Session totals: the whole session's text, used to grow the merged history.
const totalChars = new Map()
for (const r of rows) totalChars.set(r.sid, Math.max(totalChars.get(r.sid) ?? 0, r.ch))

const windows = [131_072, 524_288, WINDOW]
let actual = 0, noCap = 0, acc = 0
const capped = new Map(windows.map((w) => [w, 0]))
const seen = new Set()
for (const r of rows) {
  if (!seen.has(r.sid)) { seen.add(r.sid); acc += totalChars.get(r.sid) }
  actual += r.ctx + r.out
  const merged = S + a * (acc + r.ch)
  noCap += merged + r.out
  for (const w of windows) capped.set(w, capped.get(w) + Math.min(merged, w) + r.out)
}

const pct = (x) => (x * 100).toFixed(1) + '%'
console.log(JSON.stringify({
  requests: rows.length,
  sessions: totalChars.size,
  fit: { S: Math.round(S), charsPerToken: +(1 / a).toFixed(2), r2: +r2.toFixed(3) },
  tokens: {
    actual: Math.round(actual),
    oneSessionNoCap: Math.round(noCap),
    ...Object.fromEntries(windows.map((w) => [`oneSessionWindow_${w}`, Math.round(capped.get(w))])),
  },
  ratios: {
    noCap: +(noCap / actual).toFixed(1),
    ...Object.fromEntries(windows.map((w) => [`window_${w}`, +(capped.get(w) / actual).toFixed(1)])),
  },
  savingsAtWindow: pct(1 - actual / capped.get(WINDOW)),
}, null, 2))

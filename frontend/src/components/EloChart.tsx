import type { EloPoint } from '../types'

const WIDTH = 760
const HEIGHT = 230
const PADDING = { top: 16, right: 16, bottom: 30, left: 48 }

function shortDate(iso: string): string {
  if (!iso) return ''
  const [, month, day] = iso.split('-')
  return `${day}/${month}`
}

export default function EloChart({ points }: { points: EloPoint[] }) {
  if (points.length === 0) {
    return <p className="text-sm text-slate-500">Sin historial Elo desde 2012.</p>
  }

  const values = points.map((point) => point.elo)
  const rawMin = Math.min(...values)
  const rawMax = Math.max(...values)
  const spread = Math.max(rawMax - rawMin, 20)
  const min = rawMin - spread * 0.12
  const max = rawMax + spread * 0.12
  const innerWidth = WIDTH - PADDING.left - PADDING.right
  const innerHeight = HEIGHT - PADDING.top - PADDING.bottom

  const x = (index: number) =>
    PADDING.left + (points.length === 1 ? innerWidth / 2 : (index / (points.length - 1)) * innerWidth)
  const y = (value: number) =>
    PADDING.top + innerHeight - ((value - min) / (max - min)) * innerHeight

  const line = points.map((point, index) => `${index === 0 ? 'M' : 'L'} ${x(index)} ${y(point.elo)}`).join(' ')
  const area = `${line} L ${x(points.length - 1)} ${PADDING.top + innerHeight} L ${x(0)} ${PADDING.top + innerHeight} Z`
  const ticks = [min, (min + max) / 2, max]

  return (
    <div className="w-full overflow-hidden">
      <svg viewBox={`0 0 ${WIDTH} ${HEIGHT}`} className="h-auto w-full" role="img" aria-label="Evolución del Elo">
        <defs>
          <linearGradient id="elo-fill" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#34d399" stopOpacity="0.28" />
            <stop offset="100%" stopColor="#34d399" stopOpacity="0" />
          </linearGradient>
        </defs>

        {ticks.map((tick) => (
          <g key={tick}>
            <line
              x1={PADDING.left}
              x2={WIDTH - PADDING.right}
              y1={y(tick)}
              y2={y(tick)}
              stroke="#1e293b"
              strokeDasharray="3 5"
            />
            <text x={PADDING.left - 8} y={y(tick) + 4} textAnchor="end" fontSize="11" fill="#64748b">
              {Math.round(tick)}
            </text>
          </g>
        ))}

        <path d={area} fill="url(#elo-fill)" />
        <path d={line} fill="none" stroke="#34d399" strokeWidth="2.5" strokeLinejoin="round" strokeLinecap="round" />

        {points.map((point, index) => {
          const color = point.result === 'W' ? '#34d399' : point.result === 'L' ? '#fb7185' : '#94a3b8'
          return (
            <circle key={`${point.date}-${index}`} cx={x(index)} cy={y(point.elo)} r={3.2} fill={color} stroke="#0f172a" strokeWidth="1">
              <title>{`${point.date} · Elo ${point.elo} (${point.result}) vs ${point.opponent}`}</title>
            </circle>
          )
        })}

        <text x={x(0)} y={HEIGHT - 8} textAnchor="start" fontSize="11" fill="#64748b">
          {shortDate(points[0].date)}
        </text>
        <text x={x(points.length - 1)} y={HEIGHT - 8} textAnchor="end" fontSize="11" fill="#64748b">
          {shortDate(points[points.length - 1].date)}
        </text>
      </svg>
      <div className="mt-1 flex flex-wrap gap-4 text-[11px] text-slate-500">
        <span className="flex items-center gap-1.5"><span className="h-2 w-2 rounded-full bg-emerald-400" /> victoria</span>
        <span className="flex items-center gap-1.5"><span className="h-2 w-2 rounded-full bg-rose-400" /> derrota</span>
        <span className="flex items-center gap-1.5"><span className="h-2 w-2 rounded-full bg-slate-400" /> empate / NC</span>
        <span>{points.length} peleas desde 2012</span>
      </div>
    </div>
  )
}

import type { ShapEntry } from '../types'
import { featureLabel } from '../featureLabels'

export default function ShapChart({ entries }: { entries: ShapEntry[] }) {
  if (entries.length === 0) {
    return (
      <p className="text-sm text-slate-500">
        La explicación SHAP no está disponible para este modelo.
      </p>
    )
  }
  const max = Math.max(...entries.map((entry) => Math.abs(entry.value)), 0.0001)
  const positiveFavor = entries.find((entry) => entry.value > 0)?.favors
  const negativeFavor = entries.find((entry) => entry.value < 0)?.favors

  return (
    <div>
      <div className="space-y-2">
        {entries.map((entry) => {
          const width = Math.max(2, (Math.abs(entry.value) / max) * 50)
          const positive = entry.value >= 0
          return (
            <div key={entry.feature} className="grid grid-cols-[minmax(0,11rem)_1fr] items-center gap-3 sm:grid-cols-[minmax(0,15rem)_1fr]">
              <span className="truncate text-xs text-slate-400" title={entry.feature}>
                {featureLabel(entry.feature)}
              </span>
              <div className="relative h-6">
                <div className="absolute inset-y-0 left-1/2 w-px bg-slate-700" />
                <div
                  className={`absolute top-1/2 h-3 -translate-y-1/2 rounded-sm ${
                    positive ? 'bg-emerald-400/80' : 'bg-rose-400/80'
                  }`}
                  style={
                    positive
                      ? { left: '50%', width: `${width}%` }
                      : { right: '50%', width: `${width}%` }
                  }
                />
                <span
                  className={`absolute top-1/2 -translate-y-1/2 text-[11px] font-medium tabular-nums ${
                    positive ? 'text-emerald-300' : 'text-rose-300'
                  }`}
                  style={positive ? { left: `calc(50% + ${width}% + 6px)` } : { right: `calc(50% + ${width}% + 6px)` }}
                >
                  {entry.value.toFixed(3)}
                </span>
              </div>
            </div>
          )
        })}
      </div>
      <div className="mt-4 flex flex-wrap items-center gap-4 text-xs text-slate-500">
        {positiveFavor && (
          <span className="flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-sm bg-emerald-400" />
            a favor de {positiveFavor}
          </span>
        )}
        {negativeFavor && (
          <span className="flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-sm bg-rose-400" />
            a favor de {negativeFavor}
          </span>
        )}
        <span>Valores SHAP del modelo LightGBM; suma aproximada en escala log-odds.</span>
      </div>
    </div>
  )
}

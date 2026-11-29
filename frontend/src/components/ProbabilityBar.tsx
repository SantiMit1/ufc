export default function ProbabilityBar({
  nameA,
  nameB,
  probA,
  probB,
  compact = false,
}: {
  nameA: string
  nameB: string
  probA: number
  probB: number
  compact?: boolean
}) {
  const pctA = Math.round(probA * 1000) / 10
  const pctB = Math.round(probB * 1000) / 10
  const widthA = Math.max(2, Math.min(98, probA * 100))
  const favoriteA = probA >= probB

  return (
    <div>
      {!compact && (
        <div className="mb-2 flex items-end justify-between gap-4">
          <div>
            <p className="text-sm font-semibold text-slate-100">{nameA}</p>
            <p className={`text-2xl font-bold tabular-nums ${favoriteA ? 'text-emerald-400' : 'text-slate-300'}`}>
              {pctA.toFixed(1)}%
            </p>
          </div>
          <div className="text-right">
            <p className="text-sm font-semibold text-slate-100">{nameB}</p>
            <p className={`text-2xl font-bold tabular-nums ${!favoriteA ? 'text-sky-400' : 'text-slate-300'}`}>
              {pctB.toFixed(1)}%
            </p>
          </div>
        </div>
      )}
      <div className={`flex overflow-hidden rounded-full bg-slate-800 ${compact ? 'h-2' : 'h-3'}`}>
        <div
          className="bg-emerald-400 transition-[width] duration-500"
          style={{ width: `${widthA}%` }}
          title={`${nameA}: ${pctA.toFixed(1)}%`}
        />
        <div
          className="bg-sky-400 transition-[width] duration-500"
          style={{ width: `${100 - widthA}%` }}
          title={`${nameB}: ${pctB.toFixed(1)}%`}
        />
      </div>
      {compact && (
        <div className="mt-1 flex justify-between text-[11px] tabular-nums text-slate-500">
          <span className={favoriteA ? 'font-semibold text-emerald-400' : ''}>{pctA.toFixed(1)}%</span>
          <span className={!favoriteA ? 'font-semibold text-sky-400' : ''}>{pctB.toFixed(1)}%</span>
        </div>
      )}
    </div>
  )
}

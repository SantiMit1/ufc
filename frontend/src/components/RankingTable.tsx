import { Link } from 'react-router-dom'
import type { RankingEntry } from '../types'

export default function RankingTable({
  entries,
  showDivision = false,
  emptyLabel = 'Sin peleadores elegibles.',
}: {
  entries: RankingEntry[]
  showDivision?: boolean
  emptyLabel?: string
}) {
  if (entries.length === 0) {
    return (
      <p className="rounded-xl border border-dashed border-slate-700 px-4 py-8 text-center text-sm text-slate-500">
        {emptyLabel}
      </p>
    )
  }

  return (
    <div className="overflow-x-auto rounded-xl border border-slate-800">
      <table className="table-base min-w-[620px]">
        <thead>
          <tr>
            <th className="w-14">#</th>
            <th>Peleador</th>
            <th className="text-right">Elo</th>
            <th className="text-right">Récord</th>
            <th>Última pelea</th>
          </tr>
        </thead>
        <tbody>
          {entries.map((entry) => (
            <tr key={`${entry.rank}-${entry.name}`}>
              <td>
                <span
                  className={`inline-flex h-6 min-w-6 items-center justify-center rounded-md px-1.5 text-xs font-bold tabular-nums ${
                    entry.rank === 1
                      ? 'bg-amber-400/20 text-amber-300'
                      : entry.rank === 2
                        ? 'bg-slate-300/15 text-slate-200'
                        : entry.rank === 3
                          ? 'bg-orange-400/15 text-orange-300'
                          : 'text-slate-500'
                  }`}
                >
                  {entry.rank}
                </span>
              </td>
              <td>
                <Link
                  to={`/peleador?name=${encodeURIComponent(entry.name)}`}
                  className="font-medium text-slate-100 transition hover:text-emerald-300"
                >
                  {entry.name}
                </Link>
                {showDivision && (
                  <span className="mt-0.5 block text-[11px] text-slate-500">{entry.division}</span>
                )}
              </td>
              <td className="text-right font-semibold tabular-nums text-emerald-300">{entry.elo.toFixed(1)}</td>
              <td className="text-right text-xs tabular-nums text-slate-400">
                {entry.record}
                <span className="ml-1 text-slate-600">({entry.total_fights})</span>
              </td>
              <td className="text-xs text-slate-400">
                {entry.last_fight_date}
                {entry.last_fight_category && (
                  <span className="block text-[11px] text-slate-600">{entry.last_fight_category}</span>
                )}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

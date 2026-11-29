import type { StatSection } from '../types'

function diffClass(diff: string | null): string {
  if (!diff) return 'text-slate-500'
  const value = Number.parseFloat(diff)
  if (Number.isNaN(value) || value === 0) return 'text-slate-500'
  return 'text-slate-300'
}

export default function StatTable({
  sections,
  nameA,
  nameB,
}: {
  sections: StatSection[]
  nameA: string
  nameB: string
}) {
  return (
    <div className="space-y-6">
      {sections.map((section) => (
        <div key={section.title}>
          <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-500">
            {section.title}
          </h3>
          <div className="overflow-x-auto rounded-xl border border-slate-800">
            <table className="table-base min-w-[560px]">
              <thead>
                <tr>
                  <th>Estadística</th>
                  <th className="text-right">{nameA}</th>
                  <th className="text-right">{nameB}</th>
                  <th className="text-right">Dif. (A−B)</th>
                </tr>
              </thead>
              <tbody>
                {section.rows.map((row) => (
                  <tr key={`${section.title}-${row.label}`}>
                    <td className="text-slate-400">{row.label}</td>
                    <td className="text-right font-medium tabular-nums text-slate-100">{row.a ?? '—'}</td>
                    <td className="text-right font-medium tabular-nums text-slate-100">{row.b ?? '—'}</td>
                    <td className={`text-right text-xs font-semibold tabular-nums ${diffClass(row.diff)}`}>
                      {row.diff ?? '—'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      ))}
      <p className="text-xs text-slate-600">
        Dif. = peleador A − peleador B. Un valor mayor no siempre implica ventaja (p. ej. golpes absorbidos).
      </p>
    </div>
  )
}

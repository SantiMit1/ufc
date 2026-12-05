import { useQuery } from '@tanstack/react-query'
import { Link } from 'react-router-dom'
import { EmptyState, ErrorBox, Section, Spinner } from '../components/ui'
import { api } from '../api/client'

export default function NextEventPage() {
  const query = useQuery({
    queryKey: ['next-event'],
    queryFn: api.nextEvent,
    staleTime: 5 * 60 * 1000,
  })

  const data = query.data
  const predictions = data?.predictions ?? []
  const skipped = data?.skipped ?? []

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight text-white">Próximo evento</h1>
        <p className="mt-1 text-sm text-slate-400">
          Predicciones pre-evento del próximo cartel; se actualiza con el workflow semanal.
        </p>
      </div>

      {query.isLoading && (
        <div className="card p-8">
          <Spinner label="Cargando próximo evento…" />
        </div>
      )}

      {query.isError && <ErrorBox error={query.error} />}

      {data && !data.available && (
        <div className="card p-6">
          <EmptyState
            title="No hay un evento próximo disponible"
            detail={data.reason ?? 'Se actualiza con el workflow semanal.'}
          />
        </div>
      )}

      {data && data.available && (
        <Section
          title={data.event ?? 'Próximo evento'}
          subtitle={`${data.date ?? '—'} · ${data.n_fights ?? 0} peleas`}
          right={<span className="chip">predicción pre-evento</span>}
        >
          {predictions.length === 0 && (
            <p className="text-sm text-slate-500">No hay peleas evaluables.</p>
          )}

          {predictions.length > 0 && (
            <div className="overflow-x-auto rounded-xl border border-slate-800">
              <table className="table-base min-w-[640px]">
                <thead>
                  <tr>
                    <th>Pelea</th>
                    <th>Categoría</th>
                    <th>Favorito</th>
                    <th className="text-right">Prob.</th>
                  </tr>
                </thead>
                <tbody>
                  {predictions.map((prediction, index) => (
                    <tr key={`${prediction.fighter_a}-${prediction.fighter_b}-${index}`}>
                      <td>
                        <Link
                          to={`/peleador?name=${encodeURIComponent(prediction.fighter_a)}`}
                          className="block text-sm text-slate-300 transition hover:text-emerald-300"
                        >
                          {prediction.fighter_a}
                        </Link>
                        <Link
                          to={`/peleador?name=${encodeURIComponent(prediction.fighter_b)}`}
                          className="block text-sm text-slate-300 transition hover:text-emerald-300"
                        >
                          {prediction.fighter_b}
                        </Link>
                      </td>
                      <td className="text-xs text-slate-400">{prediction.category}</td>
                      <td className="text-xs font-medium text-emerald-300">
                        <Link
                          to={`/peleador?name=${encodeURIComponent(prediction.favorite)}`}
                          className="transition hover:underline"
                        >
                          {prediction.favorite}
                        </Link>
                      </td>
                      <td className="text-right text-sm font-semibold tabular-nums text-slate-100">
                        {(Math.max(prediction.prob_a, prediction.prob_b) * 100).toFixed(1)}%
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          {skipped.length > 0 && (
            <div className="mt-4 rounded-xl border border-slate-800 bg-slate-950/40 p-4">
              <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                Omitidas ({skipped.length})
              </p>
              <ul className="mt-2 space-y-1 text-xs text-slate-400">
                {skipped.map((fight, index) => (
                  <li key={`${fight.fighter_a}-${fight.fighter_b}-${index}`}>
                    {fight.fighter_a} vs {fight.fighter_b} ·{' '}
                    <span className="text-slate-500">{fight.reason}</span>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </Section>
      )}
    </div>
  )
}

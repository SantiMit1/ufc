import { useEffect, useMemo, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Link } from 'react-router-dom'
import EventList, { eventKey } from '../components/EventList'
import ProbabilityBar from '../components/ProbabilityBar'
import { ErrorBox, Metric, Section, Spinner } from '../components/ui'
import { api } from '../api/client'
import { methodLabel, resultLabel } from '../format'
import type { EventItem } from '../types'

export default function HistoryPage() {
  const [query, setQuery] = useState('')
  const [selected, setSelected] = useState<EventItem | null>(null)

  const historyQuery = useQuery({
    queryKey: ['history-events'],
    queryFn: () => api.listHistory(''),
    staleTime: 10 * 60 * 1000,
  })

  const items = useMemo(() => historyQuery.data?.items ?? [], [historyQuery.data])
  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase()
    if (!q) return items
    return items.filter((event) => event.event_name.toLowerCase().includes(q))
  }, [items, query])

  useEffect(() => {
    if (!selected && filtered.length > 0) setSelected(filtered[0])
  }, [filtered, selected])

  const detailQuery = useQuery({
    queryKey: ['history-event', selected?.event_name, selected?.date],
    queryFn: () => api.historyDetail(selected!.event_name, selected!.date),
    enabled: Boolean(selected),
    staleTime: Infinity,
  })

  const detail = detailQuery.data

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight text-white">Historial de eventos</h1>
        <p className="mt-1 text-sm text-slate-400">
          Probabilidades pre-pelea sin lookahead frente al resultado real. Se calcula al abrir cada evento y queda
          en caché durante la sesión.
        </p>
      </div>

      <div className="grid gap-6 lg:grid-cols-[340px_1fr]">
        <EventList
          items={filtered}
          total={filtered.length}
          selected={selected ? eventKey(selected) : null}
          onSelect={setSelected}
          query={query}
          onQuery={setQuery}
          loading={historyQuery.isLoading}
          error={historyQuery.error}
        />

        <div className="min-w-0 space-y-6">
          {!selected && (
            <div className="card p-10 text-center text-sm text-slate-500">
              Selecciona un evento para comparar predicción y resultado.
            </div>
          )}

          {selected && detailQuery.isFetching && (
            <div className="card p-8">
              <Spinner label="Calculando probabilidades históricas (puede tardar 1–2 s)…" />
            </div>
          )}

          {detailQuery.isError && <ErrorBox error={detailQuery.error} />}

          {detail && !detailQuery.isFetching && (
            <div className="animate-fade-up space-y-6">
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                <Metric label="Evaluadas" value={detail.metrics.n_evaluated} hint={`${detail.metrics.n_skipped} omitidas`} />
                <Metric
                  label="Acierto"
                  value={detail.metrics.accuracy === null ? '—' : `${(detail.metrics.accuracy * 100).toFixed(1)}%`}
                />
                <Metric
                  label="Log loss"
                  value={detail.metrics.log_loss === null ? '—' : detail.metrics.log_loss.toFixed(3)}
                  hint="menor es mejor"
                />
                <Metric
                  label="Brier"
                  value={detail.metrics.brier === null ? '—' : detail.metrics.brier.toFixed(3)}
                  hint="menor es mejor"
                />
              </div>

              <Section
                title={detail.event}
                subtitle={`${detail.date} · ${detail.n_fights} peleas`}
                right={<span className="chip">predicción pre-evento</span>}
              >
                {detail.predictions.length === 0 && (
                  <p className="text-sm text-slate-500">No hay peleas evaluables en este evento.</p>
                )}

                {detail.predictions.length > 0 && (
                  <div className="overflow-x-auto rounded-xl border border-slate-800">
                    <table className="table-base min-w-[820px]">
                      <thead>
                        <tr>
                          <th>Pelea</th>
                          <th>Categoría</th>
                          <th className="min-w-[170px]">Probabilidad</th>
                          <th>Favorito</th>
                          <th>Ganador</th>
                          <th className="text-center">Acierto</th>
                          <th>Método</th>
                        </tr>
                      </thead>
                      <tbody>
                        {detail.predictions.map((prediction, index) => {
                          const favoriteIsA = prediction.favorite === prediction.fighter_a
                          const winnerIsA = prediction.winner === prediction.fighter_a
                          return (
                            <tr
                              key={`${prediction.fighter_a}-${prediction.fighter_b}-${index}`}
                              className={
                                prediction.correct === true
                                  ? 'bg-emerald-400/[0.04]'
                                  : prediction.correct === false
                                    ? 'bg-rose-400/[0.04]'
                                    : undefined
                              }
                            >
                              <td>
                                <Link
                                  to={`/peleador?name=${encodeURIComponent(prediction.fighter_a)}`}
                                  className={`block text-sm transition ${winnerIsA ? 'font-semibold text-emerald-300 hover:text-emerald-300' : 'text-slate-300 hover:text-slate-100'}`}
                                >
                                  {prediction.fighter_a}
                                </Link>
                                <Link
                                  to={`/peleador?name=${encodeURIComponent(prediction.fighter_b)}`}
                                  className={`block text-sm transition ${!winnerIsA && prediction.has_result ? 'font-semibold text-emerald-300 hover:text-emerald-300' : 'text-slate-300 hover:text-slate-100'}`}
                                >
                                  {prediction.fighter_b}
                                </Link>
                              </td>
                              <td className="text-xs text-slate-400">{prediction.category}</td>
                              <td>
                                <ProbabilityBar
                                  nameA={prediction.fighter_a}
                                  nameB={prediction.fighter_b}
                                  probA={prediction.prob_a}
                                  probB={prediction.prob_b}
                                  compact
                                />
                              </td>
                              <td className={`text-xs font-medium ${favoriteIsA ? 'text-emerald-300' : 'text-sky-300'}`}>
                                <Link
                                  to={`/peleador?name=${encodeURIComponent(prediction.favorite)}`}
                                  className="transition hover:underline"
                                >
                                  {prediction.favorite}
                                </Link>
                              </td>
                              <td className="text-xs">
                                {prediction.has_result ? (
                                  <Link
                                    to={`/peleador?name=${encodeURIComponent(prediction.winner)}`}
                                    className="font-medium text-slate-100 transition hover:text-emerald-300"
                                  >
                                    {prediction.winner}
                                  </Link>
                                ) : (
                                  <span className="text-slate-500">
                                    {resultLabel(prediction.winner)}
                                  </span>
                                )}
                              </td>
                              <td className="text-center">
                                {prediction.correct === true ? (
                                  <span className="text-base font-bold text-emerald-400" title="Acierto">✓</span>
                                ) : prediction.correct === false ? (
                                  <span className="text-base font-bold text-rose-400" title="Fallo">✗</span>
                                ) : (
                                  <span className="text-slate-600">—</span>
                                )}
                              </td>
                              <td className="max-w-[170px] text-xs text-slate-400">
                                {methodLabel(prediction.method)}
                                {prediction.round ? ` · R${prediction.round}` : ''}
                                {prediction.time ? ` ${prediction.time}` : ''}
                              </td>
                            </tr>
                          )
                        })}
                      </tbody>
                    </table>
                  </div>
                )}

                {detail.skipped.length > 0 && (
                  <div className="mt-4 rounded-xl border border-slate-800 bg-slate-950/40 p-4">
                    <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                      Omitidas ({detail.skipped.length})
                    </p>
                    <ul className="mt-2 space-y-1 text-xs text-slate-400">
                      {detail.skipped.map((fight, index) => (
                        <li key={`${fight.fighter_a}-${fight.fighter_b}-${index}`}>
                          {fight.fighter_a} vs {fight.fighter_b} · <span className="text-slate-500">{fight.reason}</span>
                        </li>
                      ))}
                    </ul>
                  </div>
                )}
              </Section>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}

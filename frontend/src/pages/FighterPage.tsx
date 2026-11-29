import { useEffect, useState, type FormEvent } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Link, useSearchParams } from 'react-router-dom'
import EloChart from '../components/EloChart'
import FighterCombobox from '../components/FighterCombobox'
import { ErrorBox, Metric, ResultBadge, Section, Spinner } from '../components/ui'
import { api } from '../api/client'
import { methodLabel } from '../format'

function deltaLabel(value: number): string {
  return `${value > 0 ? '+' : ''}${value.toFixed(1)}`
}

export default function FighterPage() {
  const [searchParams, setSearchParams] = useSearchParams()
  const name = searchParams.get('name') ?? ''
  const [search, setSearch] = useState(name)

  useEffect(() => {
    setSearch(name)
  }, [name])

  const profileQuery = useQuery({
    queryKey: ['fighter', name],
    queryFn: () => api.fighter(name),
    enabled: Boolean(name),
    staleTime: 10 * 60 * 1000,
  })

  const profile = profileQuery.data
  const searchMatchesUrl = search.trim().toLowerCase() === name.trim().toLowerCase()

  const submitSearch = (event: FormEvent) => {
    event.preventDefault()
    const query = search.trim()
    if (query) setSearchParams({ name: query })
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-white">Perfil de peleador</h1>
          <p className="mt-1 text-sm text-slate-400">
            Récord, Elo, evolución y últimas peleas desde 2012.
          </p>
        </div>
        {profile && (
          <Link
            to={`/pelea?a=${encodeURIComponent(profile.fighter.name)}&peso=${encodeURIComponent(profile.division ?? 'Lightweight')}`}
            className="btn-primary"
          >
            Predecir una pelea
          </Link>
        )}
      </div>

      <form onSubmit={submitSearch} className="card max-w-xl p-4">
        <FighterCombobox
          label="Buscar peleador"
          value={search}
          onChange={setSearch}
          onSelect={(item) => setSearchParams({ name: item.name })}
          placeholder="Nombre del peleador…"
          autoFocus={!name}
        />
        <div className="mt-3 flex items-center justify-between gap-3">
          <p className="text-xs text-slate-500">
            Elegí una sugerencia o presioná Enter para buscar el nombre escrito.
          </p>
          <button type="submit" className="btn-ghost px-3 py-1.5 text-xs" disabled={!search.trim()}>
            Ver perfil
          </button>
        </div>
      </form>

      {!name && (
        <div className="card p-10 text-center text-sm text-slate-500">
          Busca un peleador para ver su perfil y su historial Elo.
        </div>
      )}

      {name && !searchMatchesUrl && (
        <div className="card p-8 text-center text-sm text-slate-400">
          Presioná “Ver perfil” o elegí una sugerencia para cargar el peleador.
        </div>
      )}

      {name && searchMatchesUrl && profileQuery.isLoading && (
        <div className="card p-8"><Spinner label="Cargando perfil…" /></div>
      )}
      {name && searchMatchesUrl && profileQuery.isError && <ErrorBox error={profileQuery.error} />}

      {profile && searchMatchesUrl && (
        <div className="animate-fade-up space-y-6">
          <div className="card p-5">
            <div className="flex flex-wrap items-start justify-between gap-4">
              <div>
                <h2 className="text-xl font-bold text-white">{profile.fighter.name}</h2>
                <p className="mt-1 text-sm text-slate-400">
                  {profile.division ?? 'Sin división'}
                  {profile.gender ? ` · ${profile.gender === 'women' ? 'femenino' : 'masculino'}` : ''}
                  {profile.fighter.stance && profile.fighter.stance !== 'Unknown' ? ` · ${profile.fighter.stance}` : ''}
                </p>
              </div>
              <div className="flex flex-wrap gap-2">
                <span className="chip">{profile.fighter.record}</span>
                <span className="chip">Elo {profile.fighter.elo.toFixed(1)}</span>
                {profile.fighter.last_fight_date && (
                  <span className="chip">última {profile.fighter.last_fight_date}</span>
                )}
              </div>
            </div>

            <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-4">
              <Metric label="Peleas (2012+)" value={profile.fighter.total_fights} />
              <Metric label="Edad" value={profile.fighter.age ?? '—'} />
              <Metric label="Altura" value={profile.fighter.height_cm ? `${profile.fighter.height_cm} cm` : '—'} />
              <Metric label="Alcance" value={profile.fighter.reach_cm ? `${profile.fighter.reach_cm} cm` : '—'} />
            </div>

            {profile.warnings.length > 0 && (
              <ul className="mt-4 space-y-1.5 rounded-xl border border-amber-400/20 bg-amber-400/5 p-3 text-xs text-amber-200">
                {profile.warnings.map((warning) => (
                  <li key={warning}>• {warning}</li>
                ))}
              </ul>
            )}
          </div>

          <Section title="Evolución del Elo" subtitle="Elo al final de cada pelea desde 2012.">
            <EloChart points={profile.elo_history} />
          </Section>

          <Section title="Últimas peleas" subtitle="Más recientes primero.">
            {profile.recent_fights.length === 0 ? (
              <p className="text-sm text-slate-500">Sin peleas registradas desde 2012.</p>
            ) : (
              <div className="overflow-x-auto rounded-xl border border-slate-800">
                <table className="table-base min-w-[680px]">
                  <thead>
                    <tr>
                      <th>Fecha</th>
                      <th>Rival</th>
                      <th className="text-center">Res.</th>
                      <th>Método</th>
                      <th>Evento</th>
                      <th className="text-right">Elo</th>
                    </tr>
                  </thead>
                  <tbody>
                    {profile.recent_fights.map((fight, index) => (
                      <tr key={`${fight.date}-${fight.opponent}-${index}`}>
                        <td className="text-xs tabular-nums text-slate-400">{fight.date}</td>
                        <td>
                          <Link
                            to={`/peleador?name=${encodeURIComponent(fight.opponent)}`}
                            className="text-sm font-medium text-slate-100 transition hover:text-emerald-300"
                          >
                            {fight.opponent}
                          </Link>
                          <span className="mt-0.5 block text-[11px] text-slate-500">{fight.category}</span>
                        </td>
                        <td className="text-center"><ResultBadge result={fight.result} /></td>
                        <td className="whitespace-nowrap text-xs text-slate-400">
                          {methodLabel(fight.method)}
                          {fight.round ? ` · R${fight.round}` : ''}
                          {fight.time ? ` ${fight.time}` : ''}
                        </td>
                        <td className="max-w-[220px] truncate text-xs text-slate-500" title={fight.event_name}>
                          {fight.event_name}
                        </td>
                        <td className="text-right text-xs tabular-nums">
                          <span className="text-slate-300">{fight.elo_after.toFixed(1)}</span>
                          <span className={`ml-1.5 ${fight.delta >= 0 ? 'text-emerald-400' : 'text-rose-400'}`}>
                            {deltaLabel(fight.delta)}
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </Section>

          <div className="grid gap-6 md:grid-cols-2">
            {profile.stats.map((section) => (
              <Section key={section.title} title={section.title}>
                <dl className="space-y-1.5">
                  {section.rows.map((row) => (
                    <div key={row.label} className="flex items-center justify-between gap-4 border-b border-slate-800/50 pb-1.5 last:border-0 last:pb-0">
                      <dt className="text-sm text-slate-400">{row.label}</dt>
                      <dd className="text-sm font-medium tabular-nums text-slate-100">{row.value ?? '—'}</dd>
                    </div>
                  ))}
                </dl>
              </Section>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}

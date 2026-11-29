import { useEffect, useMemo, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import RankingTable from '../components/RankingTable'
import { ErrorBox, Pill, Section, Spinner } from '../components/ui'
import { api } from '../api/client'

export default function RankingsPage() {
  const [gender, setGender] = useState<'all' | 'men' | 'women'>('all')
  const [windowYears, setWindowYears] = useState('2')
  const [view, setView] = useState<'divisions' | 'p4p'>('divisions')
  const [division, setDivision] = useState<string | null>(null)

  const rankingsQuery = useQuery({
    queryKey: ['rankings', gender, windowYears],
    queryFn: () => api.rankings(gender, windowYears, 3),
    staleTime: 10 * 60 * 1000,
  })

  const divisions = useMemo(() => rankingsQuery.data?.divisions ?? [], [rankingsQuery.data])

  useEffect(() => {
    if (!rankingsQuery.isSuccess) return
    if (divisions.length === 0) {
      setDivision(null)
      return
    }
    if (!division || !divisions.some((item) => item.name === division)) {
      setDivision(divisions[0].name)
    }
  }, [rankingsQuery.isSuccess, divisions, division])

  const activeDivision = divisions.find((item) => item.name === division)
  const data = rankingsQuery.data

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-white">Rankings Elo</h1>
          <p className="mt-1 text-sm text-slate-400">
            Por división (última pelea, con fallback si fue catchweight) y pound-for-pound separado por género.
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <div className="flex rounded-xl border border-slate-700 bg-slate-900 p-1">
            {(['divisions', 'p4p'] as const).map((value) => (
              <button
                key={value}
                type="button"
                onClick={() => setView(value)}
                className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                  view === value ? 'bg-slate-800 text-white' : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                {value === 'divisions' ? 'Por división' : 'P4P'}
              </button>
            ))}
          </div>
        </div>
      </div>

      <div className="card p-4">
        <div className="flex flex-wrap items-center gap-x-6 gap-y-4">
          <div>
            <span className="field-label">Género</span>
            <div className="flex flex-wrap gap-2">
              <Pill active={gender === 'all'} onClick={() => setGender('all')}>Todos</Pill>
              <Pill active={gender === 'men'} onClick={() => setGender('men')}>Hombres</Pill>
              <Pill active={gender === 'women'} onClick={() => setGender('women')}>Mujeres</Pill>
            </div>
          </div>

          <div>
            <span className="field-label">Actividad</span>
            <div className="flex flex-wrap gap-2">
              {[
                { value: '1', label: '1 año' },
                { value: '2', label: '2 años' },
                { value: '3', label: '3 años' },
                { value: '5', label: '5 años' },
                { value: 'all', label: 'Todos' },
              ].map((option) => (
                <Pill key={option.value} active={windowYears === option.value} onClick={() => setWindowYears(option.value)}>
                  {option.label}
                </Pill>
              ))}
            </div>
          </div>

          {data && (
            <p className="ml-auto text-xs text-slate-500">
              <span className="font-semibold text-slate-300">{data.counts.eligible}</span> elegibles ·{' '}
              {data.counts.men} hombres · {data.counts.women} mujeres · mínimo 3 peleas desde 2012
            </p>
          )}
        </div>
      </div>

      {rankingsQuery.isLoading && (
        <div className="card p-8"><Spinner label="Calculando rankings…" /></div>
      )}
      {rankingsQuery.isError && <ErrorBox error={rankingsQuery.error} />}

      {data && view === 'divisions' && (
        <Section
          title={activeDivision?.name ?? 'Divisiones'}
          subtitle="Elo actual ordenado de mayor a menor. La división se asigna por la última pelea en categoría estándar."
          right={
            <div className="flex max-w-full flex-wrap gap-1.5">
              {divisions.map((item) => (
                <Pill key={item.name} active={item.name === division} onClick={() => setDivision(item.name)}>
                  {item.name}
                </Pill>
              ))}
            </div>
          }
        >
          <RankingTable
            entries={activeDivision?.entries ?? []}
            emptyLabel="Sin peleadores elegibles con estos filtros."
          />
        </Section>
      )}

      {data && view === 'p4p' && (
        <div className="grid gap-6">
          {gender !== 'women' && (
            <Section title="P4P masculino" subtitle="Todos los pesos según el filtro de actividad.">
              <RankingTable entries={data.p4p.men} showDivision />
            </Section>
          )}
          {gender !== 'men' && (
            <Section title="P4P femenino" subtitle="Todos los pesos según el filtro de actividad.">
              <RankingTable entries={data.p4p.women} showDivision />
            </Section>
          )}
        </div>
      )}

      <div className="card p-4 text-xs text-slate-500">
        <p>
          <span className="font-semibold text-slate-300">Reglas:</span> Elo calculado desde 2012 (igual que el modelo),
          sin decaimiento adicional hasta la próxima pelea. División = categoría de la última pelea; si fue catch weight,
          open weight o super heavyweight, se usa la última categoría estándar. El género se infiere de las divisiones
          femeninas del historial. Ventana por defecto: 2 años.
        </p>
      </div>
    </div>
  )
}

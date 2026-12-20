import { useEffect, useState, type FormEvent } from 'react'
import { useMutation, useQuery } from '@tanstack/react-query'
import { Link, useSearchParams } from 'react-router-dom'
import FighterCombobox from '../components/FighterCombobox'
import ProbabilityBar from '../components/ProbabilityBar'
import ShapChart from '../components/ShapChart'
import StatTable from '../components/StatTable'
import { ErrorBox, Section, Spinner } from '../components/ui'
import { api } from '../api/client'
import type { FighterSummary } from '../types'

const FALLBACK_CLASSES = [
  'Flyweight',
  'Bantamweight',
  'Featherweight',
  'Lightweight',
  'Welterweight',
  'Middleweight',
  'Light Heavyweight',
  'Heavyweight',
  "Women's Strawweight",
  "Women's Flyweight",
  "Women's Bantamweight",
  "Women's Featherweight",
  'Catch Weight',
]

function initialRounds(value: string | null): number {
  return Number(value) === 5 ? 5 : 3
}

function FighterCard({ fighter }: { fighter: FighterSummary }) {
  return (
    <div className="rounded-xl border border-slate-800 bg-slate-950/50 p-4">
      <div className="flex items-start justify-between gap-3">
        <div>
          <Link
            to={`/peleador?name=${encodeURIComponent(fighter.name)}`}
            className="text-base font-semibold text-slate-100 transition hover:text-emerald-300"
          >
            {fighter.name}
          </Link>
          <p className="mt-0.5 text-xs text-slate-500">
            {fighter.division ?? 'Sin división'}
            {fighter.gender === 'women' ? ' · femenino' : ''}
          </p>
        </div>
        <span className="chip">Elo {fighter.elo.toFixed(0)}</span>
      </div>
      <dl className="mt-3 grid grid-cols-2 gap-x-4 gap-y-1.5 text-xs">
        <div className="flex justify-between gap-2">
          <dt className="text-slate-500">Récord</dt>
          <dd className="font-medium tabular-nums text-slate-200">{fighter.record}</dd>
        </div>
        <div className="flex justify-between gap-2">
          <dt className="text-slate-500">Edad</dt>
          <dd className="font-medium tabular-nums text-slate-200">{fighter.age ?? '—'}</dd>
        </div>
        <div className="flex justify-between gap-2">
          <dt className="text-slate-500">Altura</dt>
          <dd className="font-medium tabular-nums text-slate-200">
            {fighter.height_cm ? `${fighter.height_cm} cm` : '—'}
          </dd>
        </div>
        <div className="flex justify-between gap-2">
          <dt className="text-slate-500">Alcance</dt>
          <dd className="font-medium tabular-nums text-slate-200">
            {fighter.reach_cm ? `${fighter.reach_cm} cm` : '—'}
          </dd>
        </div>
        <div className="flex justify-between gap-2">
          <dt className="text-slate-500">Guardia</dt>
          <dd className="font-medium text-slate-200">{fighter.stance}</dd>
        </div>
        <div className="flex justify-between gap-2">
          <dt className="text-slate-500">Peleas</dt>
          <dd className="font-medium tabular-nums text-slate-200">{fighter.total_fights}</dd>
        </div>
      </dl>
    </div>
  )
}

export default function FightPage() {
  const [searchParams, setSearchParams] = useSearchParams()
  const [fighterA, setFighterA] = useState(searchParams.get('a') ?? '')
  const [fighterB, setFighterB] = useState(searchParams.get('b') ?? '')
  const [category, setCategory] = useState(searchParams.get('peso') ?? 'Lightweight')
  const [rounds, setRounds] = useState(initialRounds(searchParams.get('rounds')))
  const [ignoreAge, setIgnoreAge] = useState(false)
  const [explain, setExplain] = useState(false)

  useEffect(() => {
    setFighterA(searchParams.get('a') ?? '')
    setFighterB(searchParams.get('b') ?? '')
    const weight = searchParams.get('peso')
    if (weight) setCategory(weight)
    const parsedRounds = Number(searchParams.get('rounds'))
    if (parsedRounds === 3 || parsedRounds === 5) setRounds(parsedRounds)
  }, [searchParams])

  const classesQuery = useQuery({
    queryKey: ['weight-classes'],
    queryFn: api.weightClasses,
    staleTime: Infinity,
  })
  const weightClasses = classesQuery.data?.weight_classes ?? FALLBACK_CLASSES

  const mutation = useMutation({
    mutationFn: api.predictFight,
    onSuccess: () => {
      window.setTimeout(
        () => document.getElementById('resultado')?.scrollIntoView({ behavior: 'smooth', block: 'start' }),
        60,
      )
    },
  })

  const reset = () => mutation.reset()

  const submit = (event: FormEvent) => {
    event.preventDefault()
    if (!fighterA.trim() || !fighterB.trim() || fighterA === fighterB) return
    setSearchParams(
      {
        a: fighterA.trim(),
        b: fighterB.trim(),
        peso: category,
        rounds: String(rounds),
      },
      { replace: true },
    )
    mutation.mutate({
      fighter_a: fighterA.trim(),
      fighter_b: fighterB.trim(),
      weight_class: category,
      rounds,
      ignore_age: ignoreAge,
      explain,
    })
  }

  const swap = () => {
    setFighterA(fighterB)
    setFighterB(fighterA)
    reset()
  }

  const result = mutation.data
  const resultFresh =
    result !== undefined &&
    result.fighter_a.name.toLowerCase() === fighterA.trim().toLowerCase() &&
    result.fighter_b.name.toLowerCase() === fighterB.trim().toLowerCase()

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-white">Predecir una pelea</h1>
          <p className="mt-1 text-sm text-slate-400">
            Probabilidad calibrada del ensemble (LightGBM + XGBoost + regresión logística) promediando ambos órdenes.
          </p>
        </div>
        <Link to="/modelo" className="text-xs font-medium text-slate-400 transition hover:text-emerald-300">
          Ver métricas del modelo →
        </Link>
      </div>

      <form onSubmit={submit} className="card p-5">
        <div className="grid items-end gap-4 lg:grid-cols-[1fr_auto_1fr]">
          <FighterCombobox
            label="Peleador A"
            value={fighterA}
            onChange={(value) => {
              setFighterA(value)
              reset()
            }}
            onSelect={(item) => {
              if (item.division && weightClasses.includes(item.division)) setCategory(item.division)
              reset()
            }}
            autoFocus
          />
          <button
            type="button"
            onClick={swap}
            className="btn-ghost h-[42px] px-3 lg:mb-0"
            title="Intercambiar peleadores"
            aria-label="Intercambiar peleadores"
          >
            ⇄
          </button>
          <FighterCombobox
            label="Peleador B"
            value={fighterB}
            onChange={(value) => {
              setFighterB(value)
              reset()
            }}
          />
        </div>

        <div className="mt-4 grid gap-4 sm:grid-cols-2 lg:grid-cols-4 lg:items-end">
          <div>
            <label className="field-label" htmlFor="weight-class">Categoría de peso</label>
            <select
              id="weight-class"
              className="input"
              value={category}
              onChange={(event) => {
                setCategory(event.target.value)
                reset()
              }}
            >
              {weightClasses.map((item) => (
                <option key={item} value={item}>{item}</option>
              ))}
            </select>
          </div>

          <div>
            <span className="field-label">Rounds</span>
            <div className="flex rounded-xl border border-slate-700 bg-slate-950/80 p-1">
              {[3, 5].map((value) => (
                <button
                  key={value}
                  type="button"
                  onClick={() => {
                    setRounds(value)
                    reset()
                  }}
                  className={`flex-1 rounded-lg px-3 py-1.5 text-sm font-semibold transition ${
                    rounds === value ? 'bg-slate-800 text-white' : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  {value}
                </button>
              ))}
            </div>
          </div>

          <label className="flex items-center gap-2 pb-2 text-sm text-slate-300">
            <input
              type="checkbox"
              className="h-4 w-4 rounded border-slate-600 bg-slate-900 accent-emerald-500"
              checked={explain}
              onChange={(event) => {
                setExplain(event.target.checked)
                reset()
              }}
            />
            Explicación SHAP
          </label>

          <label className="flex items-center gap-2 pb-2 text-sm text-slate-300">
            <input
              type="checkbox"
              className="h-4 w-4 rounded border-slate-600 bg-slate-900 accent-emerald-500"
              checked={ignoreAge}
              onChange={(event) => {
                setIgnoreAge(event.target.checked)
                reset()
              }}
            />
            Ignorar edad
          </label>
        </div>

        <div className="mt-5 flex flex-wrap items-center gap-3">
          <button
            type="submit"
            className="btn-primary"
            disabled={!fighterA.trim() || !fighterB.trim() || fighterA === fighterB || mutation.isPending}
          >
            {mutation.isPending ? 'Calculando…' : 'Predecir pelea'}
          </button>
          {fighterA && fighterB && fighterA === fighterB && (
            <span className="text-xs text-amber-300">Elige dos peleadores distintos.</span>
          )}
          <span className="text-xs text-slate-500">
            La categoría sí entra al modelo; los rounds son informativos.
          </span>
        </div>
      </form>

      {mutation.isPending && (
        <div className="card p-8">
          <Spinner label={explain ? 'Calculando probabilidades y explicación…' : 'Calculando probabilidades…'} />
        </div>
      )}

      {mutation.isError && <ErrorBox error={mutation.error} />}

      {result && resultFresh && !mutation.isPending && (
        <div id="resultado" className="animate-fade-up space-y-6">
          <Section
            title="Predicción"
            subtitle={`${result.category} · ${result.rounds} rounds${result.ignore_age ? ' · edad ignorada' : ''}`}
            right={<span className="chip">Modelo calibrado</span>}
          >
            <ProbabilityBar
              nameA={result.fighter_a.name}
              nameB={result.fighter_b.name}
              probA={result.prob_a}
              probB={result.prob_b}
            />
            <p className="mt-4 text-sm text-slate-300">
              Favorito: <span className="font-semibold text-emerald-300">{result.favorite}</span>
              {' '}({`${(Math.max(result.prob_a, result.prob_b) * 100).toFixed(1)}%`})
            </p>

            {result.warnings.length > 0 && (
              <ul className="mt-4 space-y-1.5 rounded-xl border border-amber-400/20 bg-amber-400/5 p-3 text-xs text-amber-200">
                {result.warnings.map((warning) => (
                  <li key={warning}>• {warning}</li>
                ))}
              </ul>
            )}

            <div className="mt-5 grid gap-4 md:grid-cols-2">
              <FighterCard fighter={result.fighter_a} />
              <FighterCard fighter={result.fighter_b} />
            </div>
          </Section>

          <Section title="Comparativa de estadísticas" subtitle="Estado previo a la pelea, sin lookahead.">
            <StatTable
              sections={result.stats}
              nameA={result.fighter_a.name}
              nameB={result.fighter_b.name}
            />
          </Section>

          {result.shap.length > 0 && (
            <Section
              title="Explicación SHAP"
              subtitle="Principales features que empujan la predicción del modelo."
            >
              <ShapChart entries={result.shap} />
            </Section>
          )}
        </div>
      )}
    </div>
  )
}

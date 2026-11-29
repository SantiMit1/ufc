import type { ReactNode } from 'react'
import { ApiError } from '../api/client'

export function Spinner({ label }: { label?: string }) {
  return (
    <div className="flex items-center gap-3 text-sm text-slate-400">
      <span className="h-4 w-4 animate-spin rounded-full border-2 border-slate-600 border-t-emerald-400" />
      {label ?? 'Cargando…'}
    </div>
  )
}

export function ErrorBox({ error }: { error: unknown }) {
  const apiError = error instanceof ApiError ? error : null
  const message = error instanceof Error ? error.message : String(error)
  return (
    <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-4 text-sm text-rose-200">
      <p className="font-semibold">{message}</p>
      {apiError && apiError.suggestions.length > 0 && (
        <p className="mt-2 text-rose-200/80">
          Quizá quisiste decir:{' '}
          <span className="font-medium text-rose-100">{apiError.suggestions.join(', ')}</span>
        </p>
      )}
      {apiError && apiError.matches.length > 0 && (
        <ul className="mt-2 space-y-1 text-rose-200/80">
          {apiError.matches.slice(0, 8).map((match) => (
            <li key={`${match.event_name}-${match.date}`}>
              {match.event_name} · {match.date}
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}

export function Section({
  title,
  subtitle,
  right,
  children,
  className = '',
}: {
  title: string
  subtitle?: string
  right?: ReactNode
  children: ReactNode
  className?: string
}) {
  return (
    <section className={`card animate-fade-up ${className}`}>
      <header className="flex flex-wrap items-start justify-between gap-3 border-b border-slate-800/80 px-5 py-4">
        <div>
          <h2 className="text-base font-semibold text-slate-100">{title}</h2>
          {subtitle && <p className="mt-0.5 text-sm text-slate-400">{subtitle}</p>}
        </div>
        {right}
      </header>
      <div className="p-5">{children}</div>
    </section>
  )
}

export function Metric({ label, value, hint }: { label: string; value: ReactNode; hint?: string }) {
  return (
    <div className="rounded-xl border border-slate-800 bg-slate-950/50 px-4 py-3">
      <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">{label}</p>
      <p className="mt-1 text-xl font-semibold tabular-nums text-slate-100">{value}</p>
      {hint && <p className="mt-0.5 text-xs text-slate-500">{hint}</p>}
    </div>
  )
}

const RESULT_STYLES: Record<string, string> = {
  W: 'border-emerald-400/30 bg-emerald-400/10 text-emerald-300',
  L: 'border-rose-400/30 bg-rose-400/10 text-rose-300',
  D: 'border-slate-500/30 bg-slate-500/10 text-slate-300',
}

export function ResultBadge({ result }: { result: string }) {
  const style = RESULT_STYLES[result] ?? RESULT_STYLES.D
  return (
    <span className={`inline-flex h-6 w-6 items-center justify-center rounded-md border text-xs font-bold ${style}`}>
      {result}
    </span>
  )
}

export function Pill({
  active,
  onClick,
  children,
}: {
  active: boolean
  onClick: () => void
  children: ReactNode
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      className={`rounded-full border px-3 py-1.5 text-xs font-semibold transition ${
        active
          ? 'border-emerald-400/40 bg-emerald-400/15 text-emerald-200'
          : 'border-slate-700 bg-slate-900 text-slate-400 hover:border-slate-500 hover:text-slate-200'
      }`}
    >
      {children}
    </button>
  )
}

export function EmptyState({ title, detail }: { title: string; detail?: string }) {
  return (
    <div className="rounded-xl border border-dashed border-slate-700 px-5 py-10 text-center">
      <p className="text-sm font-medium text-slate-300">{title}</p>
      {detail && <p className="mt-1 text-sm text-slate-500">{detail}</p>}
    </div>
  )
}

import type { EventItem } from '../types'
import { Spinner } from './ui'

export function eventKey(event: EventItem): string {
  return `${event.event_name}|${event.date}`
}

export default function EventList({
  items,
  total,
  selected,
  onSelect,
  query,
  onQuery,
  loading,
  error,
}: {
  items: EventItem[]
  total: number
  selected: string | null
  onSelect: (event: EventItem) => void
  query: string
  onQuery: (value: string) => void
  loading: boolean
  error?: unknown
}) {
  return (
    <div className="card flex max-h-[72vh] flex-col overflow-hidden">
      <div className="border-b border-slate-800 p-4">
        <label className="field-label" htmlFor="event-search">Buscar evento</label>
        <input
          id="event-search"
          className="input"
          placeholder="UFC 334, Fight Night…"
          value={query}
          onChange={(event) => onQuery(event.target.value)}
        />
        <p className="mt-2 text-xs text-slate-500">{total} evento(s)</p>
      </div>

      <div className="min-h-0 flex-1 overflow-y-auto p-2">
        {loading && <div className="p-4"><Spinner label="Cargando eventos…" /></div>}
        {error instanceof Error && <p className="p-4 text-sm text-rose-300">{error.message}</p>}
        {!loading && items.length === 0 && (
          <p className="p-4 text-sm text-slate-500">Sin eventos que coincidan.</p>
        )}
        {items.map((event) => {
          const key = eventKey(event)
          const active = key === selected
          return (
            <button
              key={key}
              type="button"
              onClick={() => onSelect(event)}
              className={`mb-1 w-full rounded-xl border px-3 py-2.5 text-left transition ${
                active
                  ? 'border-emerald-400/30 bg-emerald-400/10'
                  : 'border-transparent hover:border-slate-700 hover:bg-slate-800/50'
              }`}
            >
              <span className="flex items-start justify-between gap-3">
                <span className="min-w-0">
                  <span className={`block truncate text-sm font-medium ${active ? 'text-emerald-200' : 'text-slate-200'}`}>
                    {event.event_name}
                  </span>
                  <span className="mt-0.5 block text-xs text-slate-500">
                    {event.date} · {event.n_fights} pelea(s)
                    {event.n_results > 0 ? ` · ${event.n_results} con resultado` : ''}
                  </span>
                </span>
              </span>
            </button>
          )
        })}
      </div>
    </div>
  )
}

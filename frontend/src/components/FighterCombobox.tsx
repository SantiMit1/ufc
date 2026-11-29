import { useEffect, useId, useMemo, useRef, useState, type KeyboardEvent } from 'react'
import { useQuery } from '@tanstack/react-query'
import { api } from '../api/client'
import type { FighterSearchItem } from '../types'

function useDebounced<T>(value: T, delay: number): T {
  const [debounced, setDebounced] = useState(value)
  useEffect(() => {
    const timer = window.setTimeout(() => setDebounced(value), delay)
    return () => window.clearTimeout(timer)
  }, [value, delay])
  return debounced
}

export default function FighterCombobox({
  label,
  value,
  onChange,
  onSelect,
  placeholder = 'Buscar peleador…',
  autoFocus = false,
}: {
  label: string
  value: string
  onChange: (value: string) => void
  onSelect?: (item: FighterSearchItem) => void
  placeholder?: string
  autoFocus?: boolean
}) {
  const [query, setQuery] = useState(value)
  const [open, setOpen] = useState(false)
  const [highlight, setHighlight] = useState(0)
  const containerRef = useRef<HTMLDivElement>(null)
  const inputRef = useRef<HTMLInputElement>(null)
  const listboxId = useId()
  const debounced = useDebounced(query.trim(), 180)

  useEffect(() => {
    setQuery(value)
  }, [value])

  const enabled = open
  const { data, isFetching } = useQuery({
    queryKey: ['fighters', debounced],
    queryFn: ({ signal }) => api.searchFighters(debounced, signal),
    enabled,
    staleTime: 5 * 60 * 1000,
  })
  const items = useMemo(() => data?.items ?? [], [data])

  useEffect(() => {
    setHighlight(0)
  }, [debounced, items.length])

  useEffect(() => {
    if (!open) return
    const onPointerDown = (event: MouseEvent) => {
      if (!containerRef.current?.contains(event.target as Node)) setOpen(false)
    }
    document.addEventListener('mousedown', onPointerDown)
    return () => document.removeEventListener('mousedown', onPointerDown)
  }, [open])

  const choose = (item: FighterSearchItem) => {
    setQuery(item.name)
    onChange(item.name)
    onSelect?.(item)
    setOpen(false)
    inputRef.current?.blur()
  }

  const onKeyDown = (event: KeyboardEvent<HTMLInputElement>) => {
    if (event.key === 'ArrowDown') {
      event.preventDefault()
      if (!open) setOpen(true)
      setHighlight((index) => Math.min(index + 1, Math.max(items.length - 1, 0)))
    } else if (event.key === 'ArrowUp') {
      event.preventDefault()
      setHighlight((index) => Math.max(index - 1, 0))
    } else if (event.key === 'Enter') {
      if (open && items[highlight]) {
        event.preventDefault()
        choose(items[highlight])
      }
    } else if (event.key === 'Escape') {
      setOpen(false)
    }
  }

  return (
    <div ref={containerRef} className="relative">
      <label className="field-label">{label}</label>
      <div className="relative">
        <input
          ref={inputRef}
          className="input pr-9"
          value={query}
          placeholder={placeholder}
          autoFocus={autoFocus}
          role="combobox"
          aria-expanded={open}
          aria-autocomplete="list"
          aria-controls={listboxId}
          aria-activedescendant={
            open && items[highlight] ? `${listboxId}-${highlight}` : undefined
          }
          onFocus={() => setOpen(true)}
          onBlur={(event) => {
            if (!containerRef.current?.contains(event.relatedTarget as Node)) {
              window.setTimeout(() => setOpen(false), 100)
            }
          }}
          onChange={(event) => {
            setQuery(event.target.value)
            onChange(event.target.value)
            setOpen(true)
          }}
          onKeyDown={onKeyDown}
        />
        {query && (
          <button
            type="button"
            aria-label="Limpiar"
            className="absolute top-1/2 right-2.5 -translate-y-1/2 rounded-md p-1 text-slate-500 transition hover:bg-slate-800 hover:text-slate-200"
            onClick={() => {
              setQuery('')
              onChange('')
              setOpen(true)
              inputRef.current?.focus()
            }}
          >
            ×
          </button>
        )}
        {isFetching && !query && (
          <span className="absolute top-1/2 right-9 h-3.5 w-3.5 -translate-y-1/2 animate-spin rounded-full border-2 border-slate-700 border-t-emerald-400" />
        )}
      </div>

      {open && (
        <div
          id={listboxId}
          role="listbox"
          className="absolute z-40 mt-1.5 max-h-80 w-full overflow-auto rounded-xl border border-slate-700 bg-slate-900 p-1.5 shadow-2xl shadow-black/50"
        >
          {isFetching && items.length === 0 && (
            <p className="px-3 py-2 text-sm text-slate-500">Buscando…</p>
          )}
          {!isFetching && items.length === 0 && (
            <p className="px-3 py-2 text-sm text-slate-500">
              {query ? 'Sin coincidencias.' : 'No hay peleadores disponibles.'}
            </p>
          )}
          {items.map((item, index) => (
            <button
              key={item.name}
              id={`${listboxId}-${index}`}
              type="button"
              role="option"
              aria-selected={index === highlight}
              className={`flex w-full items-center gap-3 rounded-lg px-3 py-2 text-left transition ${
                index === highlight ? 'bg-slate-800' : 'hover:bg-slate-800/70'
              }`}
              onMouseDown={(event) => event.preventDefault()}
              onMouseEnter={() => setHighlight(index)}
              onClick={() => choose(item)}
            >
              <span className="min-w-0 flex-1">
                <span className="block truncate text-sm font-medium text-slate-100">{item.name}</span>
                <span className="block text-xs text-slate-500">
                  {item.division ?? 'Sin división'}
                  {item.last_fight_date ? ` · última ${item.last_fight_date}` : ''}
                </span>
              </span>
              <span className="shrink-0 text-right">
                <span className="block text-xs font-semibold tabular-nums text-slate-300">{item.elo}</span>
                <span className="block text-[11px] tabular-nums text-slate-500">{item.record}</span>
              </span>
            </button>
          ))}
        </div>
      )}
    </div>
  )
}

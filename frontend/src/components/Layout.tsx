import { useEffect, useRef, useState } from 'react'
import { NavLink, Outlet } from 'react-router-dom'

const NAV = [
  { to: '/', label: 'Próximo' },
  { to: '/pelea', label: 'Pelea' },
  { to: '/historial', label: 'Historial' },
  { to: '/rankings', label: 'Rankings' },
  { to: '/modelo', label: 'Modelo' },
]

function NavItems({ onNavigate }: { onNavigate?: () => void }) {
  return (
    <>
      {NAV.map((item) => (
        <NavLink
          key={item.to}
          to={item.to}
          end={item.to === '/'}
          onClick={onNavigate}
          className={({ isActive }) =>
            `whitespace-nowrap rounded-lg px-3 py-1.5 text-sm font-medium transition ${
              isActive
                ? 'bg-slate-800 text-white'
                : 'text-slate-400 hover:bg-slate-900 hover:text-slate-200'
            }`
          }
        >
          {item.label}
        </NavLink>
      ))}
    </>
  )
}

export default function Layout() {
  const [open, setOpen] = useState(false)
  const headerRef = useRef<HTMLElement>(null)
  const burgerRef = useRef<HTMLButtonElement>(null)

  useEffect(() => {
    if (!open) return

    function handleKeyDown(event: KeyboardEvent) {
      if (event.key === 'Escape') {
        setOpen(false)
        burgerRef.current?.focus()
      }
    }

    // pointerdown, not click: a click listener added on open can catch that same opening click and self-close.
    function handleOutsidePointerDown(event: PointerEvent) {
      if (headerRef.current && !headerRef.current.contains(event.target as Node)) {
        setOpen(false)
        burgerRef.current?.focus()
      }
    }

    document.addEventListener('keydown', handleKeyDown)
    document.addEventListener('pointerdown', handleOutsidePointerDown)

    return () => {
      document.removeEventListener('keydown', handleKeyDown)
      document.removeEventListener('pointerdown', handleOutsidePointerDown)
    }
  }, [open])

  return (
    <div className="mx-auto flex min-h-screen w-full max-w-7xl flex-col px-4 pb-10 sm:px-6">
      <header
        ref={headerRef}
        className="sticky top-0 z-30 -mx-4 mb-6 border-b border-slate-800/70 bg-slate-950/80 px-4 py-3 backdrop-blur sm:-mx-6 sm:px-6"
      >
        <div className="flex flex-wrap items-center gap-x-6 gap-y-3">
          <NavLink to="/" className="group flex items-center gap-2.5">
            <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-emerald-500 font-black text-emerald-950 shadow-lg shadow-emerald-500/20">
              U
            </span>
            <span>
              <span className="block text-sm font-bold tracking-tight text-slate-100 group-hover:text-white">
                UFC Predictor
              </span>
              <span className="block text-[11px] text-slate-500">Stacking ensemble · Elo</span>
            </span>
          </NavLink>

          <nav
            aria-label="Principal"
            className="-mb-1 hidden flex-1 items-center gap-1 pb-1 sm:flex sm:flex-none"
          >
            <NavItems />
          </nav>

          <button
            ref={burgerRef}
            type="button"
            onClick={() => setOpen((value) => !value)}
            aria-label={open ? 'Cerrar menú' : 'Abrir menú'}
            aria-expanded={open}
            aria-controls="mobile-nav"
            className="ml-auto inline-flex h-9 w-9 items-center justify-center rounded-lg border border-slate-800 text-slate-300 transition hover:bg-slate-900 sm:hidden"
          >
            {open ? (
              <svg
                className="h-5 w-5"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2"
                strokeLinecap="round"
                aria-hidden="true"
              >
                <path d="M6 6l12 12" />
                <path d="M18 6L6 18" />
              </svg>
            ) : (
              <svg
                className="h-5 w-5"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2"
                strokeLinecap="round"
                aria-hidden="true"
              >
                <path d="M4 6h16" />
                <path d="M4 12h16" />
                <path d="M4 18h16" />
              </svg>
            )}
          </button>
        </div>

        <nav
          id="mobile-nav"
          aria-label="Menú móvil"
          aria-hidden={!open}
          className={`overflow-hidden transition-[max-height,opacity,transform,visibility] duration-200 ease-out motion-reduce:transition-none sm:hidden ${
            open
              ? 'max-h-80 translate-y-0 opacity-100 visible'
              : 'invisible max-h-0 -translate-y-1 opacity-0'
          }`}
        >
          <div
            className={`mt-2 flex flex-col gap-1 pt-2 ${
              open ? 'border-t border-slate-800/70' : 'border-t-0'
            }`}
          >
            <NavItems onNavigate={() => setOpen(false)} />
          </div>
        </nav>
      </header>

      <main className="flex-1">
        <Outlet />
      </main>

      <footer className="mt-12 border-t border-slate-800/70 pt-5 text-xs text-slate-600">
        Predicciones estadísticas con datos de ufcstats. Uso informativo; no es consejo de apuestas.
      </footer>
    </div>
  )
}

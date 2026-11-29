import { NavLink, Outlet } from 'react-router-dom'

const NAV = [
  { to: '/pelea', label: 'Pelea' },
  { to: '/historial', label: 'Historial' },
  { to: '/rankings', label: 'Rankings' },
  { to: '/modelo', label: 'Modelo' },
]

export default function Layout() {
  return (
    <div className="mx-auto flex min-h-screen w-full max-w-7xl flex-col px-4 pb-10 sm:px-6">
      <header className="sticky top-0 z-30 -mx-4 mb-6 border-b border-slate-800/70 bg-slate-950/80 px-4 py-3 backdrop-blur sm:-mx-6 sm:px-6">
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

          <nav className="-mb-1 flex flex-1 items-center gap-1 overflow-x-auto pb-1 sm:flex-none">
            {NAV.map((item) => (
              <NavLink
                key={item.to}
                to={item.to}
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
          </nav>

          <div className="ml-auto hidden items-center gap-2 text-xs text-slate-500 sm:flex">
            <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
            modelo local
            <a
              className="ml-1 rounded-md border border-slate-800 px-2 py-1 text-slate-400 transition hover:border-slate-600 hover:text-slate-200"
              href="/docs"
              target="_blank"
              rel="noreferrer"
            >
              API
            </a>
          </div>
        </div>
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

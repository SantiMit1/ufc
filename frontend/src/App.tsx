import { Route, Routes } from 'react-router-dom'
import { Analytics } from "@vercel/analytics/react"
import Layout from './components/Layout'
import FightPage from './pages/FightPage'
import FighterPage from './pages/FighterPage'
import HistoryPage from './pages/HistoryPage'
import ModelPage from './pages/ModelPage'
import NextEventPage from './pages/NextEventPage'
import RankingsPage from './pages/RankingsPage'

export default function App() {
  return (
    <>
      <Analytics />
      <Routes>
        <Route element={<Layout />}>
          <Route index element={<NextEventPage />} />
          <Route path="/proximo" element={<NextEventPage />} />
          <Route path="/pelea" element={<FightPage />} />
          <Route path="/historial" element={<HistoryPage />} />
          <Route path="/rankings" element={<RankingsPage />} />
          <Route path="/peleador" element={<FighterPage />} />
          <Route path="/modelo" element={<ModelPage />} />
          <Route
            path="*"
            element={
              <div className="card p-8 text-center text-slate-400">
                Página no encontrada.
              </div>
            }
          />
        </Route>
      </Routes>
    </>
  )
}

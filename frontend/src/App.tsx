import { Route, Routes } from 'react-router-dom'
import Layout from './components/Layout'
import FightPage from './pages/FightPage'

export default function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<FightPage />} />
        <Route path="/pelea" element={<FightPage />} />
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
  )
}

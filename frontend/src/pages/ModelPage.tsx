import { useQuery } from '@tanstack/react-query'
import { ErrorBox, Metric, Section, Spinner } from '../components/ui'
import { api } from '../api/client'

export default function ModelPage() {
  const modelQuery = useQuery({
    queryKey: ['model'],
    queryFn: api.model,
    staleTime: 10 * 60 * 1000,
  })

  const data = modelQuery.data

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight text-white">Modelo</h1>
        <p className="mt-1 text-sm text-slate-400">
          Estado del ensemble, métricas de test y snapshot de datos cargados en memoria.
        </p>
      </div>

      {modelQuery.isLoading && <div className="card p-8"><Spinner label="Cargando información del modelo…" /></div>}
      {modelQuery.isError && <ErrorBox error={modelQuery.error} />}

      {data && (
        <div className="animate-fade-up space-y-6">
          <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
            <Metric label="ROC-AUC (test)" value={data.model.test_roc_auc?.toFixed(4) ?? '—'} />
            <Metric label="Accuracy (test)" value={data.model.test_accuracy ? `${(data.model.test_accuracy * 100).toFixed(2)}%` : '—'} />
            <Metric label="Features" value={data.model.n_features} hint={`${data.model.n_raw_features} columnas crudas`} />
            <Metric
              label="Calibración"
              value={data.model.calibration.method ?? '—'}
              hint={
                data.model.calibration.cal_test_log_loss != null
                  ? `log loss ${data.model.calibration.cal_test_log_loss.toFixed(4)}`
                  : undefined
              }
            />
          </div>

          <div className="grid gap-6 lg:grid-cols-2">
            <Section title="Arquitectura" subtitle="Un solo modelo de probabilidad de victoria.">
              <ul className="space-y-2 text-sm text-slate-300">
                <li>• LightGBM + XGBoost + regresión logística con meta-modelo (stacking).</li>
                <li>• Validación temporal con <code className="text-emerald-300">TimeSeriesSplit</code>; sin lookahead.</li>
                <li>• Probabilidades calibradas (isotonic o Platt) ajustadas fuera de muestra.</li>
                <li>• Elo con K variable por experiencia y decaimiento por inactividad.</li>
                <li>• Predicción final promediando los dos órdenes A→B y B→A.</li>
              </ul>
              <div className="mt-4 rounded-xl border border-slate-800 bg-slate-950/50 p-3 text-xs text-slate-500">
                Tipo: <span className="text-slate-300">{data.model.type ?? '—'}</span> · composites:{' '}
                <span className="text-slate-300">{data.model.composite_method ?? '—'}</span>
                {data.model.calibration.n_oof != null && (
                  <> · OOF: <span className="text-slate-300">{data.model.calibration.n_oof}</span></>
                )}
              </div>
            </Section>

            <Section title="Snapshot de datos" subtitle="Artefactos cargados al arrancar el servidor.">
              <div className="grid grid-cols-2 gap-3">
                <Metric label="Peleas" value={data.data.fights} />
                <Metric label="Peleadores" value={data.data.fighters} />
                <Metric label="Eventos" value={data.data.events} />
                <Metric label="Fichas" value={data.data.fighters_cache} />
              </div>
              <p className="mt-3 text-xs text-slate-500">
                Rango: {data.data.first_date ?? '—'} → {data.data.last_date ?? '—'}
                <br />
                Cargado: {data.data.loaded_at}
                {data.warmup_ok ? ' · warmup OK' : ''}
              </p>
              <p className="mt-3 text-xs text-slate-500">
                Si ejecutas <code className="text-slate-300">ufc pipeline</code> o reentrenas, reinicia el servidor para
                recargar datos y modelo.
              </p>
            </Section>
          </div>

          <Section
            title="Importancia de features"
            subtitle="Ganancia relativa del modelo LightGBM base."
          >
            {data.plot.available && data.plot.url ? (
              <img
                src={data.plot.url}
                alt="Importancia de features del modelo"
                className="mx-auto max-h-[520px] rounded-xl border border-slate-800 bg-white p-2"
              />
            ) : (
              <p className="text-sm text-slate-500">
                No hay gráfico de importancia. Ejecuta <code className="text-slate-300">ufc train</code> sin{' '}
                <code className="text-slate-300">--no-plot</code>.
              </p>
            )}
          </Section>
        </div>
      )}
    </div>
  )
}

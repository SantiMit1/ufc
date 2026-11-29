export function methodLabel(method: string): string {
  if (!method) return '—'
  if (method.startsWith('KO/TKO')) return 'KO/TKO'
  if (method.startsWith('SUB')) return 'Sumisión'
  if (method.startsWith('U-DEC')) return 'Decisión unánime'
  if (method.startsWith('S-DEC')) return 'Decisión dividida'
  if (method.startsWith('M-DEC')) return 'Decisión mayoritaria'
  if (method.includes('DQ')) return 'Descalificación'
  if (method.startsWith('DEC')) return 'Decisión'
  return method
}

export function resultLabel(result: string): string {
  if (result === 'Draw') return 'Empate'
  if (result === 'No Contest') return 'Sin resultado'
  return result
}

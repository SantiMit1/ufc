const LABELS: Record<string, string> = {
  age_diff: 'Diferencia de edad',
  height_diff: 'Diferencia de altura',
  reach_diff: 'Diferencia de alcance',
  elo_diff: 'Diferencia de Elo',
  striking_strength_diff: 'Diferencia de striking',
  grappling_strength_diff: 'Diferencia de grappling',
  durability_diff: 'Diferencia de durabilidad',
  momentum_diff: 'Diferencia de momentum',
  experience_diff: 'Diferencia de experiencia',
  age_a: 'Edad (A)',
  age_b: 'Edad (B)',
  'category_Catch Weight': 'Categoría: Catch Weight',
  category_Featherweight: 'Categoría: Featherweight',
  category_Flyweight: 'Categoría: Flyweight',
  category_Heavyweight: 'Categoría: Heavyweight',
  'category_Light Heavyweight': 'Categoría: Light Heavyweight',
  category_Lightweight: 'Categoría: Lightweight',
  category_Middleweight: 'Categoría: Middleweight',
  category_Welterweight: 'Categoría: Welterweight',
  'category_Women\'s Bantamweight': "Categoría: Women's Bantamweight",
  'category_Women\'s Featherweight': "Categoría: Women's Featherweight",
  'category_Women\'s Flyweight': "Categoría: Women's Flyweight",
  'category_Women\'s Strawweight': "Categoría: Women's Strawweight",
  stance_a_Southpaw: 'Guardia A: Southpaw',
  stance_a_Switch: 'Guardia A: Switch',
  stance_a_Unknown: 'Guardia A: desconocida',
  stance_b_Southpaw: 'Guardia B: Southpaw',
  stance_b_Switch: 'Guardia B: Switch',
  stance_b_Unknown: 'Guardia B: desconocida',
}

export function featureLabel(feature: string): string {
  if (LABELS[feature]) return LABELS[feature]
  const fallback = feature
    .replace(/_diff$/, '')
    .replace(/_/g, ' ')
    .replace(/\b\w/g, (char) => char.toUpperCase())
  return fallback
}

export type Gender = 'men' | 'women'

export interface FighterSummary {
  name: string
  record: string
  wins: number
  losses: number
  draws: number
  no_contests: number
  total_fights: number
  elo: number
  stance: string
  height_cm: number | null
  reach_cm: number | null
  weight_lbs: number | null
  age: number | null
  last_fight_date: string | null
  last_fight_category: string | null
  division: string | null
  gender: Gender | null
  in_cache: boolean
  has_history: boolean
}

export interface StatRow {
  label: string
  a: string | null
  b: string | null
  diff: string | null
}

export interface StatSection {
  title: string
  rows: StatRow[]
}

export interface ProfileStatSection {
  title: string
  rows: { label: string; value: string | null }[]
}

export interface ShapEntry {
  feature: string
  value: number
  favors: string
}

export interface FightResponse {
  fighter_a: FighterSummary
  fighter_b: FighterSummary
  category: string
  rounds: number
  ignore_age: boolean
  prob_a: number
  prob_b: number
  favorite: string
  stats: StatSection[]
  shap: ShapEntry[]
  warnings: string[]
}

export interface FighterSearchItem {
  name: string
  record: string
  elo: number
  division: string | null
  gender: Gender | null
  last_fight_date: string | null
  has_history: boolean
  in_cache: boolean
}

export interface EventItem {
  event_name: string
  date: string
  n_fights: number
  n_results: number
  in_index: boolean
  scrapped: boolean
  status: 'upcoming' | 'past'
  predictable: boolean
}

export interface EventPrediction {
  fighter_a: string
  fighter_b: string
  category: string
  winner: string
  method: string
  round: number
  time: string
  has_result: boolean
  prob_a: number
  prob_b: number
  favorite: string
  correct: boolean | null
}

export interface SkippedFight {
  fighter_a: string
  fighter_b: string
  category: string
  winner: string
  method: string
  round: number
  time: string
  has_result: boolean
  reason: string
}

export interface EventMetrics {
  n_evaluated: number
  n_skipped: number
  accuracy: number | null
  log_loss: number | null
  brier: number | null
}

export interface EventPayload {
  event: string
  date: string
  n_fights: number
  predictions: EventPrediction[]
  skipped: SkippedFight[]
  metrics: EventMetrics
}

export interface NextEventPrediction {
  fighter_a: string
  fighter_b: string
  category: string
  prob_a: number
  prob_b: number
  favorite: string
}

export interface NextEventResponse {
  available: boolean
  reason?: string
  event?: string
  date?: string
  scraped_at?: string
  n_fights?: number
  predictions?: NextEventPrediction[]
  skipped?: { fighter_a: string; fighter_b: string; category: string; reason: string }[]
}

export interface EventListResponse {
  total: number
  items: EventItem[]
}

export interface RankingEntry {
  rank: number
  name: string
  elo: number
  wins: number
  losses: number
  draws: number
  no_contests: number
  total_fights: number
  last_fight_date: string
  last_fight_category: string
  division: string
  gender: Gender
  in_cache: boolean
  record: string
}

export interface RankingDivision {
  name: string
  entries: RankingEntry[]
}

export interface RankingsResponse {
  generated_at: string
  window_years: number | null
  min_fights: number
  gender: string
  counts: { eligible: number; men: number; women: number }
  divisions: RankingDivision[]
  p4p: { men: RankingEntry[]; women: RankingEntry[] }
}

export interface EloPoint {
  date: string
  elo: number
  delta: number
  result: string
  opponent: string
}

export interface RecentFight {
  date: string
  event_name: string
  category: string
  opponent: string
  result: string
  method: string
  round: number
  time: string
  elo_before: number
  elo_after: number
  delta: number
}

export interface FighterProfile {
  fighter: FighterSummary
  division: string | null
  gender: Gender | null
  age: number | null
  category: string
  stats: ProfileStatSection[]
  elo_history: EloPoint[]
  recent_fights: RecentFight[]
  warnings: string[]
}

export interface CalibrationInfo {
  method?: string
  n_oof?: number
  cal_test_log_loss?: number
  cal_test_brier?: number
  candidates?: Record<string, unknown>
}

export interface ModelInfo {
  model: {
    type: string | null
    n_features: number
    n_raw_features: number
    test_roc_auc: number | null
    test_accuracy: number | null
    composite_method: string | null
    calibration: CalibrationInfo
  }
  data: {
    fights: number
    fighters: number
    fighters_cache: number
    events: number
    first_date: string | null
    last_date: string | null
    loaded_at: string
  }
  plot: { available: boolean; url: string | null }
  warmup_ok: boolean
}

export interface HealthResponse {
  status: string
  loaded: boolean
  warmup_ok: boolean
  fights: number
  fighters: number
  events: number
  model_type: string | null
  started_at: string
}

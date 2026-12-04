import type {
  EventListResponse,
  EventPayload,
  FightResponse,
  FighterProfile,
  FighterSearchItem,
  HealthResponse,
  ModelInfo,
  NextEventResponse,
  RankingsResponse,
} from '../types'

export class ApiError extends Error {
  status: number
  suggestions: string[]
  matches: { event_name: string; date: string }[]

  constructor(
    message: string,
    status: number,
    suggestions: string[] = [],
    matches: { event_name: string; date: string }[] = [],
  ) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.suggestions = suggestions
    this.matches = matches
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(`/api${path}`, {
      headers: { 'Content-Type': 'application/json' },
      ...init,
    })
  } catch {
    throw new ApiError('No se pudo conectar con el servidor.', 0)
  }
  if (!response.ok) {
    type ValidationDetail = { loc?: (string | number)[]; msg?: string }
    let body: {
      detail?: string | ValidationDetail[]
      suggestions?: string[]
      matches?: { event_name: string; date: string }[]
    } = {}
    try {
      body = await response.json()
    } catch {
      /* ignore */
    }
    let message = `Error HTTP ${response.status}`
    if (typeof body.detail === 'string') {
      message = body.detail
    } else if (Array.isArray(body.detail)) {
      const parts = body.detail.map((item) => {
        const location = (item.loc ?? []).filter((part) => part !== 'body').join('.')
        return [location, item.msg].filter(Boolean).join(': ')
      })
      if (parts.length > 0) message = parts.join(' · ')
    }
    throw new ApiError(
      message,
      response.status,
      body.suggestions ?? [],
      body.matches ?? [],
    )
  }
  return (await response.json()) as T
}

function qs(params: Record<string, string | number | boolean | undefined>): string {
  const search = new URLSearchParams()
  for (const [key, value] of Object.entries(params)) {
    if (value !== undefined && value !== '') search.set(key, String(value))
  }
  const out = search.toString()
  return out ? `?${out}` : ''
}

export const api = {
  health: () => request<HealthResponse>('/health'),

  searchFighters: (query: string, signal?: AbortSignal) =>
    request<{ items: FighterSearchItem[] }>(
      `/fighters${qs({ q: query, limit: 20 })}`,
      { signal },
    ),

  weightClasses: () => request<{ weight_classes: string[] }>('/weight-classes'),

  predictFight: (body: {
    fighter_a: string
    fighter_b: string
    weight_class: string
    rounds: number
    ignore_age: boolean
    explain: boolean
  }) =>
    request<FightResponse>('/predict/fight', {
      method: 'POST',
      body: JSON.stringify(body),
    }),

  nextEvent: () => request<NextEventResponse>('/events/next'),

  listHistory: (query: string) =>
    request<EventListResponse>(`/events/history${qs({ q: query, limit: 2000 })}`),

  historyDetail: (name: string, date: string) =>
    request<EventPayload>(`/events/history/detail${qs({ event: name, date })}`),

  rankings: (gender: string, window: string, minFights: number) =>
    request<RankingsResponse>(
      `/rankings${qs({ gender, window, min_fights: minFights })}`,
    ),

  fighter: (name: string) =>
    request<FighterProfile>(`/fighter${qs({ name })}`),

  model: () => request<ModelInfo>('/model'),
}

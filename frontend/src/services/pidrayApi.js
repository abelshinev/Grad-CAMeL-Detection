
const API_BASE_URL = (
  import.meta.env.VITE_PIDRAY_API_URL
).replace(/\/$/, '')

async function request(endpoint, options = {}) {
  const response = await fetch(`${API_BASE_URL}${endpoint}`, options)

  if (!response.ok) {
    const error = await response.json().catch(() => ({}))

    throw new Error(
      error.detail || `API request failed: ${response.status}`
    )
  }

  return response.json()
}

export function checkHealth() {
  return request('/health')
}

export function getModelInfo() {
  return request('/model-info')
}

export function predictImage(file, options = {}) {
  const formData = new FormData()
  formData.append('file', file)

  const params = new URLSearchParams({
    conf: String(options.conf ?? 0.25),
    include_image: String(options.includeImage ?? true),
    explain: String(options.explain ?? false),
  })

  return request(`/predict?${params}`, {
    method: 'POST',
    body: formData,
  })
}

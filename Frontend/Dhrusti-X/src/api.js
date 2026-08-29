// DhrustiX API helper
// Uses direct backend URL to avoid Vite proxy restart requirement.
// CORS is configured on the backend for http://localhost:5173 and http://127.0.0.1:5173

const BACKEND = 'http://localhost:8000';

export async function analyzeImage(file) {
  const fd = new FormData();
  fd.append('image', file);

  let res;
  try {
    res = await fetch(`${BACKEND}/api/analyze`, { method: 'POST', body: fd });
  } catch (networkErr) {
    throw new Error('Cannot reach the analysis server. Make sure the backend is running on port 8000.');
  }

  if (!res.ok) {
    let msg = `Server error (${res.status})`;
    try {
      const j = await res.json();
      msg = j.detail || msg;
    } catch {}
    throw new Error(msg);
  }

  return res.json();
}

export function resolveResultUrl(relativeUrl) {
  // Backend returns e.g. "/api/results/overlay_abc.png"
  // We need the full URL since we're calling the backend directly
  return `${BACKEND}${relativeUrl}`;
}

export async function checkHealth() {
  try {
    const res = await fetch(`${BACKEND}/health`);
    return res.json();
  } catch {
    return { status: 'unreachable', model_loaded: false };
  }
}

export const API_URL = (import.meta.env.VITE_API_URL || "http://127.0.0.1:8000").replace(/\/+$/, "");

// The Render free tier sleeps when idle and models load lazily, so allow a long first request.
const TIMEOUT_MS = 180_000;

async function request(path, options = {}) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), TIMEOUT_MS);
  try {
    const res = await fetch(`${API_URL}${path}`, { ...options, signal: controller.signal });
    if (!res.ok) {
      console.log(`Request failed (${res.status})`);
      throw new Error(await errorMessage(res));
    }
    return await res.json();
  } catch (err) {
    if (err.name === "AbortError") {
      console.log("Request timed out");
      throw new Error("The request timed out. The server may still be starting up; please try again.");
    }
    if (err instanceof TypeError) {
      console.log("Could not reach the translation API");
      throw new Error("Could not reach the translation API. Check your connection or try again shortly.");
    }
    throw err;
  } finally {
    clearTimeout(timer);
  }
}

async function errorMessage(res) {
  try {
    const body = await res.json();
    const detail = body.detail;
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail) && detail.length) {
      return detail.map((d) => (d.msg || "").replace(/^Value error, /, "")).join("; ");
    }
  } catch {
    // fall through to the generic message
  }
  return `Request failed (${res.status})`;
}

export function getLanguages() {
  return request("/languages");
}

export function translate(text, source, target) {
  return request("/translate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, source, target }),
  });
}

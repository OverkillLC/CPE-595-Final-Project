import { useEffect, useMemo, useState } from "react";
import { getLanguages, translate } from "./api.js";
import authorPhoto from "../images/me.jpg";

const MAX_CHARS = 2000;

// Used until /languages responds (or if it fails), mirrors backend/app/main.py.
const FALLBACK = {
  languages: [
    { code: "en", name: "English" },
    { code: "es", name: "Spanish" },
    { code: "it", name: "Italian" },
  ],
  pairs: ["en", "es", "it"].flatMap((s) =>
    ["en", "es", "it"].filter((t) => t !== s).map((t) => ({ source: s, target: t }))
  ),
};

export default function App() {
  const [page, setPage] = useState(() => window.location.hash === "#about" ? "about" : "translate");
  const [meta, setMeta] = useState(FALLBACK);
  const [source, setSource] = useState("en");
  const [target, setTarget] = useState("es");
  const [text, setText] = useState("");
  const [result, setResult] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    function updatePage() {
      setPage(window.location.hash === "#about" ? "about" : "translate");
    }
    window.addEventListener("hashchange", updatePage);
    updatePage();
    return () => window.removeEventListener("hashchange", updatePage);
  }, []);

  useEffect(() => {
    getLanguages()
      .then(setMeta)
      .catch(() => {});
  }, []);

  const supported = useMemo(
    () => new Set(meta.pairs.map((p) => `${p.source}>${p.target}`)),
    [meta]
  );
  const targets = meta.languages.filter((l) => supported.has(`${source}>${l.code}`));
  const trimmed = text.trim();
  const canSubmit = !loading && trimmed.length > 0 && text.length <= MAX_CHARS && supported.has(`${source}>${target}`);

  function clearResult() {
    setResult("");
    setError("");
    setCopied(false);
  }

  function changeSource(code) {
    setSource(code);
    if (!supported.has(`${code}>${target}`)) {
      const next = meta.languages.find((l) => supported.has(`${code}>${l.code}`));
      if (next) setTarget(next.code);
    }
    clearResult();
  }

  function changeTarget(code) {
    setTarget(code);
    clearResult();
  }

  function swap() {
    if (!supported.has(`${target}>${source}`)) return;
    setSource(target);
    setTarget(source);
    if (result) setText(result);
    clearResult();
  }

  async function onSubmit(e) {
    e.preventDefault();
    if (!canSubmit) return;
    setLoading(true);
    clearResult();
    try {
      const data = await translate(text, source, target);
      setResult(data.translation ?? "");
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  async function copy() {
    try {
      await navigator.clipboard.writeText(result);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      setError("Could not copy to the clipboard.");
    }
  }

  return (
    <div className="app">
      <nav className="navigation" aria-label="Main navigation">
        <a href="#translate" aria-current={page === "translate" ? "page" : undefined}>Translate</a>
        <a href="#about" aria-current={page === "about" ? "page" : undefined}>About</a>
      </nav>
      <main>
      <div hidden={page !== "translate"}>
      <header className="page-header">
        <h1>MT Translator</h1>
        <p>English · Spanish · Italian, powered by MarianMT models.</p>
      </header>

      <form onSubmit={onSubmit}>
        <div className="lang-bar">
          <select aria-label="Source language" value={source} onChange={(e) => changeSource(e.target.value)}>
            {meta.languages.map((l) => (
              <option key={l.code} value={l.code}>
                {l.name}
              </option>
            ))}
          </select>
          <button
            type="button"
            className="swap"
            onClick={swap}
            disabled={!supported.has(`${target}>${source}`)}
            aria-label="Swap languages"
            title="Swap languages"
          >
            ⇄
          </button>
          <select aria-label="Target language" value={target} onChange={(e) => changeTarget(e.target.value)}>
            {targets.map((l) => (
              <option key={l.code} value={l.code}>
                {l.name}
              </option>
            ))}
          </select>
        </div>

        <div className="panes">
          <section className="pane">
            <textarea
              aria-label="Text to translate"
              placeholder="Enter text to translate…"
              value={text}
              onChange={(e) => {
                setText(e.target.value);
                setResult("");
              }}
              rows={8}
            />
            <div className={`counter${text.length > MAX_CHARS ? " over" : ""}`}>
              {text.length} / {MAX_CHARS}
            </div>
          </section>

          <section className="pane output" aria-live="polite">
            <div className="result">
              {loading ? (
                <span className="muted">Translating… the first request can take a minute while the server wakes up.</span>
              ) : (
                result || <span className="muted">Translation will appear here.</span>
              )}
            </div>
            <div className="actions">
              <button type="button" className="secondary" onClick={copy} disabled={!result}>
                {copied ? "Copied!" : "Copy"}
              </button>
            </div>
          </section>
        </div>

        {error && (
          <div className="error" role="alert">
            {error}
          </div>
        )}

        <button type="submit" className="primary" disabled={!canSubmit}>
          {loading ? "Translating…" : "Translate"}
        </button>
      </form>
      </div>
      <section hidden={page !== "about"} aria-labelledby="about-title">
        <header className="page-header">
          <h1 id="about-title">About</h1>
        </header>
        <div className="about-content">
          <img className="author-photo" src={authorPhoto} alt="Portrait of Jeffrey Busold" />
          <p>This application was developed by Jeffrey Busold as a final project for CPE 595 - Applied Machine Learning.
            Jeffrey is an Associate Application Developer at Automatic Data Processing (ADP), Inc., and a graduate student pursuing
            a master's degree in Computer Science. <br /> The application serves as a demonstration of translation using machine learning,
            and how it can be used to bridge language barriers.
          </p>
        </div>
      </section>
      </main>
    </div>
  );
}

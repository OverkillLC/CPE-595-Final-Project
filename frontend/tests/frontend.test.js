import assert from "node:assert/strict";
import { after, afterEach, before, describe, test } from "node:test";
import { JSDOM } from "jsdom";
import { createServer } from "vite";

const languages = {
  languages: [
    { code: "en", name: "English" },
    { code: "es", name: "Spanish" },
    { code: "it", name: "Italian" },
  ],
  pairs: [
    { source: "en", target: "es" },
    { source: "es", target: "en" },
    { source: "es", target: "it" },
  ],
};

const response = (body, status = 200) => ({
  ok: status >= 200 && status < 300,
  status,
  json: async () => body,
});

let dom;
let server;
let App;
let api;
let React;
let render;
let screen;
let fireEvent;
let waitFor;
let cleanup;
let originalFetch;

describe("frontend", () => {  
  before(async () => {
    dom = new JSDOM("<!doctype html><html><body></body></html>", { url: "http://localhost/" });
    globalThis.window = dom.window;
    globalThis.document = dom.window.document;
    Object.defineProperty(globalThis, "navigator", { configurable: true, value: dom.window.navigator });
    globalThis.HTMLElement = dom.window.HTMLElement;
    originalFetch = globalThis.fetch;
  
    React = await import("react");
    ({ render, screen, fireEvent, waitFor, cleanup } = await import("@testing-library/react"));
    server = await createServer({ server: { middlewareMode: true }, logLevel: "silent" });
    ({ default: App } = await server.ssrLoadModule("/src/App.jsx"));
    api = await server.ssrLoadModule("/src/api.js");
  });
  
  afterEach(() => {
    cleanup();
    globalThis.fetch = originalFetch;
    dom.window.history.replaceState(null, "", "/");
  });
  
  after(async () => {
    await server?.close();
    dom?.window.close();
  });
  
  async function renderApp(fetch) {
    globalThis.fetch = fetch;
    render(React.createElement(App));
    await waitFor(() => assert.equal(screen.getByLabelText("Target language").options.length, 1));
  }
  
  test("translates text with the selected pair and displays the response", async () => {
    const requests = [];
    await renderApp(async (url, options) => {
      requests.push({ url, options });
      return url.endsWith("/languages")
        ? response(languages)
        : response({ translation: "Hola" });
    });
  
    fireEvent.change(screen.getByLabelText("Text to translate"), { target: { value: "Hello" } });
    fireEvent.click(screen.getByRole("button", { name: "Translate" }));
    assert.ok(await screen.findByText("Hola"));
    const translation = requests.find((request) => request.url.endsWith("/translate"));
    assert.equal(translation.options.method, "POST");
    assert.equal(translation.options.headers["Content-Type"], "application/json");
    assert.deepEqual(JSON.parse(translation.options.body), { text: "Hello", source: "en", target: "es" });
  
    fireEvent.click(screen.getByRole("button", { name: "Swap languages" }));
    assert.equal(screen.getByLabelText("Text to translate").value, "Hola");
    assert.equal(screen.getByLabelText("Source language").value, "es");
    assert.equal(screen.getByLabelText("Target language").value, "en");
  });
  
  test("rejects blank and over-limit text but accepts 2000 characters", async () => {
    await renderApp(async () => response(languages));
    const input = screen.getByLabelText("Text to translate");
    const button = screen.getByRole("button", { name: "Translate" });
    assert.equal(button.disabled, true);
    fireEvent.change(input, { target: { value: "   " } });
    assert.equal(button.disabled, true);
    fireEvent.change(input, { target: { value: "a".repeat(2000) } });
    assert.equal(button.disabled, false);
    fireEvent.change(input, { target: { value: "a".repeat(2001) } });
    assert.equal(button.disabled, true);
    assert.ok(screen.getByText("2001 / 2000"));
  });
  
  test("limits targets to supported pairs and disables unsupported reverse pairs", async () => {
    await renderApp(async () => response(languages));
    fireEvent.change(screen.getByLabelText("Source language"), { target: { value: "es" } });
    const target = screen.getByLabelText("Target language");
    assert.deepEqual(Array.from(target.options, (option) => option.value), ["en", "it"]);
    fireEvent.change(target, { target: { value: "it" } });
    assert.equal(screen.getByRole("button", { name: "Swap languages" }).disabled, true);
  });
  
  test("shows API errors instead of a translation", async () => {
    await renderApp(async (url) => url.endsWith("/languages")
      ? response(languages)
      : response({ detail: "Unsupported language pair" }, 400));
    fireEvent.change(screen.getByLabelText("Text to translate"), { target: { value: "Hello" } });
    fireEvent.click(screen.getByRole("button", { name: "Translate" }));
    assert.equal((await screen.findByRole("alert")).textContent, "Unsupported language pair");
  });
  
  test("shows loading state and copies the completed translation", async () => {
    let resolveTranslation;
    const pending = new Promise((resolve) => { resolveTranslation = resolve; });
    let copied;
    Object.defineProperty(dom.window.navigator, "clipboard", {
      configurable: true,
      value: { writeText: async (text) => { copied = text; } },
    });
    try {
      await renderApp(async (url) => url.endsWith("/languages") ? response(languages) : pending);
      fireEvent.change(screen.getByLabelText("Text to translate"), { target: { value: "Hello" } });
      fireEvent.click(screen.getByRole("button", { name: "Translate" }));
      assert.equal(screen.getByRole("button", { name: "Translating…" }).disabled, true);
      resolveTranslation(response({ translation: "Hola" }));
      await screen.findByText("Hola");
      fireEvent.click(screen.getByRole("button", { name: "Copy" }));
      await screen.findByRole("button", { name: "Copied!" });
      assert.equal(copied, "Hola");
    } finally {
      resolveTranslation(response({ translation: "Hola" }));
      delete dom.window.navigator.clipboard;
    }
  });
  
  test("navigates to About and retains the translation input on return", async () => {
    await renderApp(async () => response(languages));
    fireEvent.change(screen.getByLabelText("Text to translate"), { target: { value: "Hello" } });
    dom.window.location.hash = "#about";
    assert.ok(await screen.findByRole("heading", { name: "About" }));
    assert.ok(screen.getByRole("img", { name: "Portrait of Jeffrey Busold" }));
    assert.equal(screen.getByRole("link", { name: "About" }).getAttribute("aria-current"), "page");
    dom.window.location.hash = "#translate";
    await waitFor(() => assert.equal(screen.getByLabelText("Text to translate").value, "Hello"));
  });
  
  test("converts validation and network errors into readable messages", async () => {
    globalThis.fetch = async () => response({ detail: [{ msg: "Value error, Texts must not be empty" }] }, 422);
    await assert.rejects(api.translate("", "en", "es"), { message: "Texts must not be empty" });
    globalThis.fetch = async () => { throw new TypeError("fetch failed"); };
    await assert.rejects(api.getLanguages(), {
      message: "Could not reach the translation API. Check your connection or try again shortly.",
    });
  });
});

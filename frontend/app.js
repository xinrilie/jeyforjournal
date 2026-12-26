(() => {
  "use strict";

  const STORAGE_CONFIG = "jejak.config.v1";
  const STORAGE_MESSAGES = "jejak.messages.v1";
  const MAX_MESSAGES = 40;
  const DEFAULT_BASE_URL = "https://patch-athletic-cameron-tender.trycloudflare.com";
  const CHAT_TIMEOUT_MS = 120000;
  const noteCache = new Map();

  const $ = (sel) => document.querySelector(sel);

  const setupView = $("#setup-view");
  const chatView = $("#chat-view");
  const composer = $("#composer");
  const emptyState = $("#empty-state");
  const messagesEl = $("#messages");
  const mainEl = $("#main");
  const openSettingsBtn = $("#open-settings");
  const setupForm = $("#setup-form");
  const setupBase = $("#setup-base");
  const setupKey = $("#setup-key");
  const setupError = $("#setup-error");
  const settingsDialog = $("#settings-dialog");
  const settingsForm = $("#settings-form");
  const settingsBase = $("#settings-base");
  const settingsKey = $("#settings-key");
  const settingsError = $("#settings-error");
  const chatForm = $("#chat-form");
  const chatInput = $("#chat-input");
  const sendBtn = $("#send-btn");
  const clearHistoryBtn = $("#clear-history");

  const state = {
    config: loadConfig(),
    messages: loadMessages(),
    loading: false,
  };

  class ApiError extends Error {
    constructor(status, detail) {
      super(detail || "Permintaan gagal");
      this.status = status;
      this.detail = detail;
    }
  }

  function loadConfig() {
    try {
      const raw = localStorage.getItem(STORAGE_CONFIG);
      if (!raw) return null;
      const parsed = JSON.parse(raw);
      if (!parsed || typeof parsed.baseUrl !== "string" || typeof parsed.apiKey !== "string") return null;
      return { baseUrl: parsed.baseUrl, apiKey: parsed.apiKey };
    } catch {
      return null;
    }
  }

  function normalizeBaseUrl(value) {
    return value.trim().replace(/\/+$/, "");
  }

  function loadMessages() {
    try {
      const raw = localStorage.getItem(STORAGE_MESSAGES);
      if (!raw) return [];
      const parsed = JSON.parse(raw);
      if (!Array.isArray(parsed)) return [];
      return parsed.filter((m) => m && typeof m === "object" && typeof m.role === "string" && typeof m.text === "string").slice(-MAX_MESSAGES);
    } catch {
      return [];
    }
  }

  function persistConfig() {
    if (state.config) localStorage.setItem(STORAGE_CONFIG, JSON.stringify(state.config));
    else localStorage.removeItem(STORAGE_CONFIG);
  }

  function persistMessages() {
    try {
      state.messages = state.messages.slice(-MAX_MESSAGES);
      localStorage.setItem(STORAGE_MESSAGES, JSON.stringify(state.messages));
    } catch {
      /* storage penuh / diblokir: riwayat tetap jalan di memori */
    }
  }

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function showError(node, message) {
    node.textContent = message;
    node.hidden = !message;
  }

  function setView() {
    const configured = Boolean(state.config);
    setupView.hidden = configured;
    chatView.hidden = !configured;
    composer.hidden = !configured;
    openSettingsBtn.hidden = !configured;
    if (!configured) {
      setupBase.value = DEFAULT_BASE_URL;
      setupKey.value = "";
      showError(setupError, "");
      return;
    }
    renderMessages();
    scrollToBottom(false);
  }

  function readConfigForm(baseInput, keyInput) {
    const baseUrl = normalizeBaseUrl(baseInput.value);
    const apiKey = keyInput.value.trim();
    if (!baseUrl || !apiKey) return { error: "URL backend dan API key wajib diisi." };
    try {
      const parsed = new URL(baseUrl);
      if (parsed.protocol !== "https:" && parsed.protocol !== "http:") {
        return { error: "URL backend harus diawali http:// atau https://." };
      }
    } catch {
      return { error: "URL backend tidak valid." };
    }
    return { baseUrl, apiKey };
  }

  function renderMarkdown(text) {
    let html;
    if (window.marked) {
      html = window.marked.parse(text, { gfm: true, breaks: true });
    } else {
      html = escapeHtml(text).replace(/\n/g, "<br>");
    }
    if (window.DOMPurify) {
      html = window.DOMPurify.sanitize(html, { USE_PROFILES: { html: true } });
    }
    const box = el("div", "answer");
    box.innerHTML = html;
    box.querySelectorAll("a").forEach((link) => {
      link.target = "_blank";
      link.rel = "noopener noreferrer";
    });
    return box;
  }

  function escapeHtml(value) {
    return value
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function obsidianToMarkdown(text) {
    return text
      .replace(/!\[\[([^\]|#]+)(?:#[^\]|]+)?(?:\|([^\]]+))?\]\]/g, (_, target, alias) => "*↳ " + (alias || target) + "*")
      .replace(/\[\[([^\]|#]+)(?:#[^\]|]+)?(?:\|([^\]]+))?\]\]/g, (_, target, alias) => alias || target);
  }

  async function fetchNote(path) {
    if (noteCache.has(path)) return noteCache.get(path);
    const response = await fetch(state.config.baseUrl + "/api/note?path=" + encodeURIComponent(path), {
      headers: { "X-API-Key": state.config.apiKey },
    });
    let data = null;
    try {
      data = await response.json();
    } catch {
      data = null;
    }
    if (!response.ok) {
      throw new ApiError(response.status, data && typeof data.detail === "string" ? data.detail : "");
    }
    const note = {
      title: data && typeof data.title === "string" ? data.title : "",
      content: data && typeof data.content === "string" ? data.content : "",
    };
    noteCache.set(path, note);
    return note;
  }

  function renderSources(sources) {
    const wrap = el("div", "sources-wrap");
    wrap.append(el("p", "sources-label", "Sumber · ketuk untuk membaca catatannya"));
    const list = el("div", "sources");
    sources.forEach((source, index) => {
      if (!source || typeof source !== "object") return;
      const path = typeof source.path === "string" ? source.path : "";
      const title = typeof source.title === "string" && source.title.trim()
        ? source.title.trim()
        : (path.split("/").pop() || "Catatan").replace(/\.md$/i, "");
      const excerpt = typeof source.excerpt === "string" ? source.excerpt : "";
      const details = el("details", "source");
      const summary = el("summary", "source-summary");
      summary.append(el("span", "source-num", String(index + 1)), el("span", "source-title", title));
      const body = el("div", "source-body");
      if (path) {
        body.append(el("p", "source-path", path));
        const preview = el("p", "source-excerpt", excerpt || "Memuat catatan…");
        const status = el("p", "source-status", "Memuat catatan lengkap…");
        status.hidden = true;
        const contentBox = el("div", "source-content");
        contentBox.hidden = true;
        body.append(preview, status, contentBox);

        let loading = false;
        let loaded = false;
        details.addEventListener("toggle", () => {
          if (!details.open || loaded || loading || !state.config) return;
          loading = true;
          status.hidden = false;
          fetchNote(path)
            .then((note) => {
              loaded = true;
              status.hidden = true;
              preview.hidden = true;
              const markdown = obsidianToMarkdown(note.content || "");
              contentBox.replaceChildren(renderMarkdown(markdown || "(catatan kosong)"));
              contentBox.hidden = false;
            })
            .catch((error) => {
              status.hidden = true;
              const message = error instanceof ApiError && error.status === 401
                ? "API key tidak valid. Periksa Pengaturan."
                : "Gagal memuat catatan lengkap.";
              contentBox.replaceChildren(el("p", "source-status", message));
              contentBox.hidden = false;
            })
            .finally(() => {
              loading = false;
            });
        });
      }
      details.append(summary, body);
      list.append(details);
    });
    wrap.append(list);
    return wrap;
  }

  function appendMessage(message, index) {
    if (message.role === "user") {
      const node = el("div", "msg-user");
      node.textContent = message.text;
      messagesEl.append(node);
      return;
    }
    if (message.role === "assistant") {
      const article = el("article", "msg-assistant");
      article.append(renderMarkdown(message.text));
      if (Array.isArray(message.sources) && message.sources.length) {
        article.append(renderSources(message.sources));
      }
      messagesEl.append(article);
      return;
    }
    const box = el("div", "msg-error");
    box.append(el("p", "", message.text));
    if (message.query) {
      const retry = el("button", "btn-inline", "Coba lagi");
      retry.type = "button";
      retry.addEventListener("click", () => {
        const idx = state.messages.indexOf(message);
        if (idx >= 0) {
          if (idx > 0 && state.messages[idx - 1].role === "user" && state.messages[idx - 1].text === message.query) {
            state.messages.splice(idx - 1, 2);
          } else {
            state.messages.splice(idx, 1);
          }
          persistMessages();
        }
        askQuestion(message.query);
      });
      box.append(retry);
    }
    messagesEl.append(box);
  }

  function appendLoading() {
    const article = el("article", "msg-assistant msg-loading");
    const label = el("span", "loading-label", "Mencari di catatan");
    const dots = el("span", "dots");
    dots.setAttribute("aria-hidden", "true");
    dots.append(el("i"), el("i"), el("i"));
    article.append(label, dots);
    messagesEl.append(article);
  }

  function renderMessages() {
    messagesEl.replaceChildren();
    const hasMessages = state.messages.length > 0 || state.loading;
    emptyState.hidden = hasMessages;
    state.messages.forEach((message, index) => appendMessage(message, index));
    if (state.loading) appendLoading();
  }

  function scrollToBottom(smooth = true) {
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    mainEl.scrollTo({ top: mainEl.scrollHeight, behavior: smooth && !reduce ? "smooth" : "auto" });
  }

  function updateComposerState() {
    sendBtn.disabled = state.loading || chatInput.value.trim().length === 0;
  }

  function autoGrow() {
    chatInput.style.height = "auto";
    chatInput.style.height = Math.min(chatInput.scrollHeight, 120) + "px";
  }

  function friendlyError(error) {
    if (error instanceof ApiError) {
      const detail = typeof error.detail === "string" ? error.detail : "";
      if (error.status === 401) return "API key tidak valid. Periksa di Pengaturan.";
      if (error.status === 409) return detail || "Vault belum siap. Tunggu indexing selesai lalu coba lagi.";
      if (error.status === 429) return detail || "Kuota Groq habis. Coba lagi setelah reset.";
      if (error.status === 503) return detail || "Layanan belum siap. Coba lagi sebentar.";
      if (error.status === 502) return detail || "Gagal mendapatkan jawaban dari LLM.";
      return detail || "Backend membalas dengan status " + error.status + ".";
    }
    if (error && (error.name === "AbortError" || error.name === "TimeoutError")) {
      return "Permintaan terlalu lama. Coba lagi.";
    }
    return "Backend tidak merespons. Periksa URL di Pengaturan atau coba lagi.";
  }

  async function askQuestion(rawQuery) {
    const query = rawQuery.trim();
    if (!query || state.loading || !state.config) return;
    state.loading = true;
    state.messages.push({ role: "user", text: query });
    persistMessages();
    renderMessages();
    updateComposerState();
    scrollToBottom();

    try {
      let timeoutId;
      const controller = new AbortController();
      if (typeof AbortSignal !== "undefined" && AbortSignal.timeout) {
        timeoutId = setTimeout(() => controller.abort(), CHAT_TIMEOUT_MS);
      }
      let response;
      try {
        response = await fetch(state.config.baseUrl + "/api/chat", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "X-API-Key": state.config.apiKey,
          },
          body: JSON.stringify({ query }),
          signal: controller.signal,
        });
      } finally {
        if (timeoutId) clearTimeout(timeoutId);
      }
      let data = null;
      try {
        data = await response.json();
      } catch {
        data = null;
      }
      if (!response.ok) {
        throw new ApiError(response.status, data && typeof data.detail === "string" ? data.detail : "");
      }
      const answer = data && typeof data.answer === "string" ? data.answer : "";
      const sources = data && Array.isArray(data.sources) ? data.sources : [];
      state.messages.push({ role: "assistant", text: answer || "Catatan tidak memberi jawaban.", sources });
    } catch (error) {
      state.messages.push({ role: "error", text: friendlyError(error), query });
    } finally {
      state.loading = false;
      persistMessages();
      renderMessages();
      updateComposerState();
      scrollToBottom();
    }
  }

  /* ---------- Events ---------- */

  setupForm.addEventListener("submit", (event) => {
    event.preventDefault();
    const result = readConfigForm(setupBase, setupKey);
    if (result.error) {
      showError(setupError, result.error);
      return;
    }
    state.config = { baseUrl: result.baseUrl, apiKey: result.apiKey };
    persistConfig();
    setView();
    chatInput.focus();
  });

  openSettingsBtn.addEventListener("click", () => {
    if (!state.config) return;
    settingsBase.value = state.config.baseUrl;
    settingsKey.value = state.config.apiKey;
    showError(settingsError, "");
    settingsDialog.showModal();
  });

  $("#close-settings").addEventListener("click", () => settingsDialog.close());
  $("#cancel-settings").addEventListener("click", () => settingsDialog.close());

  settingsForm.addEventListener("submit", (event) => {
    event.preventDefault();
    const result = readConfigForm(settingsBase, settingsKey);
    if (result.error) {
      showError(settingsError, result.error);
      return;
    }
    state.config = { baseUrl: result.baseUrl, apiKey: result.apiKey };
    noteCache.clear();
    persistConfig();
    settingsDialog.close();
  });

  clearHistoryBtn.addEventListener("click", () => {
    if (!window.confirm("Hapus semua riwayat chat?")) return;
    state.messages = [];
    persistMessages();
    renderMessages();
    settingsDialog.close();
  });

  document.querySelectorAll("[data-toggle]").forEach((button) => {
    button.addEventListener("click", () => {
      const input = document.getElementById(button.dataset.toggle);
      if (!input) return;
      const reveal = input.type === "password";
      input.type = reveal ? "text" : "password";
      button.textContent = reveal ? "Tutup" : "Lihat";
      button.setAttribute("aria-label", reveal ? "Sembunyikan API key" : "Tampilkan API key");
    });
  });

  document.querySelectorAll(".suggestion").forEach((button) => {
    button.addEventListener("click", () => askQuestion(button.dataset.query || ""));
  });

  chatForm.addEventListener("submit", (event) => {
    event.preventDefault();
    const query = chatInput.value.trim();
    if (!query) return;
    chatInput.value = "";
    autoGrow();
    updateComposerState();
    askQuestion(query);
  });

  chatInput.addEventListener("input", () => {
    autoGrow();
    updateComposerState();
  });

  chatInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      if (!sendBtn.disabled) chatForm.requestSubmit();
    }
  });

  settingsDialog.addEventListener("click", (event) => {
    if (event.target === settingsDialog) settingsDialog.close();
  });

  /* ---------- Boot ---------- */
  setView();
  updateComposerState();

  if ("serviceWorker" in navigator) {
    window.addEventListener("load", () => {
      navigator.serviceWorker.register("./sw.js").catch(() => {});
    });
  }
})();

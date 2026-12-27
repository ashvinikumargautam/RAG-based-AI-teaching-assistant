/* ==========================================================================
   LectureLens — Client-Side App (Zero Server Database)
   Chats, bookmarks, study notes, imported lectures, and optional BYOK API key
   live exclusively in the visitor's browser localStorage.
   ========================================================================== */

(() => {
  "use strict";

  const STORAGE_KEYS = {
    chats: "ll_chats_v1",
    bookmarks: "ll_bookmarks_v1",
    customLectures: "ll_custom_lectures_v1",
    settings: "ll_settings_v1",
  };

  const DEFAULT_SETTINGS = {
    theme: "light",
    apiKey: "",
    model: "gemini-3.5-flash-lite",
    topK: 5,
  };

  const state = {
    chats: [],
    bookmarks: [],
    customLectures: [],
    settings: { ...DEFAULT_SETTINGS },
    activeChatId: null,
    videoFilter: "all",
    builtInLectures: [],
    health: null,
    isSending: false,
  };

  // DOM helpers
  const $ = (id) => document.getElementById(id);

  const els = {
    sidebar: $("sidebar"),
    sidebarScrim: $("sidebar-scrim"),
    mobileMenuBtn: $("mobile-menu-btn"),
    sidebarCloseBtn: $("sidebar-close-btn"),
    newChatBtn: $("new-chat-btn"),
    chatsCount: $("chats-count"),
    libraryCount: $("library-count"),
    bookmarksCount: $("bookmarks-count"),
    chatHistoryList: $("chat-history-list"),
    libraryList: $("library-list"),
    bookmarksList: $("bookmarks-list"),
    themeToggleBtn: $("theme-toggle-btn"),
    themeLabel: $("theme-label"),
    settingsBtn: $("settings-btn"),
    activeChatTitle: $("active-chat-title"),
    engineBadge: $("engine-badge"),
    exportChatBtn: $("export-chat-btn"),
    chatStage: $("chat-stage"),
    welcomeView: $("welcome-view"),
    welcomeFilterPills: $("welcome-filter-pills"),
    messagesContainer: $("messages-container"),
    statLectures: $("stat-lectures"),
    statDuration: $("stat-duration"),
    statChunks: $("stat-chunks"),
    askForm: $("ask-form"),
    queryInput: $("query-input"),
    lectureFilterSelect: $("lecture-filter-select"),
    openByokBtn: $("open-byok-btn"),
    byokChipLabel: $("byok-chip-label"),
    sendBtn: $("send-btn"),
    inspector: $("inspector"),
    inspectorEyebrow: $("inspector-eyebrow"),
    inspectorTitle: $("inspector-title"),
    inspectorBody: $("inspector-body"),
    inspectorCloseBtn: $("inspector-close-btn"),
    settingsModal: $("settings-modal"),
    settingsForm: $("settings-form"),
    settingsCloseBtn: $("settings-close-btn"),
    settingsCancelBtn: $("settings-cancel-btn"),
    settingApiKey: $("setting-api-key"),
    clearKeyBtn: $("clear-key-btn"),
    settingModel: $("setting-model"),
    settingTopk: $("setting-topk"),
    topkValue: $("topk-value"),
    storageUsageText: $("storage-usage-text"),
    exportAllBtn: $("export-all-btn"),
    clearAllBtn: $("clear-all-btn"),
    importJsonInput: $("import-json-input"),
    pasteNotesBtn: $("paste-notes-btn"),
    pasteModal: $("paste-modal"),
    pasteForm: $("paste-form"),
    pasteCloseBtn: $("paste-close-btn"),
    pasteCancelBtn: $("paste-cancel-btn"),
    pasteLectureTitle: $("paste-lecture-title"),
    pasteLectureText: $("paste-lecture-text"),
    libraryUploadBtn: $("library-upload-btn"),
    composerUploadBtn: $("composer-upload-btn"),
    uploadModal: $("upload-modal"),
    uploadForm: $("upload-form"),
    uploadCloseBtn: $("upload-close-btn"),
    uploadCancelBtn: $("upload-cancel-btn"),
    uploadSubmitBtn: $("upload-submit-btn"),
    uploadCapabilityBanner: $("upload-capability-banner"),
    mediaFileInput: $("media-file-input"),
    mediaDropzone: $("media-dropzone"),
    selectedFilePill: $("selected-file-pill"),
    selectedFileName: $("selected-file-name"),
    selectedFileSize: $("selected-file-size"),
    removeMediaBtn: $("remove-media-btn"),
    uploadLectureTitle: $("upload-lecture-title"),
    uploadLanguage: $("upload-language"),
    uploadTask: $("upload-task"),
    uploadMode: $("upload-mode"),
    whisperModelWrap: $("whisper-model-wrap"),
    uploadWhisperModel: $("upload-whisper-model"),
    uploadProgress: $("upload-progress"),
    pipeStepUpload: $("pipe-step-upload"),
    pipeStepMp3: $("pipe-step-mp3"),
    pipeStepStt: $("pipe-step-stt"),
    uploadErrorBox: $("upload-error-box"),
    exportBookmarksBtn: $("export-bookmarks-btn"),
    clearBookmarksBtn: $("clear-bookmarks-btn"),
    toastRegion: $("toast-region"),
  };

  /* --------------------------------------------------------------------------
     Utilities
     -------------------------------------------------------------------------- */

  function readStorage(key, fallback) {
    try {
      const raw = localStorage.getItem(key);
      return raw ? JSON.parse(raw) : fallback;
    } catch {
      return fallback;
    }
  }

  function writeStorage(key, value) {
    try {
      localStorage.setItem(key, JSON.stringify(value));
    } catch {
      showToast("Browser storage is full. Export or clear old chats.");
    }
  }

  function uid(prefix = "id") {
    return `${prefix}_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatTimestamp(seconds) {
    const total = Math.max(0, Math.round(Number(seconds) || 0));
    const h = Math.floor(total / 3600);
    const m = Math.floor((total % 3600) / 60);
    const s = total % 60;
    return [h, m, s].map((v) => String(v).padStart(2, "0")).join(":");
  }

  function formatRelativeTime(iso) {
    const diffMs = Date.now() - new Date(iso).getTime();
    const mins = Math.floor(diffMs / 60000);
    if (mins < 1) return "Just now";
    if (mins < 60) return `${mins}m ago`;
    const hrs = Math.floor(mins / 60);
    if (hrs < 24) return `${hrs}h ago`;
    return new Date(iso).toLocaleDateString(undefined, { month: "short", day: "numeric" });
  }

  function showToast(message) {
    const el = document.createElement("div");
    el.className = "toast";
    el.textContent = message;
    els.toastRegion.appendChild(el);
    setTimeout(() => {
      el.style.opacity = "0";
      el.style.transition = "opacity 0.2s ease";
      setTimeout(() => el.remove(), 220);
    }, 2600);
  }

  function downloadFile(filename, content, mime = "text/plain;charset=utf-8") {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  function bookmarkKey(m) {
    return `${m.number}:${Math.round(Number(m.start) || 0)}-${Math.round(Number(m.end) || 0)}`;
  }

  function isBookmarked(m) {
    const key = bookmarkKey(m);
    return state.bookmarks.some((b) => b.key === key);
  }

  /* --------------------------------------------------------------------------
     Safe Markdown Renderer with Clickable Timestamp Chips
     -------------------------------------------------------------------------- */

  function renderMarkdown(rawText, matches = []) {
    const safe = escapeHtml(rawText);

    const inlineFormat = (line) => {
      let out = line;
      // Inline code
      out = out.replace(/`([^`]+)`/g, "<code>$1</code>");
      // Bold
      out = out.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
      // Italic
      out = out.replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<em>$2</em>");
      // Clickable HH:MM:SS timestamp ranges
      out = out.replace(/(\d{2}:\d{2}:\d{2})\s*(?:to|–|-)\s*(\d{2}:\d{2}:\d{2})/gi, (full, startTs, endTs) => {
        const matchIdx = matches.findIndex(
          (m) => m.start_formatted === startTs || m.end_formatted === endTs
        );
        const idxAttr = matchIdx >= 0 ? `data-match-idx="${matchIdx}"` : `data-ts-start="${startTs}"`;
        return `<button type="button" class="inline-cite" ${idxAttr} title="View transcript excerpt">${startTs}–${endTs}</button>`;
      });
      return out;
    };

    const lines = safe.split(/\r?\n/);
    const blocks = [];
    let listItems = [];

    const flushList = () => {
      if (listItems.length) {
        blocks.push(`<ul>${listItems.map((li) => `<li>${li}</li>`).join("")}</ul>`);
        listItems = [];
      }
    };

    for (const rawLine of lines) {
      const line = rawLine.trim();
      if (!line) {
        flushList();
        continue;
      }
      const bulletMatch = line.match(/^[-*•]\s+(.+)/);
      if (bulletMatch) {
        listItems.push(inlineFormat(bulletMatch[1]));
      } else if (/^#{1,3}\s+/.test(line)) {
        flushList();
        const headingText = line.replace(/^#{1,3}\s+/, "");
        blocks.push(`<p><strong>${inlineFormat(headingText)}</strong></p>`);
      } else {
        flushList();
        blocks.push(`<p>${inlineFormat(line)}</p>`);
      }
    }
    flushList();
    return blocks.join("");
  }

  /* --------------------------------------------------------------------------
     Theme & Settings
     -------------------------------------------------------------------------- */

  function applyTheme(theme) {
    const resolved = theme === "dark" ? "dark" : "light";
    document.documentElement.setAttribute("data-theme", resolved);
    els.themeLabel.textContent = resolved === "dark" ? "Light" : "Dark";
  }

  function updateEngineBadge() {
    const hasByok = Boolean(state.settings.apiKey.trim());
    const hasServerKey = Boolean(state.health?.has_server_gemini_key);

    if (hasByok) {
      els.engineBadge.textContent = `${state.settings.model} • BYOK`;
      els.engineBadge.classList.add("is-gemini");
      els.openByokBtn.classList.add("is-configured");
      els.byokChipLabel.textContent = "Key active";
    } else if (hasServerKey) {
      els.engineBadge.textContent = `${state.settings.model} • Free tier`;
      els.engineBadge.classList.add("is-gemini");
      els.openByokBtn.classList.remove("is-configured");
      els.byokChipLabel.textContent = "API key";
    } else {
      els.engineBadge.textContent = "Local BM25 preview";
      els.engineBadge.classList.remove("is-gemini");
      els.openByokBtn.classList.remove("is-configured");
      els.byokChipLabel.textContent = "Add Gemini key";
    }
  }

  function estimateStorageBytes() {
    let total = 0;
    for (const k of Object.values(STORAGE_KEYS)) {
      const val = localStorage.getItem(k);
      if (val) total += val.length * 2;
    }
    const kb = total / 1024;
    return kb < 1024 ? `${kb.toFixed(1)} KB` : `${(kb / 1024).toFixed(2)} MB`;
  }

  /* --------------------------------------------------------------------------
     Rendering: Sidebar Lists & Lecture Filters
     -------------------------------------------------------------------------- */

  function getAllLecturesMeta() {
    const customMeta = state.customLectures.map((lec) => ({
      number: lec.number,
      title: lec.title,
      chunk_count: lec.chunks.length,
      duration_formatted: lec.duration_formatted,
      preview: lec.chunks[0]?.text.slice(0, 140) || "",
      source: "custom",
    }));
    return [...state.builtInLectures, ...customMeta];
  }

  function renderFilterControls() {
    const lectures = getAllLecturesMeta();

    // Welcome filter pills
    els.welcomeFilterPills.innerHTML = "";
    const allPill = document.createElement("button");
    allPill.type = "button";
    allPill.className = `filter-pill ${state.videoFilter === "all" ? "is-active" : ""}`;
    allPill.dataset.filter = "all";
    allPill.textContent = "All lectures";
    allPill.addEventListener("click", () => setVideoFilter("all"));
    els.welcomeFilterPills.appendChild(allPill);

    // Select dropdown
    els.lectureFilterSelect.innerHTML = '<option value="all">All lectures</option>';

    for (const lec of lectures) {
      const shortLabel = lec.source === "custom" ? lec.title.slice(0, 22) : `Video ${lec.number}`;
      const pill = document.createElement("button");
      pill.type = "button";
      pill.className = `filter-pill ${state.videoFilter === String(lec.number) ? "is-active" : ""}`;
      pill.dataset.filter = String(lec.number);
      pill.textContent = shortLabel;
      pill.title = lec.title;
      pill.addEventListener("click", () => setVideoFilter(String(lec.number)));
      els.welcomeFilterPills.appendChild(pill);

      const opt = document.createElement("option");
      opt.value = String(lec.number);
      opt.textContent = lec.source === "custom" ? `Imported: ${lec.title}` : `Video ${lec.number} — ${lec.title}`;
      els.lectureFilterSelect.appendChild(opt);
    }

    els.lectureFilterSelect.value = state.videoFilter;
    if (els.lectureFilterSelect.value !== state.videoFilter) {
      state.videoFilter = "all";
      els.lectureFilterSelect.value = "all";
    }
  }

  function setVideoFilter(value) {
    state.videoFilter = value;
    els.lectureFilterSelect.value = value;
    els.welcomeFilterPills.querySelectorAll(".filter-pill").forEach((btn) => {
      btn.classList.toggle("is-active", btn.dataset.filter === value);
    });
  }

  function renderChatHistory() {
    els.chatsCount.textContent = String(state.chats.length);
    if (!state.chats.length) {
      els.chatHistoryList.innerHTML = `<div class="empty-list-msg">No conversations yet.<br>Ask a question to start saving chats on this device.</div>`;
      return;
    }

    const sorted = [...state.chats].sort((a, b) => new Date(b.updatedAt) - new Date(a.updatedAt));
    els.chatHistoryList.innerHTML = sorted
      .map(
        (chat) => `
        <div class="history-item ${chat.id === state.activeChatId ? "is-active" : ""}" data-chat-id="${escapeHtml(chat.id)}" role="button" tabindex="0">
          <div class="history-item-copy">
            <span class="history-title">${escapeHtml(chat.title)}</span>
            <span class="history-meta">${chat.messages.length} Q&amp;A • ${escapeHtml(formatRelativeTime(chat.updatedAt))}</span>
          </div>
          <button type="button" class="item-delete-btn" data-delete-chat="${escapeHtml(chat.id)}" aria-label="Delete chat">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M3 6h18M8 6V4h8v2M19 6l-1 14H6L5 6"/></svg>
          </button>
        </div>`
      )
      .join("");
  }

  function renderLibrary() {
    const lectures = getAllLecturesMeta();
    els.libraryCount.textContent = String(lectures.length);
    if (!lectures.length) {
      els.libraryList.innerHTML = `<div class="empty-list-msg">No lectures loaded yet. Import a JSON transcript or paste notes above.</div>`;
      return;
    }

    els.libraryList.innerHTML = lectures
      .map((lec) => {
        const isCustom = lec.source === "custom";
        return `
        <div class="library-card" data-open-lecture="${escapeHtml(String(lec.number))}" data-lecture-source="${isCustom ? "custom" : "builtin"}" role="button" tabindex="0">
          <div class="card-top-row">
            <span class="video-tag ${isCustom ? "is-custom" : ""}">${isCustom ? "DEVICE" : `VIDEO ${escapeHtml(lec.number)}`}</span>
            ${
              isCustom
                ? `<button type="button" class="item-delete-btn" data-delete-custom="${escapeHtml(String(lec.number))}" aria-label="Remove imported lecture">
                    <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M18 6 6 18M6 6l12 12"/></svg>
                   </button>`
                : `<span class="source-ts">${escapeHtml(lec.duration_formatted)}</span>`
            }
          </div>
          <div class="card-title">${escapeHtml(lec.title)}</div>
          <div class="card-sub">${lec.chunk_count} merged chunks • Click to inspect transcript</div>
        </div>`;
      })
      .join("");
  }

  function renderBookmarks() {
    els.bookmarksCount.textContent = String(state.bookmarks.length);
    if (!state.bookmarks.length) {
      els.bookmarksList.innerHTML = `<div class="empty-list-msg">No saved moments yet.<br>Click the bookmark icon on any cited source to save it here.</div>`;
      return;
    }

    els.bookmarksList.innerHTML = state.bookmarks
      .map(
        (b) => `
        <div class="bookmark-card" data-open-bookmark="${escapeHtml(b.id)}" role="button" tabindex="0">
          <div class="card-top-row">
            <span class="video-tag">${b.number === "Custom" || String(b.number).startsWith("c_") ? "NOTE" : `VIDEO ${escapeHtml(b.number)}`}</span>
            <span class="source-ts">${escapeHtml(b.start_formatted)}–${escapeHtml(b.end_formatted)}</span>
            <button type="button" class="item-delete-btn" data-delete-bookmark="${escapeHtml(b.id)}" aria-label="Remove bookmark">
              <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M18 6 6 18M6 6l12 12"/></svg>
            </button>
          </div>
          <div class="card-title">${escapeHtml(b.title)}</div>
          <div class="card-sub">${escapeHtml(b.note || b.text)}</div>
        </div>`
      )
      .join("");
  }

  /* --------------------------------------------------------------------------
     Rendering: Active Conversation
     -------------------------------------------------------------------------- */

  function getActiveChat() {
    return state.chats.find((c) => c.id === state.activeChatId) || null;
  }

  function renderActiveChat() {
    const chat = getActiveChat();
    if (!chat || chat.messages.length === 0) {
      els.activeChatTitle.textContent = "New study session";
      els.welcomeView.hidden = false;
      els.messagesContainer.hidden = true;
      els.messagesContainer.innerHTML = "";
      return;
    }

    els.activeChatTitle.textContent = chat.title;
    els.welcomeView.hidden = true;
    els.messagesContainer.hidden = false;

    els.messagesContainer.innerHTML = chat.messages
      .map((turn, turnIdx) => {
        const matches = turn.matches || [];
        const modeLabel =
          turn.generation_mode === "gemini"
            ? `${turn.llm_model || "Gemini"} • ${turn.retrieval_used === "gemini-semantic" ? "Semantic" : "BM25"}`
            : turn.retrieval_used === "error"
            ? "Connection error"
            : turn.generation_mode === "guardrail"
            ? "Out-of-scope guardrail"
            : "Direct transcript preview";

        const sourcesHtml = matches.length
          ? `
          <div class="sources-section">
            <div class="sources-label">Cited excerpts (${matches.length})</div>
            <div class="sources-grid">
              ${matches
                .map((m, mIdx) => {
                  const pct = Math.max(8, Math.min(100, Math.round((Number(m.score) || 0) * 100)));
                  const saved = isBookmarked(m);
                  return `
                  <div class="source-card" data-turn-idx="${turnIdx}" data-match-idx="${mIdx}" role="button" tabindex="0">
                    <div class="source-card-top">
                      <span class="source-ts">${escapeHtml(m.start_formatted)}–${escapeHtml(m.end_formatted)}</span>
                      <button type="button" class="bookmark-inline-btn ${saved ? "is-saved" : ""}" data-bookmark-turn="${turnIdx}" data-bookmark-match="${mIdx}" aria-label="${saved ? "Remove bookmark" : "Save bookmark"}" title="${saved ? "Saved" : "Save moment"}">
                        <svg width="13" height="13" viewBox="0 0 24 24" fill="${saved ? "currentColor" : "none"}" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m19 21-7-4-7 4V5a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2v16z"/></svg>
                      </button>
                    </div>
                    <div class="source-title">Video ${escapeHtml(m.number)} — ${escapeHtml(m.title)}</div>
                    <div class="source-snippet">${escapeHtml(m.text)}</div>
                    <div class="source-score-bar">
                      <div class="score-track"><div class="score-fill" style="width:${pct}%"></div></div>
                      <span class="score-num">${(Number(m.score) || 0).toFixed(2)}</span>
                    </div>
                  </div>`;
                })
                .join("")}
            </div>
          </div>`
          : "";

        return `
        <article class="msg-turn" data-turn-idx="${turnIdx}">
          <div class="msg-user">${escapeHtml(turn.query)}</div>
          <div class="msg-assistant">
            <div class="msg-meta-row">
              <div class="msg-author">
                <span class="msg-avatar" aria-hidden="true">
                  <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="M4 19.5v-15A2.5 2.5 0 0 1 6.5 2H20v20H6.5a2.5 2.5 0 0 1 0-5H20"/></svg>
                </span>
                <span>LectureLens</span>
              </div>
              <span class="mode-pill">${escapeHtml(modeLabel)}</span>
            </div>
            ${turn.warning ? `<div class="warning-banner">${escapeHtml(turn.warning)}</div>` : ""}
            <div class="msg-body">${renderMarkdown(turn.answer, matches)}</div>
            ${sourcesHtml}
            <div class="msg-actions">
              <button type="button" class="btn-ghost btn-sm" data-copy-turn="${turnIdx}">Copy answer</button>
              <button type="button" class="btn-ghost btn-sm" data-rerun-turn="${turnIdx}">Regenerate</button>
            </div>
          </div>
        </article>`;
      })
      .join("");
  }

  function appendLoadingIndicator() {
    els.welcomeView.hidden = true;
    els.messagesContainer.hidden = false;
    const loader = document.createElement("div");
    loader.className = "loading-card";
    loader.id = "active-loader";
    loader.innerHTML = `
      <div class="pulse-bars" aria-hidden="true"><span></span><span></span><span></span></div>
      <span>Searching lecture excerpts and grounding timestamps…</span>`;
    els.messagesContainer.appendChild(loader);
    scrollToBottom();
  }

  function removeLoadingIndicator() {
    const loader = $("active-loader");
    if (loader) loader.remove();
  }

  function scrollToBottom() {
    requestAnimationFrame(() => {
      els.chatStage.scrollTop = els.chatStage.scrollHeight;
    });
  }

  /* --------------------------------------------------------------------------
     Source & Lecture Inspector (Right Drawer)
     -------------------------------------------------------------------------- */

  function openInspectorExcerpt(excerpt, savedBookmarkId = null) {
    const saved = state.bookmarks.find((b) => b.key === bookmarkKey(excerpt));
    const currentNote = saved?.note || "";
    const isCustom = String(excerpt.number).startsWith("c_") || excerpt.source === "custom";

    els.inspectorEyebrow.textContent = isCustom
      ? "Imported transcript excerpt"
      : `Video ${excerpt.number} • ${excerpt.start_formatted}–${excerpt.end_formatted}`;
    els.inspectorTitle.textContent = excerpt.title;

    els.inspectorBody.innerHTML = `
      <div class="inspector-meta-strip">
        <span class="video-tag ${isCustom ? "is-custom" : ""}">${isCustom ? "LOCAL NOTE" : `VIDEO ${escapeHtml(excerpt.number)}`}</span>
        <span class="inline-cite">${escapeHtml(excerpt.start_formatted)}–${escapeHtml(excerpt.end_formatted)}</span>
        ${excerpt.score !== undefined ? `<span class="mode-pill">match ${(Number(excerpt.score) || 0).toFixed(2)}</span>` : ""}
      </div>

      <div class="transcript-box">${escapeHtml(excerpt.text)}</div>

      <div class="modal-section">
        <label class="field-label" for="inspector-note-input">Personal study note (saved on this device)</label>
        <textarea id="inspector-note-input" class="note-textarea" placeholder="Jot down a takeaway, example, or reminder…">${escapeHtml(currentNote)}</textarea>
      </div>

      <div class="modal-actions-inline">
        <button type="button" class="btn-primary btn-sm" id="inspector-save-bookmark-btn">
          ${saved ? "Update saved note" : "Save bookmark"}
        </button>
        <button type="button" class="btn-secondary btn-sm" id="inspector-copy-cite-btn">Copy citation</button>
        ${
          !isCustom
            ? `<button type="button" class="btn-ghost btn-sm" id="inspector-full-lecture-btn">Full transcript</button>`
            : ""
        }
      </div>`;

    els.inspector.classList.add("is-open");
    els.inspector.setAttribute("aria-hidden", "false");

    $("inspector-copy-cite-btn").addEventListener("click", () => {
      const citation = `Video ${excerpt.number} — ${excerpt.title} (${excerpt.start_formatted} to ${excerpt.end_formatted})\n"${excerpt.text}"`;
      navigator.clipboard?.writeText(citation).then(() => showToast("Citation copied"));
    });

    $("inspector-save-bookmark-btn").addEventListener("click", () => {
      const note = $("inspector-note-input").value.trim();
      toggleOrUpdateBookmark(excerpt, note, true);
      openInspectorExcerpt(excerpt, savedBookmarkId);
    });

    const fullBtn = $("inspector-full-lecture-btn");
    if (fullBtn) {
      fullBtn.addEventListener("click", () => {
        openLectureTranscript(String(excerpt.number), "builtin", excerpt.start);
      });
    }
  }

  async function openLectureTranscript(number, source = "builtin", highlightStart = null) {
    els.inspector.classList.add("is-open");
    els.inspector.setAttribute("aria-hidden", "false");
    els.inspectorEyebrow.textContent = source === "custom" ? "Imported on this device" : `Lecture ${number}`;
    els.inspectorTitle.textContent = "Loading transcript…";
    els.inspectorBody.innerHTML = `<div class="loading-card"><div class="pulse-bars"><span></span><span></span><span></span></div><span>Loading chunks…</span></div>`;

    let title = "";
    let chunks = [];

    if (source === "custom") {
      const lec = state.customLectures.find((l) => String(l.number) === String(number));
      if (!lec) return;
      title = lec.title;
      chunks = lec.chunks;
    } else {
      try {
        const res = await fetch(`/api/lectures/${encodeURIComponent(number)}`);
        if (!res.ok) throw new Error("Failed");
        const data = await res.json();
        title = data.lecture.title;
        chunks = data.chunks;
      } catch {
        els.inspectorTitle.textContent = "Could not load lecture";
        els.inspectorBody.innerHTML = `<p class="field-help">Please try again when connected to the backend.</p>`;
        return;
      }
    }

    els.inspectorTitle.textContent = title;
    const downloadBarHtml =
      source === "custom"
        ? `<div class="modal-actions-inline"><button type="button" class="btn-secondary btn-sm" id="inspector-download-json-btn">Download transcript (.json)</button></div>`
        : "";
    els.inspectorBody.innerHTML = downloadBarHtml + chunks
      .map((c) => {
        const startFmt = c.start_formatted || formatTimestamp(c.start);
        const endFmt = c.end_formatted || formatTimestamp(c.end);
        const isHighlighted = highlightStart !== null && Math.abs(Number(c.start) - Number(highlightStart)) < 1;
        return `
        <div class="transcript-chunk-row ${isHighlighted ? "is-highlighted" : ""}">
          <div class="card-top-row">
            <span class="source-ts">${escapeHtml(startFmt)}–${escapeHtml(endFmt)}</span>
            <button type="button" class="btn-ghost btn-sm" data-ask-about="${escapeHtml(title)}">Ask about</button>
          </div>
          <div style="font-size:13px;line-height:1.58;color:var(--ink)">${escapeHtml(c.text)}</div>
        </div>`;
      })
      .join("");

    const dlJsonBtn = $("inspector-download-json-btn");
    if (dlJsonBtn) {
      dlJsonBtn.addEventListener("click", () => {
        const safeName = title.toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, "") || "lecture";
        downloadFile(
          `${safeName}.json`,
          JSON.stringify({ chunks, text: chunks.map((c) => c.text).join(" ") }, null, 2),
          "application/json"
        );
        showToast("Transcript JSON downloaded");
      });
    }

    const highlighted = els.inspectorBody.querySelector(".is-highlighted");
    if (highlighted) highlighted.scrollIntoView({ behavior: "smooth", block: "center" });

    els.inspectorBody.querySelectorAll("[data-ask-about]").forEach((btn) => {
      btn.addEventListener("click", () => {
        setVideoFilter(String(number));
        els.queryInput.value = `Summarize the key concepts from "${title}"`;
        autoResizeTextarea();
        updateSendDisabled();
        els.queryInput.focus();
      });
    });
  }

  function closeInspector() {
    els.inspector.classList.remove("is-open");
    els.inspector.setAttribute("aria-hidden", "true");
  }

  /* --------------------------------------------------------------------------
     Bookmarks & Chats Mutations
     -------------------------------------------------------------------------- */

  function toggleOrUpdateBookmark(excerpt, note = "", forceSave = false) {
    const key = bookmarkKey(excerpt);
    const existingIdx = state.bookmarks.findIndex((b) => b.key === key);

    if (existingIdx >= 0 && !forceSave) {
      state.bookmarks.splice(existingIdx, 1);
      showToast("Bookmark removed");
    } else if (existingIdx >= 0 && forceSave) {
      state.bookmarks[existingIdx].note = note;
      showToast("Study note updated");
    } else {
      state.bookmarks.unshift({
        id: uid("bm"),
        key,
        number: String(excerpt.number),
        title: excerpt.title,
        start: Number(excerpt.start) || 0,
        end: Number(excerpt.end) || 0,
        start_formatted: excerpt.start_formatted || formatTimestamp(excerpt.start),
        end_formatted: excerpt.end_formatted || formatTimestamp(excerpt.end),
        text: excerpt.text,
        note,
        createdAt: new Date().toISOString(),
      });
      showToast("Saved to your device");
    }

    writeStorage(STORAGE_KEYS.bookmarks, state.bookmarks);
    renderBookmarks();
    renderActiveChat();
  }

  function createNewChat() {
    state.activeChatId = null;
    closeInspector();
    renderChatHistory();
    renderActiveChat();
    closeMobileSidebar();
    els.queryInput.focus();
  }

  function getFlatCustomChunks() {
    const list = [];
    for (const lec of state.customLectures) {
      for (const c of lec.chunks) {
        list.push({
          number: String(lec.number),
          title: lec.title,
          start: Number(c.start) || 0,
          end: Number(c.end) || 0,
          text: c.text,
        });
      }
    }
    return list;
  }

  /* --------------------------------------------------------------------------
     Asking the Backend API
     -------------------------------------------------------------------------- */

  async function submitQuestion(rawQuery) {
    const query = rawQuery.trim();
    if (!query || state.isSending) return;

    state.isSending = true;
    updateSendDisabled();

    // Ensure active chat exists
    let chat = getActiveChat();
    if (!chat) {
      chat = {
        id: uid("chat"),
        title: query.length > 48 ? query.slice(0, 46).trim() + "…" : query,
        createdAt: new Date().toISOString(),
        updatedAt: new Date().toISOString(),
        messages: [],
      };
      state.chats.unshift(chat);
      state.activeChatId = chat.id;
    }

    els.queryInput.value = "";
    autoResizeTextarea();
    els.activeChatTitle.textContent = chat.title;
    renderChatHistory();
    renderActiveChat();

    // Render pending user bubble + loader
    const pendingUser = document.createElement("div");
    pendingUser.className = "msg-turn";
    pendingUser.id = "pending-turn";
    pendingUser.innerHTML = `<div class="msg-user">${escapeHtml(query)}</div>`;
    els.messagesContainer.appendChild(pendingUser);
    appendLoadingIndicator();

    const headers = { "Content-Type": "application/json" };
    if (state.settings.apiKey.trim()) {
      headers["X-Gemini-Api-Key"] = state.settings.apiKey.trim();
    }

    try {
      const response = await fetch("/api/ask", {
        method: "POST",
        headers,
        body: JSON.stringify({
          query,
          video_filter: state.videoFilter,
          top_k: Number(state.settings.topK) || 5,
          llm_model: state.settings.model,
          custom_chunks: getFlatCustomChunks(),
        }),
      });

      const rawText = await response.text();
      let data = {};
      try {
        data = rawText ? JSON.parse(rawText) : {};
      } catch {
        throw new Error(`HTTP ${response.status} — ${rawText.slice(0, 120) || "Unexpected server response"}`);
      }
      if (!response.ok) {
        throw new Error(data.detail || `HTTP ${response.status}`);
      }

      chat.messages.push({
        query,
        answer: data.answer,
        matches: data.matches || [],
        retrieval_used: data.retrieval_used,
        generation_mode: data.generation_mode,
        llm_model: data.llm_model,
        warning: data.warning || null,
        createdAt: new Date().toISOString(),
      });
      chat.updatedAt = new Date().toISOString();
      writeStorage(STORAGE_KEYS.chats, state.chats);
    } catch (err) {
      chat.messages.push({
        query,
        answer: `Sorry, something went wrong reaching the backend: **${err.message}**. Please try again.`,
        matches: [],
        retrieval_used: "error",
        generation_mode: "guardrail",
        warning: null,
        createdAt: new Date().toISOString(),
      });
      showToast("Request failed");
    } finally {
      removeLoadingIndicator();
      const pending = $("pending-turn");
      if (pending) pending.remove();
      state.isSending = false;
      updateSendDisabled();
      renderChatHistory();
      renderActiveChat();
      scrollToBottom();
    }
  }

  /* --------------------------------------------------------------------------
     Custom Transcript Import (Stored 100% in Browser)
     -------------------------------------------------------------------------- */

  function chunkPlainText(title, number, text) {
    const paragraphs = text
      .split(/\n{2,}/)
      .map((p) => p.replace(/\s+/g, " ").trim())
      .filter(Boolean);
    const chunks = [];
    let buffer = "";
    let idx = 0;

    for (const para of paragraphs) {
      if ((buffer + " " + para).length > 520 && buffer) {
        chunks.push({
          number,
          title,
          start: idx * 30,
          end: (idx + 1) * 30,
          start_formatted: formatTimestamp(idx * 30),
          end_formatted: formatTimestamp((idx + 1) * 30),
          text: buffer.trim(),
        });
        buffer = para;
        idx += 1;
      } else {
        buffer = buffer ? `${buffer} ${para}` : para;
      }
    }
    if (buffer.trim()) {
      chunks.push({
        number,
        title,
        start: idx * 30,
        end: (idx + 1) * 30,
        start_formatted: formatTimestamp(idx * 30),
        end_formatted: formatTimestamp((idx + 1) * 30),
        text: buffer.trim(),
      });
    }
    return chunks;
  }

  function handleJsonImport(file) {
    const reader = new FileReader();
    reader.onload = () => {
      try {
        const parsed = JSON.parse(String(reader.result));
        const rawList = Array.isArray(parsed) ? parsed : parsed.chunks;
        if (!Array.isArray(rawList) || rawList.length === 0) {
          throw new Error("Expected a JSON object with a non-empty 'chunks' array.");
        }
        const number = `c_${Date.now().toString(36)}`;
        const title = String(rawList[0].title || file.name.replace(/\.json$/i, "")).slice(0, 120);
        const chunks = rawList
          .filter((c) => c && String(c.text || "").trim())
          .slice(0, 300)
          .map((c) => ({
            number,
            title,
            start: Number(c.start) || 0,
            end: Math.max(Number(c.start) || 0, Number(c.end) || 0),
            start_formatted: formatTimestamp(c.start || 0),
            end_formatted: formatTimestamp(Math.max(Number(c.start) || 0, Number(c.end) || 0)),
            text: String(c.text).trim(),
          }));

        if (!chunks.length) throw new Error("No readable transcript segments found.");
        const totalSec = Math.max(...chunks.map((c) => c.end));
        state.customLectures.unshift({
          number,
          title,
          chunks,
          duration_formatted: formatTimestamp(totalSec),
        });
        writeStorage(STORAGE_KEYS.customLectures, state.customLectures);
        renderLibrary();
        renderFilterControls();
        showToast(`Imported "${title}" to your device`);
      } catch (err) {
        showToast(`Import failed: ${err.message}`);
      }
    };
    reader.readAsText(file);
  }

  /* --------------------------------------------------------------------------
     UI Helpers
     -------------------------------------------------------------------------- */

  function autoResizeTextarea() {
    els.queryInput.style.height = "auto";
    els.queryInput.style.height = `${Math.min(els.queryInput.scrollHeight, 150)}px`;
  }

  function updateSendDisabled() {
    els.sendBtn.disabled = state.isSending || !els.queryInput.value.trim();
  }

  function openMobileSidebar() {
    els.sidebar.classList.add("is-open");
    els.sidebarScrim.classList.add("is-open");
  }

  function closeMobileSidebar() {
    els.sidebar.classList.remove("is-open");
    els.sidebarScrim.classList.remove("is-open");
  }

  function switchSidebarTab(tabName) {
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      const active = btn.dataset.tab === tabName;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    });
    document.querySelectorAll(".sidebar-panel").forEach((panel) => {
      panel.classList.toggle("is-active", panel.id === `panel-${tabName}`);
    });
  }

  function openSettingsModal() {
    els.settingApiKey.value = state.settings.apiKey;
    els.settingModel.value = state.settings.model;
    els.settingTopk.value = String(state.settings.topK);
    els.topkValue.textContent = String(state.settings.topK);
    els.storageUsageText.textContent = `Using ${estimateStorageBytes()} in browser localStorage (${state.chats.length} chats, ${state.bookmarks.length} bookmarks, ${state.customLectures.length} imported lectures).`;
    els.settingsModal.showModal();
  }

  /* --------------------------------------------------------------------------
     Bootstrap & Event Binding
     -------------------------------------------------------------------------- */

  async function loadBackendMeta() {
    try {
      const [healthRes, lecturesRes] = await Promise.all([
        fetch("/api/health"),
        fetch("/api/lectures"),
      ]);
      if (healthRes.ok) {
        state.health = await healthRes.json();
        els.statLectures.textContent = String(state.health.lecture_count);
        els.statDuration.textContent = state.health.total_duration_formatted;
        els.statChunks.textContent = String(state.health.chunk_count);
      }
      if (lecturesRes.ok) {
        const data = await lecturesRes.json();
        state.builtInLectures = data.lectures || [];
      }
    } catch {
      els.engineBadge.textContent = "Backend offline";
    }
    updateEngineBadge();
    renderLibrary();
    renderFilterControls();
  }

  function bindEvents() {
    // Mobile sidebar
    els.mobileMenuBtn.addEventListener("click", openMobileSidebar);
    els.sidebarCloseBtn.addEventListener("click", closeMobileSidebar);
    els.sidebarScrim.addEventListener("click", closeMobileSidebar);

    // Tabs
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      btn.addEventListener("click", () => switchSidebarTab(btn.dataset.tab));
    });

    // New chat
    els.newChatBtn.addEventListener("click", createNewChat);
    $("brand-link").addEventListener("click", (e) => {
      e.preventDefault();
      createNewChat();
    });

    // Theme toggle
    els.themeToggleBtn.addEventListener("click", () => {
      state.settings.theme = state.settings.theme === "dark" ? "light" : "dark";
      writeStorage(STORAGE_KEYS.settings, state.settings);
      applyTheme(state.settings.theme);
    });

    // Starter question cards
    document.querySelectorAll(".starter-card").forEach((card) => {
      card.addEventListener("click", () => submitQuestion(card.dataset.prompt));
    });

    // Composer form
    els.queryInput.addEventListener("input", () => {
      autoResizeTextarea();
      updateSendDisabled();
    });
    els.queryInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        submitQuestion(els.queryInput.value);
      }
    });
    els.askForm.addEventListener("submit", (e) => {
      e.preventDefault();
      submitQuestion(els.queryInput.value);
    });
    els.lectureFilterSelect.addEventListener("change", (e) => setVideoFilter(e.target.value));

    // Export current chat
    els.exportChatBtn.addEventListener("click", () => {
      const chat = getActiveChat();
      if (!chat || !chat.messages.length) {
        showToast("Start a conversation first");
        return;
      }
      const md = [
        `# ${chat.title}`,
        "",
        ...chat.messages.flatMap((t) => [
          `## Question\n${t.query}`,
          "",
          `### Answer\n${t.answer}`,
          "",
        ]),
      ].join("\n");
      downloadFile(`lecturelens-${chat.id}.md`, md, "text/markdown;charset=utf-8");
      showToast("Exported chat as Markdown");
    });

    // Sidebar list delegation
    els.chatHistoryList.addEventListener("click", (e) => {
      const del = e.target.closest("[data-delete-chat]");
      if (del) {
        e.stopPropagation();
        const id = del.dataset.deleteChat;
        state.chats = state.chats.filter((c) => c.id !== id);
        if (state.activeChatId === id) state.activeChatId = null;
        writeStorage(STORAGE_KEYS.chats, state.chats);
        renderChatHistory();
        renderActiveChat();
        return;
      }
      const item = e.target.closest("[data-chat-id]");
      if (item) {
        state.activeChatId = item.dataset.chatId;
        renderChatHistory();
        renderActiveChat();
        closeMobileSidebar();
      }
    });

    els.libraryList.addEventListener("click", (e) => {
      const del = e.target.closest("[data-delete-custom]");
      if (del) {
        e.stopPropagation();
        const num = del.dataset.deleteCustom;
        state.customLectures = state.customLectures.filter((l) => String(l.number) !== String(num));
        writeStorage(STORAGE_KEYS.customLectures, state.customLectures);
        renderLibrary();
        renderFilterControls();
        showToast("Removed imported lecture");
        return;
      }
      const card = e.target.closest("[data-open-lecture]");
      if (card) {
        openLectureTranscript(card.dataset.openLecture, card.dataset.lectureSource);
        closeMobileSidebar();
      }
    });

    els.bookmarksList.addEventListener("click", (e) => {
      const del = e.target.closest("[data-delete-bookmark]");
      if (del) {
        e.stopPropagation();
        state.bookmarks = state.bookmarks.filter((b) => b.id !== del.dataset.deleteBookmark);
        writeStorage(STORAGE_KEYS.bookmarks, state.bookmarks);
        renderBookmarks();
        renderActiveChat();
        return;
      }
      const card = e.target.closest("[data-open-bookmark]");
      if (card) {
        const bm = state.bookmarks.find((b) => b.id === card.dataset.openBookmark);
        if (bm) openInspectorExcerpt(bm, bm.id);
        closeMobileSidebar();
      }
    });

    // Messages delegation (citations, source cards, bookmarks, copy, regenerate)
    els.messagesContainer.addEventListener("click", (e) => {
      const chat = getActiveChat();
      if (!chat) return;

      const bmBtn = e.target.closest("[data-bookmark-turn]");
      if (bmBtn) {
        e.stopPropagation();
        const turn = chat.messages[Number(bmBtn.dataset.bookmarkTurn)];
        const match = turn?.matches?.[Number(bmBtn.dataset.bookmarkMatch)];
        if (match) toggleOrUpdateBookmark(match);
        return;
      }

      const inlineCite = e.target.closest(".inline-cite");
      if (inlineCite) {
        const turnEl = e.target.closest("[data-turn-idx]");
        const turn = chat.messages[Number(turnEl?.dataset.turnIdx)];
        if (!turn) return;
        const mIdx = inlineCite.dataset.matchIdx;
        const match = mIdx !== undefined
          ? turn.matches[Number(mIdx)]
          : turn.matches.find((m) => m.start_formatted === inlineCite.dataset.tsStart) || turn.matches[0];
        if (match) openInspectorExcerpt(match);
        return;
      }

      const sourceCard = e.target.closest(".source-card");
      if (sourceCard) {
        const turn = chat.messages[Number(sourceCard.dataset.turnIdx)];
        const match = turn?.matches?.[Number(sourceCard.dataset.matchIdx)];
        if (match) openInspectorExcerpt(match);
        return;
      }

      const copyBtn = e.target.closest("[data-copy-turn]");
      if (copyBtn) {
        const turn = chat.messages[Number(copyBtn.dataset.copyTurn)];
        if (turn) navigator.clipboard?.writeText(turn.answer).then(() => showToast("Answer copied"));
        return;
      }

      const rerunBtn = e.target.closest("[data-rerun-turn]");
      if (rerunBtn) {
        const turn = chat.messages[Number(rerunBtn.dataset.rerunTurn)];
        if (turn) submitQuestion(turn.query);
      }
    });

    // Inspector close
    els.inspectorCloseBtn.addEventListener("click", closeInspector);

    // Settings modal
    els.settingsBtn.addEventListener("click", openSettingsModal);
    els.openByokBtn.addEventListener("click", openSettingsModal);
    els.settingsCloseBtn.addEventListener("click", () => els.settingsModal.close());
    els.settingsCancelBtn.addEventListener("click", () => els.settingsModal.close());
    els.settingTopk.addEventListener("input", () => {
      els.topkValue.textContent = els.settingTopk.value;
    });
    els.clearKeyBtn.addEventListener("click", () => {
      els.settingApiKey.value = "";
    });
    els.settingsForm.addEventListener("submit", (e) => {
      e.preventDefault();
      state.settings.apiKey = els.settingApiKey.value.trim();
      state.settings.model = els.settingModel.value;
      state.settings.topK = Number(els.settingTopk.value) || 5;
      writeStorage(STORAGE_KEYS.settings, state.settings);
      updateEngineBadge();
      els.settingsModal.close();
      showToast("Settings saved to this device");
    });

    els.exportAllBtn.addEventListener("click", () => {
      const backup = {
        exportedAt: new Date().toISOString(),
        chats: state.chats,
        bookmarks: state.bookmarks,
        customLectures: state.customLectures,
        // Never include API key in JSON backup export
      };
      downloadFile("lecturelens-backup.json", JSON.stringify(backup, null, 2), "application/json");
      showToast("Backup exported (API key excluded)");
    });

    els.clearAllBtn.addEventListener("click", () => {
      if (!confirm("Delete all local chats, bookmarks, imported notes, and saved settings on this device?")) return;
      for (const k of Object.values(STORAGE_KEYS)) localStorage.removeItem(k);
      state.chats = [];
      state.bookmarks = [];
      state.customLectures = [];
      state.settings = { ...DEFAULT_SETTINGS };
      state.activeChatId = null;
      applyTheme("light");
      updateEngineBadge();
      renderChatHistory();
      renderLibrary();
      renderBookmarks();
      renderFilterControls();
      renderActiveChat();
      closeInspector();
      els.settingsModal.close();
      showToast("Local data cleared");
    });

    // Import & Paste Notes
    els.importJsonInput.addEventListener("change", (e) => {
      const file = e.target.files?.[0];
      if (file) handleJsonImport(file);
      e.target.value = "";
    });
    els.pasteNotesBtn.addEventListener("click", () => els.pasteModal.showModal());
    els.pasteCloseBtn.addEventListener("click", () => els.pasteModal.close());
    els.pasteCancelBtn.addEventListener("click", () => els.pasteModal.close());
    els.pasteForm.addEventListener("submit", (e) => {
      e.preventDefault();
      const title = els.pasteLectureTitle.value.trim();
      const text = els.pasteLectureText.value.trim();
      if (!title || !text) return;
      const number = `c_${Date.now().toString(36)}`;
      const chunks = chunkPlainText(title, number, text);
      const totalSec = chunks.length ? Math.max(...chunks.map((c) => c.end)) : 0;
      state.customLectures.unshift({
        number,
        title,
        chunks,
        duration_formatted: formatTimestamp(totalSec),
      });
      writeStorage(STORAGE_KEYS.customLectures, state.customLectures);
      els.pasteLectureTitle.value = "";
      els.pasteLectureText.value = "";
      els.pasteModal.close();
      renderLibrary();
      renderFilterControls();
      showToast(`Saved "${title}" to your device`);
    });

    // Bookmark actions
    els.exportBookmarksBtn.addEventListener("click", () => {
      if (!state.bookmarks.length) {
        showToast("No bookmarks to export");
        return;
      }
      const md = [
        "# Saved Lecture Bookmarks",
        "",
        ...state.bookmarks.map(
          (b) =>
            `## Video ${b.number} — ${b.title} (${b.start_formatted}–${b.end_formatted})\n` +
            `> ${b.text}\n` +
            (b.note ? `\n**Note:** ${b.note}\n` : "")
        ),
      ].join("\n");
      downloadFile("lecturelens-bookmarks.md", md, "text/markdown;charset=utf-8");
      showToast("Bookmarks exported");
    });

    els.clearBookmarksBtn.addEventListener("click", () => {
      if (!state.bookmarks.length || !confirm("Clear all saved bookmarks from this device?")) return;
      state.bookmarks = [];
      writeStorage(STORAGE_KEYS.bookmarks, state.bookmarks);
      renderBookmarks();
      renderActiveChat();
    });

    // Video / Audio Upload Modal (video -> MP3 -> timestamped transcript -> device localStorage)
    let selectedMediaFile = null;
    let isUploadingMedia = false;

    const formatFileSize = (bytes) => {
      if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
      return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
    };

    const setPipeStep = (stepIdx) => {
      const steps = [els.pipeStepUpload, els.pipeStepMp3, els.pipeStepStt];
      steps.forEach((el, idx) => {
        el.classList.toggle("is-done", idx < stepIdx);
        el.classList.toggle("is-active", idx === stepIdx);
      });
    };

    const updateUploadCapabilityBanner = () => {
      const hasWhisper = Boolean(state.health?.has_whisper);
      const hasFfmpeg = Boolean(state.health?.has_ffmpeg);
      const hasGemini = Boolean(state.settings.apiKey.trim() || state.health?.has_server_gemini_key);
      const selectedMode = els.uploadMode.value;

      els.whisperModelWrap.hidden = selectedMode === "gemini" || (!hasWhisper && selectedMode === "auto");

      if (hasWhisper && hasFfmpeg) {
        els.uploadCapabilityBanner.classList.remove("is-warn");
        els.uploadCapabilityBanner.textContent =
          "Local ffmpeg + Whisper detected — videos convert to MP3 and transcribe offline (≤200 MB). Temp files are deleted immediately.";
      } else if (hasGemini) {
        els.uploadCapabilityBanner.classList.remove("is-warn");
        els.uploadCapabilityBanner.textContent =
          "Free-tier Gemini multimodal transcription ready (≤20 MB). Temp files are deleted immediately; transcript saves on your device.";
      } else {
        els.uploadCapabilityBanner.classList.add("is-warn");
        els.uploadCapabilityBanner.textContent =
          "To transcribe videos/audio, add a free Gemini API key in Settings (for cloud mode ≤20 MB), or run locally with ffmpeg + openai-whisper installed.";
      }
    };

    const setSelectedMediaFile = (file) => {
      selectedMediaFile = file || null;
      els.uploadErrorBox.hidden = true;
      if (!file) {
        els.selectedFilePill.hidden = true;
        els.mediaDropzone.hidden = false;
        els.uploadSubmitBtn.disabled = true;
        return;
      }
      els.selectedFileName.textContent = file.name;
      els.selectedFileSize.textContent = formatFileSize(file.size);
      els.selectedFilePill.hidden = false;
      els.mediaDropzone.hidden = true;
      if (!els.uploadLectureTitle.value.trim()) {
        els.uploadLectureTitle.value = file.name.replace(/\.[^.]+$/, "").replace(/[_-]+/g, " ").trim();
      }
      els.uploadSubmitBtn.disabled = isUploadingMedia;
    };

    const openUploadModal = () => {
      els.uploadErrorBox.hidden = true;
      els.uploadProgress.hidden = true;
      setSelectedMediaFile(null);
      els.uploadLectureTitle.value = "";
      updateUploadCapabilityBanner();
      els.uploadModal.showModal();
      closeMobileSidebar();
    };

    els.libraryUploadBtn.addEventListener("click", openUploadModal);
    els.composerUploadBtn.addEventListener("click", openUploadModal);
    els.uploadCloseBtn.addEventListener("click", () => !isUploadingMedia && els.uploadModal.close());
    els.uploadCancelBtn.addEventListener("click", () => !isUploadingMedia && els.uploadModal.close());
    els.uploadMode.addEventListener("change", updateUploadCapabilityBanner);
    els.mediaDropzone.addEventListener("click", () => els.mediaFileInput.click());
    els.mediaDropzone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        els.mediaFileInput.click();
      }
    });
    els.mediaFileInput.addEventListener("change", (e) => {
      const f = e.target.files?.[0];
      if (f) setSelectedMediaFile(f);
      e.target.value = "";
    });
    els.removeMediaBtn.addEventListener("click", () => setSelectedMediaFile(null));

    ["dragenter", "dragover"].forEach((evt) => {
      els.mediaDropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        els.mediaDropzone.classList.add("is-dragover");
      });
    });
    ["dragleave", "drop"].forEach((evt) => {
      els.mediaDropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        els.mediaDropzone.classList.remove("is-dragover");
      });
    });
    els.mediaDropzone.addEventListener("drop", (e) => {
      const f = e.dataTransfer?.files?.[0];
      if (f) setSelectedMediaFile(f);
    });

    els.uploadForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      if (!selectedMediaFile || isUploadingMedia) return;

      isUploadingMedia = true;
      els.uploadErrorBox.hidden = true;
      els.uploadProgress.hidden = false;
      els.uploadSubmitBtn.disabled = true;
      els.uploadCancelBtn.disabled = true;
      els.uploadCloseBtn.disabled = true;
      setPipeStep(0);

      const formData = new FormData();
      formData.append("file", selectedMediaFile);
      formData.append("title", els.uploadLectureTitle.value.trim());
      formData.append("language", els.uploadLanguage.value);
      formData.append("task", els.uploadTask.value);
      formData.append("mode", els.uploadMode.value);
      formData.append("whisper_model", els.uploadWhisperModel.value);

      const headers = {};
      if (state.settings.apiKey.trim()) {
        headers["X-Gemini-Api-Key"] = state.settings.apiKey.trim();
      }

      const stepTimer1 = setTimeout(() => setPipeStep(1), 650);
      const stepTimer2 = setTimeout(() => setPipeStep(2), 2000);

      try {
        const res = await fetch("/api/upload-media", {
          method: "POST",
          headers,
          body: formData,
        });
        const rawText = await res.text();
        let data = {};
        try {
          data = rawText ? JSON.parse(rawText) : {};
        } catch {
          throw new Error(`HTTP ${res.status} — ${rawText.slice(0, 140) || "Unexpected server response"}`);
        }
        if (!res.ok) {
          throw new Error(data.detail || `Upload failed (HTTP ${res.status})`);
        }

        clearTimeout(stepTimer1);
        clearTimeout(stepTimer2);
        setPipeStep(3);

        state.customLectures.unshift({
          number: data.number,
          title: data.title,
          chunks: data.chunks,
          duration_formatted: data.duration_formatted,
          engine: data.engine,
          converted_to_mp3: data.converted_to_mp3,
        });
        writeStorage(STORAGE_KEYS.customLectures, state.customLectures);
        renderLibrary();
        renderFilterControls();
        setVideoFilter(String(data.number));
        els.uploadModal.close();
        switchSidebarTab("library");
        showToast(
          `Ready! "${data.title}" (${data.chunk_count} chunks via ${data.engine}) saved to your device.`
        );
        openLectureTranscript(String(data.number), "custom");
      } catch (err) {
        clearTimeout(stepTimer1);
        clearTimeout(stepTimer2);
        els.uploadProgress.hidden = true;
        els.uploadErrorBox.textContent = err.message || "Could not process media file.";
        els.uploadErrorBox.hidden = false;
      } finally {
        isUploadingMedia = false;
        els.uploadSubmitBtn.disabled = !selectedMediaFile;
        els.uploadCancelBtn.disabled = false;
        els.uploadCloseBtn.disabled = false;
      }
    });

    // Escape closes inspector / sidebar
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        closeInspector();
        closeMobileSidebar();
      }
    });
  }

  function init() {
    state.chats = readStorage(STORAGE_KEYS.chats, []);
    state.bookmarks = readStorage(STORAGE_KEYS.bookmarks, []);
    state.customLectures = readStorage(STORAGE_KEYS.customLectures, []);
    state.settings = { ...DEFAULT_SETTINGS, ...readStorage(STORAGE_KEYS.settings, {}) };

    applyTheme(state.settings.theme);
    renderChatHistory();
    renderBookmarks();
    renderActiveChat();
    bindEvents();
    updateSendDisabled();
    loadBackendMeta();
  }

  init();
})();

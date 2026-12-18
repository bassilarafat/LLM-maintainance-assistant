// Radar Maintenance Assistant - front end (no external dependencies).
"use strict";

const $ = (sel) => document.querySelector(sel);
const messagesEl = $("#messages");
const input = $("#input");
const sendBtn = $("#send");
const equipmentSel = $("#equipment");

let history = []; // [{role, content}]
let busy = false;

// ------------------------------------------------------------------ markdown (minimal, safe)
function escapeHtml(s) {
  return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function inline(s) {
  return s
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[^*])\*([^*\s][^*]*)\*/g, "$1<em>$2</em>")
    .replace(/\[(\d{1,2})\]/g, '<a class="cite" data-n="$1">[$1]</a>');
}

function renderMarkdown(src) {
  const lines = escapeHtml(src).split("\n");
  const out = [];
  let list = null; // "ul" | "ol"
  let inCode = false, code = [];
  let para = [];
  let table = [];

  const flushPara = () => { if (para.length) { out.push("<p>" + inline(para.join("<br>")) + "</p>"); para = []; } };
  const closeList = () => { if (list) { out.push(`</${list}>`); list = null; } };
  const flushTable = () => {
    if (!table.length) return;
    const rows = table.filter((r) => !/^\s*\|?\s*:?-{2,}/.test(r));
    const cells = (r) => r.replace(/^\s*\|/, "").replace(/\|\s*$/, "").split("|").map((c) => inline(c.trim()));
    let html = "<table>";
    rows.forEach((r, i) => {
      const tag = i === 0 ? "th" : "td";
      html += "<tr>" + cells(r).map((c) => `<${tag}>${c}</${tag}>`).join("") + "</tr>";
    });
    out.push(html + "</table>");
    table = [];
  };

  for (const line of lines) {
    if (line.trim().startsWith("```")) {
      if (inCode) { out.push("<pre><code>" + code.join("\n") + "</code></pre>"); code = []; inCode = false; }
      else { flushPara(); closeList(); flushTable(); inCode = true; }
      continue;
    }
    if (inCode) { code.push(line); continue; }

    if (/^\s*\|.*\|\s*$/.test(line)) { flushPara(); closeList(); table.push(line); continue; }
    flushTable();

    let m;
    if ((m = line.match(/^(#{1,4})\s+(.*)$/))) {
      flushPara(); closeList();
      const lvl = m[1].length + 1;
      out.push(`<h${lvl}>${inline(m[2])}</h${lvl}>`);
    } else if ((m = line.match(/^\s*[-*•]\s+(.*)$/))) {
      flushPara();
      if (list !== "ul") { closeList(); out.push("<ul>"); list = "ul"; }
      out.push("<li>" + inline(m[1]) + "</li>");
    } else if ((m = line.match(/^\s*\d+[.)]\s+(.*)$/))) {
      flushPara();
      if (list !== "ol") { closeList(); out.push("<ol>"); list = "ol"; }
      out.push("<li>" + inline(m[1]) + "</li>");
    } else if (!line.trim()) {
      flushPara(); closeList();
    } else {
      if (list) closeList();
      para.push(line);
    }
  }
  if (inCode) out.push("<pre><code>" + code.join("\n") + "</code></pre>");
  flushPara(); closeList(); flushTable();
  return out.join("\n");
}

// ------------------------------------------------------------------ UI helpers
function scrollDown() { messagesEl.scrollTop = messagesEl.scrollHeight; }

function addUserMessage(text) {
  $("#welcome")?.remove();
  const el = document.createElement("div");
  el.className = "msg user";
  el.innerHTML = `<span class="who">You</span><div class="bubble"></div>`;
  el.querySelector(".bubble").textContent = text;
  messagesEl.appendChild(el);
  scrollDown();
}

function addAssistantMessage() {
  const el = document.createElement("div");
  el.className = "msg assistant";
  el.innerHTML = `
    <span class="who">Assistant</span>
    <div class="bubble"><span class="status-line">Searching documentation…</span></div>
    <div class="meta-row" hidden></div>
    <div class="sources" hidden></div>`;
  messagesEl.appendChild(el);
  scrollDown();
  return el;
}

function renderSources(container, sources) {
  container.innerHTML = "";
  for (const s of sources) {
    const card = document.createElement("div");
    card.className = `source kind-${s.kind}`;
    card.dataset.n = s.n;
    const href = "/api/files/" + s.doc_path.split("/").map(encodeURIComponent).join("/") + (s.page ? `#page=${s.page}` : "");
    card.innerHTML = `
      <div class="head">
        <span><b>[${s.n}]</b> ${escapeHtml(s.label)} ${s.kind === "error_code" ? "· exact code match" : ""}</span>
        <a href="${href}" target="_blank" rel="noopener">open</a>
      </div>
      <div class="snippet"></div>`;
    card.querySelector(".snippet").textContent = s.text;
    container.appendChild(card);
  }
}

function wireCitations(msgEl) {
  msgEl.querySelectorAll(".cite").forEach((a) => {
    a.addEventListener("click", () => {
      const srcBox = msgEl.querySelector(".sources");
      srcBox.hidden = false;
      const card = srcBox.querySelector(`.source[data-n="${a.dataset.n}"]`);
      if (!card) return;
      card.scrollIntoView({ behavior: "smooth", block: "nearest" });
      card.classList.add("flash");
      setTimeout(() => card.classList.remove("flash"), 1500);
    });
  });
}

function renderMeta(msgEl, sources, done) {
  const meta = msgEl.querySelector(".meta-row");
  meta.hidden = false;
  meta.innerHTML = "";
  const toggle = document.createElement("button");
  toggle.className = "toggle-src";
  toggle.textContent = sources.length ? `${sources.length} source${sources.length > 1 ? "s" : ""}` : "no sources found";
  toggle.disabled = !sources.length;
  toggle.onclick = () => { const s = msgEl.querySelector(".sources"); s.hidden = !s.hidden; };
  meta.appendChild(toggle);

  if (done && done.interaction_id) {
    const t = document.createElement("span");
    t.textContent = `${done.latency_s}s`;
    meta.appendChild(t);
    for (const [val, label, title] of [[1, "👍", "Helpful"], [-1, "👎", "Wrong / not helpful"]]) {
      const b = document.createElement("button");
      b.className = "fb"; b.textContent = label; b.title = title;
      b.onclick = async () => {
        let comment = "";
        if (val < 0) comment = prompt("What was wrong? (optional – helps improve the documentation)") || "";
        await fetch("/api/feedback", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ interaction_id: done.interaction_id, rating: val, comment }),
        });
        meta.querySelectorAll(".fb").forEach((x) => x.classList.remove("chosen"));
        b.classList.add("chosen");
      };
      meta.appendChild(b);
    }
  }
}

// ------------------------------------------------------------------ chat
async function send(text) {
  if (busy || !text.trim()) return;
  busy = true; sendBtn.disabled = true;
  addUserMessage(text);
  const msgEl = addAssistantMessage();
  const bubble = msgEl.querySelector(".bubble");
  let answer = "", sources = [], done = null, started = false;

  try {
    const resp = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: text, history, equipment: equipmentSel.value || null }),
    });
    if (!resp.ok) throw new Error(`Server error ${resp.status}: ${await resp.text()}`);

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    while (true) {
      const { value, done: eof } = await reader.read();
      if (eof) break;
      buf += decoder.decode(value, { stream: true });
      let idx;
      while ((idx = buf.indexOf("\n\n")) >= 0) {
        const raw = buf.slice(0, idx); buf = buf.slice(idx + 2);
        if (!raw.startsWith("data: ")) continue;
        const ev = JSON.parse(raw.slice(6));
        if (ev.type === "status" && !started) {
          bubble.innerHTML = `<span class="status-line">${escapeHtml(ev.message)}</span>`;
        } else if (ev.type === "sources") {
          sources = ev.sources;
          renderSources(msgEl.querySelector(".sources"), sources);
        } else if (ev.type === "token") {
          started = true;
          answer += ev.text;
          bubble.innerHTML = renderMarkdown(answer);
          scrollDown();
        } else if (ev.type === "done") {
          done = ev;
        } else if (ev.type === "error") {
          throw new Error(ev.message);
        }
      }
    }
    bubble.innerHTML = renderMarkdown(answer || "_(empty answer)_");
    wireCitations(msgEl);
    renderMeta(msgEl, sources, done);
    history.push({ role: "user", content: text }, { role: "assistant", content: answer });
  } catch (err) {
    bubble.innerHTML = `<span class="error">⚠ ${escapeHtml(String(err.message || err))}</span>`;
  } finally {
    busy = false; sendBtn.disabled = false; input.focus(); scrollDown();
  }
}

$("#composer").addEventListener("submit", (e) => {
  e.preventDefault();
  const text = input.value; input.value = ""; autosize();
  send(text);
});
input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("#composer").requestSubmit(); }
});
function autosize() { input.style.height = "auto"; input.style.height = Math.min(input.scrollHeight, 200) + "px"; }
input.addEventListener("input", autosize);
document.querySelectorAll(".example").forEach((b) => b.addEventListener("click", () => { input.value = b.textContent; autosize(); input.focus(); }));
$("#newChat").addEventListener("click", () => { history = []; location.reload(); });

// ------------------------------------------------------------------ status + equipment
async function refreshStatus() {
  const el = $("#status");
  try {
    const h = await (await fetch("/api/health")).json();
    const idx = h.index || {};
    const problems = [];
    if (!h.ollama) problems.push("Ollama not reachable");
    else {
      if (!h.llm_available) problems.push(`LLM '${h.llm_model}' not pulled`);
      if (!h.embed_available) problems.push(`embedding model '${h.embed_model}' not pulled`);
    }
    if (!idx.chunks) problems.push("knowledge base empty");
    el.className = "status " + (!h.ollama ? "bad" : problems.length ? "warn" : "ok");
    el.textContent = problems.length ? problems[0] : `${h.llm_model} · ${idx.documents} docs · ${idx.error_codes} codes`;
    el.title = problems.join("\n") || `LLM: ${h.llm_model}\nEmbeddings: ${h.embed_model}\nChunks: ${idx.chunks}`;
  } catch {
    el.className = "status bad"; el.textContent = "server offline";
  }
}

async function loadEquipment() {
  try {
    const list = await (await fetch("/api/equipment")).json();
    const cur = equipmentSel.value;
    equipmentSel.innerHTML = '<option value="">All equipment</option>' +
      list.filter((e) => e !== "general").map((e) => `<option>${escapeHtml(e)}</option>`).join("");
    equipmentSel.value = cur;
  } catch { /* ignore */ }
}

// ------------------------------------------------------------------ knowledge base drawer
async function loadDocs() {
  const docs = await (await fetch("/api/documents")).json();
  const h = await (await fetch("/api/health")).json();
  const idx = h.index || {};
  $("#docStats").textContent = `${idx.documents} documents · ${idx.chunks} chunks · ${idx.error_codes} error codes · embeddings: ${idx.embed_model || "-"}`;
  $("#docRows").innerHTML = docs.length ? docs.map((d) => `
    <tr>
      <td><a href="/api/files/${d.path.split("/").map(encodeURIComponent).join("/")}" target="_blank">${escapeHtml(d.path)}</a>
        ${d.warnings.length ? `<div class="warn">⚠ ${escapeHtml(d.warnings.join("; "))}</div>` : ""}</td>
      <td>${escapeHtml(d.category)}</td><td>${escapeHtml(d.equipment)}</td>
      <td>${d.n_chunks}${d.n_error_codes ? ` (${d.n_error_codes} codes)` : ""}</td>
    </tr>`).join("") : `<tr><td colspan="4">No documents indexed yet. Add files to the <code>data/</code> folder and click “Index”.</td></tr>`;
}

async function startIngest(rebuild) {
  if (rebuild && !confirm("Drop the whole index and re-embed every document?")) return;
  const r = await fetch("/api/ingest", {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ rebuild }),
  });
  if (!r.ok) { alert((await r.json()).detail || "Failed to start indexing"); return; }
  pollIngest();
}

async function pollIngest() {
  const logEl = $("#ingestLog");
  logEl.hidden = false;
  $("#reindex").disabled = $("#rebuild").disabled = true;
  const st = await (await fetch("/api/ingest")).json();
  logEl.textContent = st.log.join("\n") || "Starting…";
  logEl.scrollTop = logEl.scrollHeight;
  if (st.running) { setTimeout(pollIngest, 1000); return; }
  $("#reindex").disabled = $("#rebuild").disabled = false;
  loadDocs(); loadEquipment(); refreshStatus();
}

$("#openDocs").addEventListener("click", () => { $("#drawer").hidden = false; loadDocs(); });
$("#closeDocs").addEventListener("click", () => { $("#drawer").hidden = true; });
$("#reindex").addEventListener("click", () => startIngest(false));
$("#rebuild").addEventListener("click", () => startIngest(true));

refreshStatus(); loadEquipment();
setInterval(refreshStatus, 30000);
input.focus();

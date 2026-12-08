(() => {
  const $ = (id) => document.getElementById(id);
  const el = {
    tabs: $("tabs"), input: $("passage-input"), reading: $("reading-view"),
    count: $("char-count"), edit: $("edit-btn"), remove: $("remove-btn"),
    sample: $("sample-select"), form: $("ask-form"), question: $("question"),
    kMinus: $("k-minus"), kPlus: $("k-plus"), kValue: $("k-value"),
    ask: $("ask-btn"), status: $("status"), results: $("results"),
    empty: $("empty"), chip: $("model-chip"), how: $("how-btn"), dialog: $("how-dialog"),
  };

  const SAMPLES = [
    { name: "Python (short)", question: "Who created Python?", passages: [
      "Python is a high-level programming language created by Guido van Rossum. It supports object-oriented programming and is widely used for web development, data analysis and automation." ] },
    { name: "University of Notre Dame", question: "To whom did the Virgin Mary allegedly appear in 1858 in Lourdes, France?", passages: [
      "Architecturally, the school has a Catholic character. Atop the Main Building's gold dome is a golden statue of the Virgin Mary. Immediately in front of the Main Building and facing it, is a copper statue of Christ with arms upraised with the legend \"Venite Ad Me Omnes\". Next to the Main Building is the Basilica of the Sacred Heart. Immediately behind the basilica is the Grotto, a Marian place of prayer and reflection. It is a replica of the grotto at Lourdes, France where the Virgin Mary reputedly appeared to Saint Bernadette Soubirous in 1858." ] },
    { name: "Two passages (mountains)", question: "Which mountain is the second highest in the world?", passages: [
      "Mount Everest, on the border of Nepal and China, is Earth's highest mountain above sea level. Its summit stands at 8,849 metres. It was first climbed by Edmund Hillary and Tenzing Norgay in 1953.",
      "K2, on the border of Pakistan and China, is the second-highest mountain on Earth at 8,611 metres. It is considered one of the hardest of the eight-thousanders to climb and was first summited in 1954 by an Italian expedition." ] },
  ];

  const state = { passages: [""], active: 0, answers: [], editing: true, topK: 3, maxK: 10, busy: false };

  // ---------- helpers
  const escapeHtml = (s) => s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const swatch = (rank) => ((rank - 1) % 5) + 1;
  const hasAnswers = (i) => state.answers.some((a) => a.context_index === i);

  // ---------- passages
  function renderTabs() {
    el.tabs.innerHTML = "";
    state.passages.forEach((_, i) => {
      const b = document.createElement("button");
      b.type = "button"; b.className = "tab"; b.setAttribute("role", "tab");
      b.setAttribute("aria-selected", String(i === state.active));
      b.innerHTML = `Passage ${i + 1}${hasAnswers(i) ? '<span class="dot" aria-label="has answers"></span>' : ""}`;
      b.onclick = () => { state.active = i; state.editing = !hasAnswers(i); renderPassage(); };
      el.tabs.appendChild(b);
    });
    const add = document.createElement("button");
    add.type = "button"; add.className = "tab add"; add.textContent = "+"; add.setAttribute("aria-label", "Add passage");
    add.disabled = state.passages.length >= 10;
    add.onclick = () => { state.passages.push(""); state.active = state.passages.length - 1; state.editing = true; renderPassage(); el.input.focus(); };
    el.tabs.appendChild(add);
  }

  function renderPassage() {
    const text = state.passages[state.active];
    const showReading = !state.editing && hasAnswers(state.active);
    el.input.hidden = showReading; el.reading.hidden = !showReading;
    el.edit.hidden = !showReading;
    el.remove.hidden = state.passages.length < 2;
    if (showReading) {
      const spans = state.answers.filter((a) => a.context_index === state.active).sort((a, b) => a.start - b.start);
      let html = "", pos = 0;
      spans.forEach((a) => {
        html += escapeHtml(text.slice(pos, a.start));
        html += `<mark data-c="${swatch(a.rank)}" data-rank="${a.rank}">${escapeHtml(text.slice(a.start, a.end))}<sup>${a.rank}</sup></mark>`;
        pos = a.end;
      });
      el.reading.innerHTML = html + escapeHtml(text.slice(pos));
    } else if (el.input.value !== text) {
      el.input.value = text;
    }
    el.count.textContent = `${text.length.toLocaleString()} characters`;
    renderTabs();
  }

  el.input.addEventListener("input", () => {
    state.passages[state.active] = el.input.value;
    el.count.textContent = `${el.input.value.length.toLocaleString()} characters`;
    markStale();
  });
  el.edit.onclick = () => { state.editing = true; renderPassage(); el.input.focus(); };
  el.remove.onclick = () => {
    state.passages.splice(state.active, 1);
    state.answers = state.answers.filter((a) => a.context_index !== state.active)
      .map((a) => ({ ...a, context_index: a.context_index > state.active ? a.context_index - 1 : a.context_index }));
    state.active = Math.max(0, state.active - 1); state.editing = !hasAnswers(state.active);
    renderPassage(); renderResults();
  };

  el.sample.onchange = () => {
    const s = SAMPLES[el.sample.value]; if (!s) return;
    state.passages = [...s.passages]; state.active = 0; state.editing = true; state.answers = [];
    el.question.value = s.question; el.sample.value = "";
    setStatus(""); renderPassage(); renderResults();
  };

  // ---------- answers count
  function setK(k) {
    state.topK = Math.min(state.maxK, Math.max(1, k)); el.kValue.textContent = state.topK;
    el.kMinus.disabled = state.topK <= 1; el.kPlus.disabled = state.topK >= state.maxK;
  }
  el.kMinus.onclick = () => setK(state.topK - 1);
  el.kPlus.onclick = () => setK(state.topK + 1);

  // ---------- results
  function markStale() { if (state.answers.length) el.results.classList.add("stale"); }
  function setStatus(msg, isError = false) { el.status.textContent = msg; el.status.className = "status" + (isError ? " error" : ""); }

  function renderResults() {
    el.results.innerHTML = ""; el.results.classList.remove("stale");
    el.empty.hidden = state.answers.length > 0;
    const multi = state.passages.length > 1;
    state.answers.forEach((a) => {
      const li = document.createElement("li");
      const pct = Math.round(a.confidence * 100);
      li.innerHTML = `<button type="button" class="answer">
        <div class="answer-top"><span class="swatch" data-c="${swatch(a.rank)}">${a.rank}</span>
          <span class="answer-text">${escapeHtml(a.text)}</span></div>
        <div class="answer-meta"><div class="bar" aria-hidden="true"><i style="width:${Math.max(pct, 2)}%"></i></div>
          <span class="pct">${pct}%</span></div>
        <div class="answer-sub">confidence${multi ? ` · from passage ${a.context_index + 1}` : ""} · score ${a.score}</div></button>`;
      li.firstElementChild.onclick = () => focusAnswer(a);
      el.results.appendChild(li);
    });
    renderTabs();
  }

  function focusAnswer(a) {
    state.active = a.context_index; state.editing = false; renderPassage();
    const m = el.reading.querySelector(`mark[data-rank="${a.rank}"]`);
    if (m) { m.scrollIntoView({ block: "center", behavior: "smooth" }); m.classList.remove("pulse"); void m.offsetWidth; m.classList.add("pulse"); }
  }

  // ---------- ask
  el.form.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (state.busy) return;
    const map = []; const sent = [];
    state.passages.forEach((p, i) => { if (p.trim()) { map.push(i); sent.push(p); } });
    if (!sent.length) { setStatus("Add at least one passage to search.", true); return; }

    state.busy = true; el.ask.disabled = true; el.ask.textContent = "Finding answers…"; setStatus("");
    try {
      const r = await fetch("/api/answer", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: el.question.value, contexts: sent, top_k: state.topK }) });
      const data = await r.json();
      if (!r.ok) throw new Error(data.error || "Something went wrong.");
      state.answers = data.answers.map((a) => ({ ...a, context_index: map[a.context_index] }));
      state.editing = !state.answers.length;
      if (state.answers.length) state.active = state.answers[0].context_index;
      renderPassage(); renderResults();
      const n = state.answers.length;
      setStatus(n ? `${n} ${n === 1 ? "answer" : "answers"} · ${data.windows} ${data.windows === 1 ? "window" : "windows"} · ${data.latency_ms} ms`
                  : "No answer found in these passages.");
    } catch (err) {
      setStatus(err.message === "Failed to fetch" ? "Can't reach the server. Check that the app is running." : err.message, true);
    } finally {
      state.busy = false; el.ask.disabled = false; el.ask.textContent = "Find answers";
    }
  });
  el.question.addEventListener("input", markStale);

  // ---------- model status + dialog
  async function loadHealth() {
    try {
      const h = await (await fetch("/api/health")).json();
      state.maxK = h.limits.max_top_k; setK(state.topK);
      const label = h.source === "fine-tuned" ? "Fine-tuned" : "Fallback model";
      el.chip.textContent = `${label} · ${h.architecture} · ${h.device}`;
      el.chip.dataset.state = h.source === "fine-tuned" ? "ok" : "fallback";
      el.chip.title = h.model;
    } catch { el.chip.textContent = "Server offline"; el.chip.dataset.state = "error"; }
  }
  el.how.onclick = () => el.dialog.showModal();
  el.dialog.addEventListener("click", (e) => { if (e.target === el.dialog) el.dialog.close(); });

  SAMPLES.forEach((s, i) => { const o = document.createElement("option"); o.value = i; o.textContent = s.name; el.sample.appendChild(o); });
  setK(3); renderPassage(); renderResults(); loadHealth();
})();

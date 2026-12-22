/* DocRAG's demo page (PROGRESS.md D76, D79, D80, D81). No framework, no build step.

   Two views: "open" (the question is the focus) and "desk" (question and answer on the left, the
   closest pages beside them, one filing page over the rest). While someone types, the page asks
   GET /retrieve for the closest pages; in a pause it lets the server prepare the full search
   (POST /prepare); it answers (POST /query, streamed) only on Enter or Ask. */
(() => {
  'use strict';
  const $ = (id) => document.getElementById(id);
  const calm = window.matchMedia('(prefers-reduced-motion: reduce)');
  const desk = window.matchMedia('(min-width: 860px)');     // a desk; else one column
  const MIN_WORDS = 3, EVERY_MS = 250, PAUSE_MS = 400, N_PAGES = 5;
  const MOVE_MS = 200, EASE = 'cubic-bezier(.2,.7,.2,1)';   // all of a preview's motion, together
  const SETTLE_MS = 420, DRAW_MS = 560, LABEL_MS = 160;     // the cited page settles, then its box is drawn
  const ZOOMS = [0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3];
  const ARROW = '<svg viewBox="0 0 18 10" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><path d="M0 5h16M12 1l4 4-4 4"/></svg>';
  const LABEL_PREVIEW = 'best match so far (search only)', LABEL_CITED = 'cited by the answer';
  // offered only when their filing is among those served; the last four are the offline sample's
  const EXAMPLES = [
    ['AAPL_2024', "What was Apple's total net sales in fiscal 2024?"],
    ['MSFT_2025', 'How many employees did Microsoft have at the end of fiscal 2025?'],
    ['MRK_2023', "What was Merck's effective tax rate in 2023?"],
    ['GOOGL_2025', 'Which segment generated the most revenue for Alphabet in 2025?'],
    ['BOLT_2024', 'How many manufacturing plants does Bolt operate?'],
    ['ACME_2024', "What was Acme's total net sales in fiscal 2024?"],
    ['CORE_2024', 'How much free cash flow did Core Health generate in fiscal 2024?'],
    ['BOLT_2024', "Who is Bolt's auditor?"],
  ];
  // everyday names for the corpus's companies; EDGAR's are like "COSTCO WHOLESALE CORP /NEW"
  const NAMES = {
    AAPL: 'Apple', ABBV: 'AbbVie', ADBE: 'Adobe', COST: 'Costco', CSCO: 'Cisco', GOOGL: 'Alphabet',
    JNJ: 'Johnson & Johnson', KO: 'Coca-Cola', LLY: 'Eli Lilly', MCD: "McDonald's", META: 'Meta',
    MRK: 'Merck', MSFT: 'Microsoft', NKE: 'Nike', NVDA: 'NVIDIA', PEP: 'PepsiCo', PFE: 'Pfizer',
    PG: 'Procter & Gamble', TMO: 'Thermo Fisher', UNH: 'UnitedHealth', WMT: 'Walmart',
  };

  let mode = 'idle';                       // idle | preview | answering | answer
  let ready = false, reranks = false;
  let preview = null;                      // the last preview shown
  let asked = '', askedText = '', askSeq = 0;   // the last question asked (its key, its text), and how many so far
  let current = { elements: [], active: null, ctx: null };
  let finished = null;                     // the last complete answer, until the next question is asked
  const docs = new Map();                  // doc_id -> the served filing's metadata
  const previewCache = new Map();          // normalized query -> /retrieve response

  // When each step of the last question happened (User Timing): `docrag demo-record` reads them.
  const STEPS = ['enter', 'request-received', 'retrieval-done', 'first-text', 'answer-shown', 'box-drawn'];
  const mark = (step, detail) => {
    const name = `docrag:${step}`;
    if (!performance.getEntriesByName(name).length) performance.mark(name, { detail });
  };

  // ---- small helpers ----
  function make(tag, cls, text) {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined) n.textContent = text;
    return n;
  }
  const words = (s) => s.trim().split(/\s+/).filter(Boolean).length;
  const keyOf = (s) => s.trim().toLowerCase().replace(/\s+/g, ' ');
  const setState = (s) => { document.body.dataset.state = s; };
  const stateIs = (s) => document.body.dataset.state === s;
  const pageKey = (x) => `${x.doc_id}:${x.page}`;
  const sentence = (s) => { const t = s.trim(); return t.charAt(0).toUpperCase() + t.slice(1) + (/[.!?]$/.test(t) ? '' : '.'); };
  function took(ms) { return ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} s`; }

  function nameOf(docId) {
    const d = docs.get(docId), ticker = d ? d.ticker : docId.split('_')[0];
    return NAMES[ticker] || (d ? d.company.replace(/,? (inc|corp|co|ltd|plc)\.?$/i, '') : ticker);
  }
  const yearOf = (docId) => { const d = docs.get(docId); return d ? d.fiscal_year : docId.split('_')[1]; };
  const placeOf = (docId, page) => `${nameOf(docId)}, fiscal ${yearOf(docId)} ${docs.has(docId) ? docs.get(docId).form_type : 'filing'}, page\u00a0${page}`;

  // an element id the answer names, as a place in a filing if it is one
  function sourceOf(id) {
    const m = /^(.+):p(\d+):/.exec(id);
    return m && docs.has(m[1]) ? placeOf(m[1], Number(m[2])) : id;
  }

  // ---- the server: ready when its models are loaded; opening the page starts that if need be ----
  const HINT_OPEN = 'The closest pages appear while you type. Press Enter or Ask for the answer.';
  const HINT_DESK = 'Press Enter or Ask for the answer.';
  let hint = '';                           // what the line under the field says when nothing is wrong
  function setHint(text) { hint = text; $('hint').textContent = text; }
  async function refreshStatus() {
    try {
      const h = await (await fetch('/health')).json();
      if (h.ready) { await opened(h); return; }
      serverIs(h.error ? 'failed' : 'loading', h.error ? 'Not available' : 'Loading the search models');
      setHint(h.error
        ? `The search could not start: ${sentence(h.error)} Reload this page to try again.`
        : 'The search models are still loading. You can type now; the closest pages appear once they are loaded.');
      setTimeout(refreshStatus, h.error ? 5000 : 2500);
    } catch (_) {
      serverIs('offline', 'Server not reachable');
      setHint('The server does not answer. This page keeps trying.');
      setTimeout(refreshStatus, 4000);
    }
  }
  function serverIs(what, text) { document.body.dataset.server = what; $('status').textContent = text; }

  async function opened(h) {
    try { for (const d of await (await fetch('/documents')).json()) docs.set(d.doc_id, d); } catch (_) { /* ids serve as names */ }
    try { reranks = (await (await fetch('/config')).json()).config.retrieval.rerank === true; } catch (_) { /* then it is not claimed */ }
    ready = true;
    const companies = new Set([...docs.values()].map((d) => d.ticker)).size;
    serverIs('ready', docs.size ? `${docs.size} filings, ${companies} companies` : 'Ready');
    if (h.stub) { document.body.dataset.stub = ''; $('status').textContent = `${docs.size} filings, offline sample`; }
    setHint(document.body.dataset.view === 'desk' ? HINT_DESK : HINT_OPEN + (h.stub ? ' Stand-in models write the sample’s answers.' : ''));
    $('go').disabled = false;
    offerExamples(); printPile(); pump();
    if (words($('q').value) >= MIN_WORDS) prepare();       // typed while the models were loading
  }

  function offerExamples() {
    const list = $('examples'); list.replaceChildren();
    for (const [doc, text] of EXAMPLES) {
      if (!docs.has(doc) || list.children.length === 4) continue;
      const li = make('li'), b = make('button'); b.type = 'button';
      b.append(make('span', '', text.replace(/'/g, '’')));
      b.insertAdjacentHTML('beforeend', ARROW);
      b.onclick = () => { $('q').value = text; fit(); ask(text); };
      li.append(b); list.append(li);
    }
    $('examplewrap').hidden = !list.children.length;
  }

  // Sheets on the desk behind the question: blank while the models load, then the first pages of
  // filings that are served.
  function layPile() {
    const pile = make('div', 'pile'); pile.setAttribute('aria-hidden', 'true');
    for (const [x, y, turn] of [[46, 4, 7], [8, 25, -5], [52, 47, 3], [16, 66, -9]]) {   // left %, top %, degrees
      const sheet = make('div', 'sheet'); sheet.style.cssText = `left:${x}%;top:${y}%;transform:rotate(${turn}deg)`;
      pile.append(sheet);
    }
    document.body.prepend(pile);
  }
  function printPile() {
    if (document.body.dataset.view !== 'open' || !window.matchMedia('(min-width: 1080px)').matches) return;
    const latest = [...new Map([...docs.values()].map((d) => [d.ticker, d])).values()];
    document.querySelectorAll('.pile .sheet').forEach((sheet, i) => {
      if (!latest[i]) { sheet.remove(); return; }
      const img = make('img', 'cover'); img.alt = ''; img.src = `/docs/${encodeURIComponent(latest[i].doc_id)}/thumb/1.webp`;
      img.decode().then(() => {
        sheet.append(img);
        if (!calm.matches) img.animate([{ opacity: 0 }, { opacity: 1 }], { duration: MOVE_MS });
      }, () => {});
    });
  }

  // ---- from the opening to the desk: the question moves to its place, the rest appears ----
  function toDesk() {
    if (document.body.dataset.view === 'desk') return;
    const slip = $('form'), from = slip.getBoundingClientRect();
    document.body.dataset.view = 'desk'; fit();
    if (ready) setHint(HINT_DESK);
    window.scrollTo(0, 0);
    $('status').textContent = 'stub' in document.body.dataset ? 'Offline sample' : '';
    $('previewwrap').hidden = $('stagewrap').hidden = false;
    if (calm.matches) return;
    const to = slip.getBoundingClientRect();
    slip.animate([{ transform: `translate(${from.left - to.left}px, ${from.top - to.top}px)` }, { transform: 'none' }], { duration: MOVE_MS, easing: EASE });
    for (const id of ['previewwrap', 'stagewrap']) $(id).animate([{ opacity: 0 }, { opacity: 1 }], { duration: MOVE_MS });
  }

  // the question's field is as tall as its text (field-sizing does it where the browser can)
  const sizes = CSS.supports('field-sizing', 'content');
  function fit() {
    if (sizes) return;
    const q = $('q'); q.style.height = 'auto'; q.style.height = `${q.scrollHeight}px`;
  }

  // ---- search preview while typing (GET /retrieve): a throttle, not a wait for a pause ----
  // About one request per EVERY_MS, one at a time, always for the newest text; the text the typing
  // ends on always gets its own. A request is never cancelled by the next key: its result shows
  // even if the text has moved on, unless a newer one is already on the page.
  let wanted = '', inFlight = false, timer = null, lastSent = -Infinity;
  let sentSeq = 0, shownSeq = 0, shownKey = '';
  let onlyKey = null;                      // after Enter: only the question's own preview may still show

  $('q').addEventListener('input', () => {
    const q = $('q').value;
    fit();
    const key = keyOf(q);
    if (mode === 'answer' && key !== asked) leaveAnswer();
    else if (mode === 'preview' && finished && key === asked) returnToAnswer();
    else if (mode === 'preview' && stateIs('error') && key !== asked) { clearReply(); setState('preview'); }
    if ($('hint').textContent !== hint) $('hint').textContent = hint;
    sayWhich();
    onlyKey = null; clearTimeout(pause);
    if (q.trim() !== prepared) prepared = '';              // the server may drop a text that was left
    if (words(q) < MIN_WORDS) {
      wanted = ''; shownSeq = sentSeq; shownKey = '';      // what is still on its way is too late
      $('previewnote').textContent = q.trim() ? `Type ${MIN_WORDS} words or more.` : '';
      quiet();
      return;
    }
    wanted = q; pump(); quiet();           // never answers: Enter does
    pause = setTimeout(prepare, PAUSE_MS);
  });
  $('q').addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); $('form').requestSubmit($('go').disabled ? null : $('go')); }
  });

  // The last answer stays to be read, quietly, until the next question is asked. Its box does not:
  // the page now follows the new text. The same question typed again brings all of it back.
  function leaveAnswer() {
    mode = 'preview'; setState('preview'); shownKey = ''; performance.clearMarks('docrag:preview');
    $('reply').classList.add('stale'); clearBoxes();
    for (const b of $('cites').querySelectorAll('.cite')) { b.disabled = true; b.setAttribute('aria-current', 'false'); }
  }
  function returnToAnswer() {
    mode = 'answer'; setState(finished.is_refusal ? 'refused' : 'answered'); $('reply').classList.remove('stale');
    for (const b of $('cites').querySelectorAll('.cite')) b.disabled = false;
    const el = current.elements.find((e) => e.element_id === current.active), p = previewCache.get(asked);
    if (el) showElement(el, false);
    else if (p && p.pages.length) showPreviewPage(p.pages[0]);
  }
  // whose answer, or whose failure, is on the page once the field says something else
  function sayWhich() {
    const other = (mode === 'answering' || finished !== null || stateIs('error')) && keyOf($('q').value) !== asked;
    $('about').hidden = !other; $('about').textContent = other ? `You asked: ${askedText}` : '';
  }

  // ---- when the typing pauses, the server runs this text's full search ahead (POST /prepare) ----
  // Reranking included, no model call. An answer to the same text then uses it; the server puts
  // previews and answers first. If it fails, nothing is lost: the answer searches for itself.
  let pause = null, prepared = '', canPrepare = true;
  async function prepare() {
    const question = $('q').value.trim();
    if (!ready || !canPrepare || question === prepared) return;
    prepared = question;
    try {
      const res = await fetch('/prepare', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ question }) });
      if (res.status === 409) canPrepare = false;          // this configuration would pay a model for it
      else if (!res.ok && prepared === question) prepared = '';
    } catch (_) { if (prepared === question) prepared = ''; }
  }

  // busy while a newer preview is on its way; tests and screen readers can tell it from the last one
  const quiet = () => $('previewnote').setAttribute('aria-busy', String(inFlight || wanted !== ''));

  function pump() {
    clearTimeout(timer);
    if (!wanted || !ready) return;
    const q = wanted, key = keyOf(q);
    if (previewCache.has(key)) { wanted = ''; showPreview(++sentSeq, key, previewCache.get(key), true); return; }
    if (inFlight) return;                  // pump runs again when it returns
    const wait = lastSent + EVERY_MS - performance.now();
    if (wait > 0) { timer = setTimeout(pump, wait); return; }
    wanted = ''; inFlight = true; lastSent = performance.now();
    loadPreview(q, key, ++sentSeq).finally(() => { inFlight = false; pump(); quiet(); });
  }

  const stillNews = (seq, key) => seq > shownSeq && (onlyKey === null || key === onlyKey);

  async function loadPreview(q, key, seq) {
    try {
      const res = await reached(fetch(`/retrieve?q=${encodeURIComponent(q.trim())}&n=${N_PAGES}`));
      if (!res.ok) throw new Error(await reason(res));
      const d = await res.json();
      previewCache.set(key, d);
      showPreview(seq, key, d, false);
    } catch (e) {
      if (!stillNews(seq, key)) return;
      shownSeq = seq; shownKey = '';
      $('previewnote').textContent = `The search preview is not available. ${sentence(e.message)}`;
      toDesk();
      if (mode === 'answering' || (mode !== 'answer' && !onShow())) showEmpty('There is no search preview for this question.');
    }
  }

  // a request the server could not serve says why (D70): FastAPI puts it in "detail"
  async function reason(res) {
    const t = await res.text(); let d = null;
    try { d = JSON.parse(t).detail; } catch (_) { /* not JSON */ }
    if (Array.isArray(d)) d = d.map((x) => x.msg).join('; ');
    return typeof d === 'string' && d ? d : `The server answered with status ${res.status}`;
  }
  // the browser's own words for a lost connection are like "Failed to fetch"
  const reached = (promise) => promise.catch(() => { throw new Error('The connection to the server failed. Check that it is still running'); });

  function showPreview(seq, key, d, cached) {
    if (!stillNews(seq, key)) return;      // a late result never replaces a newer one
    shownSeq = seq;
    if (key === shownKey) return;          // already on the page
    shownKey = key;
    renderPreview(key, d);
    const best = d.pages[0];
    performance.mark('docrag:preview', { detail: { q: d.q, best: best ? `${best.doc_id} p${best.page}` : null, latency_ms: d.latency_ms, cached } });
    clearTimeout(tell); tell = setTimeout(tellPages, PAUSE_MS);
  }

  // a screen reader hears of the closest pages once per question, when the typing rests
  let tell = null, told = false;
  function tellPages() {
    if (told || mode !== 'preview' || !preview.pages.length) return;
    told = true; $('say').textContent = `${preview.pages.length > 1 ? `${preview.pages.length} closest pages` : 'One close page'} found by search. Press Enter for the answer.`;
  }

  function renderPreview(key, d) {
    preview = d;
    toDesk(); $('previewwrap').hidden = false;
    $('previewnote').textContent = d.pages.length
      ? `The ${d.pages.length > 1 ? `${d.pages.length} closest pages` : 'closest page'} so far, by search only.`
      : 'No page matches these words yet.';
    renderCards(d.pages);
    if (mode === 'answer') {               // after the answer: it changes nothing but the comparison
      if (key === asked) compare();
      return;
    }
    if (mode === 'answering' && key !== asked) return;     // the next question, typed meanwhile
    if (mode !== 'answering') mode = 'preview';
    if (mode === 'preview' && !stateIs('error')) setState('preview');              // an error stays until the text changes
    if (d.pages.length) showPreviewPage(d.pages[0]);
    else showEmpty('No page matches these words yet.');
  }

  // Cards that stay where they are are not touched, so updates that arrive close together do not
  // flicker: only a new card fades in, only a card whose rank changed slides, from wherever it is
  // now.
  function renderCards(pages) {
    const box = $('cards'), had = [...box.children];
    const before = new Map(had.map((c) => [c.dataset.key, c.getBoundingClientRect()]));
    const old = new Map(had.map((c) => [c.dataset.key, c]));
    const cards = pages.map((p, i) => {
      const c = old.get(`${p.doc_id}:${p.page}`) || makeCard(p);
      c.classList.toggle('best', i === 0); c.dataset.rank = i + 1;
      return c;
    });
    for (const c of had) if (!cards.includes(c)) c.remove();
    cards.forEach((c, i) => { if (box.children[i] !== c) box.insertBefore(c, box.children[i] || null); });
    markCards();
    if (calm.matches) return;
    cards.forEach((c, i) => {
      const b = before.get(c.dataset.key);
      if (!b) {                            // slip in, each a little after the one before it
        c.enter = c.animate([{ transform: 'translateX(-14px)', opacity: 0 }, { transform: 'none', opacity: 1 }],
          { duration: MOVE_MS - 10 * (N_PAGES - 1), delay: 10 * i, easing: EASE, fill: 'backwards' });
        return;
      }
      if (c.enter && c.enter.playState === 'running') return;
      if (c.slide) c.slide.cancel();       // measured above, so the new slide starts where it was
      const a = c.getBoundingClientRect(), dx = b.left - a.left, dy = b.top - a.top;
      if (dx || dy) c.slide = c.animate([{ transform: `translate(${dx}px, ${dy}px)` }, { transform: 'none' }], { duration: MOVE_MS, easing: EASE });
    });
  }

  function makeCard(p) {
    const c = make('button', 'card'); c.type = 'button'; c.dataset.key = `${p.doc_id}:${p.page}`;
    const thumb = make('span', 'thumb'), img = make('img'); img.alt = '';
    img.src = `/docs/${encodeURIComponent(p.doc_id)}/thumb/${p.page}.webp`;
    thumb.append(img);
    c.append(thumb, make('span', 'who', nameOf(p.doc_id)), make('span', 'where', `${yearOf(p.doc_id)}, p.\u00a0${p.page}`));
    c.onclick = () => {                    // a page the answer cites opens as that, not as a match
      const cited = mode === 'answer' ? current.elements.filter((e) => pageKey(e) === c.dataset.key) : [];
      if (cited.length) { showElement(cited.find((e) => e.element_id === current.active) || cited[0], true); return; }
      const hit = (preview ? preview.pages : []).find((x) => pageKey(x) === c.dataset.key);
      if (hit) showPreviewPage(hit, true);
    };
    return c;
  }

  // which of the strip's pages is the one on show, and which ones the answer cites
  function markCards() {
    for (const c of $('cards').children) {
      const cited = mode === 'answer' && current.elements.some((e) => pageKey(e) === c.dataset.key);
      c.classList.toggle('cited', cited);
      c.setAttribute('aria-current', String(c.dataset.key === pageOn));
      c.setAttribute('aria-label', `${c.querySelector('.who').textContent} ${c.querySelector('.where').textContent}, match ${c.dataset.rank}${cited ? ', cited by the answer' : ''}`);
    }
  }

  function showPreviewPage(p, chosen = false) {
    const boxes = p.element ? [{ bbox: p.element.bbox, cls: 'preview', label: p.rank === 1 ? LABEL_PREVIEW : `match ${p.rank} (search only)` }] : [];
    for (const b of $('cites').querySelectorAll('.cite')) b.setAttribute('aria-current', 'false');
    showPage(p.doc_id, p.page, boxes, 'search preview', chosen);
  }

  // ---- the answer (POST /query, streamed): only on Enter / Ask ----
  $('form').addEventListener('submit', (e) => {
    e.preventDefault();
    const q = $('q').value.trim();
    if (q.length >= 3) { ask(q); return; }                 // the API's own minimum
    if (!ready) return;
    const text = q ? 'Type at least 3 characters.' : `Type a question first${document.body.dataset.view === 'open' && !$('examplewrap').hidden ? ', or choose one below' : ''}.`;
    $('hint').textContent = $('say').textContent = text; $('q').focus();
  });
  $('retry').onclick = () => { $('q').value = askedText; fit(); ask(askedText); };

  const busyAsking = (on) => { $('go').disabled = on; for (const b of $('examples').querySelectorAll('button')) b.disabled = on; };

  function clearReply() {
    finished = null; told = false; clearTimeout(tell);
    $('answer').textContent = ''; $('reply').classList.remove('stale'); delete $('answer').dataset.size;
    $('answer').setAttribute('aria-busy', 'false');
    for (const id of ['cites', 'meta', 'ctx']) $(id).replaceChildren();
    for (const id of ['err', 'stage', 'viewnote', 'about', 'say']) $(id).textContent = '';
    for (const id of ['viewnote', 'about', 'refusednote', 'failure', 'details']) $(id).hidden = true;
    $('details').open = false;
    current = { elements: [], active: null, ctx: null };
  }

  async function ask(question) {
    if ($('go').disabled) return;          // one at a time, and not before the server is ready
    clearTimeout(timer); clearTimeout(pause);
    for (const s of STEPS) performance.clearMarks(`docrag:${s}`);
    // the example, "Ask again" or Ask that was pressed goes away now: the focus moves on to the answer
    const pressed = document.activeElement.closest('#examples, #failure, #go');
    mark('enter'); toDesk(); clearReply(); fold(true); mode = 'answering'; askSeq++; askedText = question;
    if (pressed) $('reply').focus({ preventScroll: true });
    busyAsking(true); setState('searching'); $('stage').textContent = 'Searching the filings';
    $('answer').setAttribute('aria-busy', 'true');
    // Of the previews only the question's own still shows: the server's first search stage is the
    // same for both, so asking for it costs the answer no time. The last answer's box goes now.
    const key = asked = onlyKey = keyOf(question);
    viewShown = ++viewSeq;                 // a page that is still loading was for an earlier text
    clearBoxes();
    if (question !== prepared) prepared = '';
    if (words(question) < MIN_WORDS) {     // it gets no preview: nothing of the last one stays
      wanted = ''; shownKey = ''; $('previewwrap').hidden = true; showEmpty('The cited page shows here.');
    } else if (shownKey === key) {
      wanted = ''; if (preview.pages.length) showPreviewPage(preview.pages[0]);
    } else { wanted = question; lastSent = -Infinity; }
    pump(); quiet();
    try {
      const res = await reached(fetch('/query', { method: 'POST', headers: { 'content-type': 'application/json', 'accept': 'text/event-stream' }, body: JSON.stringify({ question, stream: true }) }));
      if (!res.ok) throw new Error(await reason(res));
      await readSSE(res, onEvent);
      if (!finished && $('failure').hidden) throw new Error('the answer stream ended without an answer');
    } catch (e) { failed(e.message || String(e)); }
    finally {
      busyAsking(false); $('answer').setAttribute('aria-busy', 'false'); $('stage').textContent = '';
      if (mode === 'answering') {          // no answer came: the page of the preview on the cards
        mode = 'preview';
        if (shownKey && preview.pages.length) showPreviewPage(preview.pages[0]);
      }
      sayWhich();
    }
  }

  async function readSSE(res, handler) {
    const reader = res.body.getReader(); const dec = new TextDecoder(); let buf = '';
    while (true) {
      const { value, done } = await reached(reader.read()); if (done) break;
      buf = (buf + dec.decode(value, { stream: true })).replace(/\r\n/g, '\n');
      let idx;
      while ((idx = buf.indexOf('\n\n')) >= 0) {
        const raw = buf.slice(0, idx); buf = buf.slice(idx + 2);
        let ev = 'message', data = '';
        for (const line of raw.split('\n')) {
          if (line.startsWith('event:')) ev = line.slice(6).trim();
          else if (line.startsWith('data:')) data += line.slice(5).trim();
        }
        if (data) handler(ev, JSON.parse(data));
      }
    }
  }

  function onEvent(ev, d) {
    if (ev === 'status') {
      mark('request-received');
      const writing = d.stage !== 'retrieving';
      setState(writing ? 'writing' : 'searching'); $('stage').textContent = writing ? 'Writing the answer' : 'Searching the filings';
    } else if (ev === 'retrieved') {
      current.ctx = d.context;
      mark('retrieval-done', { search: d.search, context: d.context.map((c) => [c.chunk_id, c.score]) });
    } else if (ev === 'answer_delta') {    // as the model writes it; reset: the reply broke off and starts again
      $('answer').textContent = (d.reset ? '' : $('answer').textContent) + d.text;
      if (d.text) mark('first-text');
    } else if (ev === 'answer') finish(d);
    else if (ev === 'error') failed(d.error);              // D70
    else if (ev === 'done') $('stage').textContent = '';
  }

  function failed(message) {
    if (mode === 'answer') return;         // the answer is complete: the stream broke after it
    setState('error'); $('answer').textContent = ''; $('stage').textContent = '';
    $('err').textContent = sentence(message); $('failure').hidden = false;
    $('say').textContent = `No answer this time. ${sentence(message)}`;
  }

  // The text is complete and its citations are checked: it takes its final size, its sources are
  // listed, the closest pages square up, and the cited page settles before its box is drawn.
  function finish(d) {
    mode = 'answer'; finished = d; $('stage').textContent = '';
    settleAnswer(d.answer);
    setState(d.is_refusal ? 'refused' : 'answered');
    $('refusednote').hidden = !d.is_refusal;
    current.elements = d.cited_elements;
    for (const el of d.cited_elements) {
      const li = make('li'), b = make('button', 'cite'), text = make('span', '', placeOf(el.doc_id, el.page));
      b.type = 'button'; b.dataset.element = el.element_id; b.title = el.text_preview;
      if (el.type === 'table' || el.type === 'figure') text.append(make('small', '', ` (${el.type})`));
      b.append(text); b.insertAdjacentHTML('beforeend', ARROW); b.onclick = () => showElement(el, true); li.append(b); $('cites').append(li);
    }
    for (const u of d.ungrounded_citations) {
      const li = make('li', 'uncited'); li.textContent = `The answer also names a source that was not in the passages it was given: ${sentence(sourceOf(u))}`;
      $('cites').append(li);
    }
    renderDetails(d);
    const { latency_ms, retrieve_ms, search, search_ms, generate_ms, model } = d;
    mark('answer-shown', { latency_ms, retrieve_ms, search, search_ms, generate_ms, model });
    compare();
    if (d.cited_elements.length) showElement(d.cited_elements[0], false);
    else { markCards(); if (!onShow() && !viewBusy) showEmpty('The answer cites no page.'); }
    const from = [...new Set(d.cited_elements.map((el) => placeOf(el.doc_id, el.page)))];
    $('say').textContent = `Answer: ${d.answer.trim()}${/[.!?]$/.test(d.answer.trim()) ? '' : '.'} ${from.length ? `Source: ${from.join('; ')}.` : 'No source is cited.'}`
      + (d.ungrounded_citations.length ? ' The answer also names a source that was not in the passages it was given.' : '');
  }

  // The streamed text has one size; the final one depends on its length. Only a transform moves.
  function settleAnswer(text) {
    const a = $('answer'), was = parseFloat(getComputedStyle(a).fontSize);
    a.textContent = text;
    a.dataset.size = text.length <= 18 ? 'figure' : text.length <= 60 ? 'phrase' : text.length <= 200 ? 'line' : 'text';
    const now = parseFloat(getComputedStyle(a).fontSize);
    if (!calm.matches && now > was) a.animate([{ transform: `scale(${was / now})` }, { transform: 'none' }], { duration: 300, easing: EASE });
  }

  function renderDetails(d) {
    const m = d.model || {}, p = previewCache.get(asked), ids = (list) => (list.length ? `: ${list.join(', ')}` : '');
    const rows = [
      ['Time', `${took(d.latency_ms)} from the request to the answer`],
      ['Search', searchTime(d)],
      ...(p ? [['Preview', `${took(p.latency_ms)}, search only`]] : []),
      ['Model', `${took(d.generate_ms)}${m.first_token_ms != null ? `, first words after ${took(m.first_token_ms)}${startedCold(m)}` : ''}${m.output_tokens ? `, ${m.output_tokens} tokens written` : ''}${m.cached ? ', from the cache' : ''}`],
      ['Cost', `$${d.cost_usd.toFixed(4)}`],
      ['Sources', `${d.cited_elements.length} cited${ids(d.cited_elements.map((el) => el.element_id))}; ${d.ungrounded_citations.length} ungrounded${ids(d.ungrounded_citations)}`],
      ['Run', d.run_hash],
    ];
    for (const [k, v] of rows) { const row = make('div'); row.append(make('dt', '', k), ' ', make('dd', '', v), ' '); $('meta').append(row); }
    for (const c of (current.ctx || [])) {
      const li = make('li', c.element_ids.some((e) => d.citations.includes(e)) ? 'cited' : '');
      li.append(make('b', '', `${nameOf(c.doc_id)} ${yearOf(c.doc_id)}, p. ${c.pages.join(', ')} (${c.kind}, score ${c.score.toFixed(3)})`), make('p', '', c.text_preview));
      $('ctx').append(li);
    }
    $('details').hidden = false;
  }

  // the part of the wait for the first words that was not the provider's, when it is worth telling
  function startedCold(m) {
    return m.provider_ms != null && m.client_ms + m.connect_ms >= 100
      ? ` (${took(m.client_ms)} loading the client, ${took(m.connect_ms)} connecting, ${took(m.provider_ms)} the provider)` : '';
  }

  // what the answer waited for, and what had been done before the question was asked
  function searchTime(d) {
    if (d.search === 'ready') return `${took(d.search_ms)}, done while typing`;
    if (d.search === 'joined') return `${took(d.retrieve_ms)} waited of ${took(d.search_ms)}, begun while typing`;
    return took(d.retrieve_ms);
  }

  // the answer's page against the best match of the question's own preview
  function compare() {
    const p = previewCache.get(asked), best = p && p.pages[0], el = current.elements[0];
    if (!el) {
      note(`The answer cites no page.${best ? ` ${placeOf(best.doc_id, best.page)}, is only the search preview’s best match.` : ''}`);
    } else if (best) {
      note(best.doc_id === el.doc_id && best.page === el.page
        ? `${placeOf(el.doc_id, el.page)}, is also the search preview’s best match.`
        : `The search preview’s best match was a different page: ${placeOf(best.doc_id, best.page)}.${reranks ? ' The full search reranks the candidates before the answer is written.' : ''}`);
    }
  }
  function note(text) { $('viewnote').textContent = text; $('viewnote').hidden = false; }

  function showElement(el, chosen) {
    current.active = el.element_id;
    for (const b of $('cites').querySelectorAll('.cite')) b.setAttribute('aria-current', String(b.dataset.element === el.element_id));
    const boxes = current.elements.filter((e) => e.doc_id === el.doc_id && e.page === el.page).map((e) => ({
      bbox: e.bbox, cls: e.element_id === current.active ? 'cited active' : 'cited',
      label: e.element_id === current.active ? LABEL_CITED : '', draw: true,
    }));
    showPage(el.doc_id, el.page, boxes, 'cited page', chosen);
  }
  function reach(v) {                      // in one column the window scrolls to what was chosen
    if (desk.matches) return;
    const box = v.querySelector('.box.active, .box.preview'), behavior = calm.matches ? 'auto' : 'smooth';
    if (folded || !box) wrap.scrollIntoView({ block: 'nearest', behavior });
    else box.scrollIntoView({ block: box.offsetHeight > window.innerHeight * .7 ? 'start' : 'center', behavior });
  }

  function clearBoxes() {
    const cur = onShow();
    if (cur) { cur.dataset.look = '[]'; drawBoxes(cur, []); }
    const what = $('pagetitle').querySelector('span'); if (what) what.remove();
    markCards();
  }

  // ---- the page viewer: turns to a new page, or redraws the boxes on the same one ----
  // The page on show stays until the new one's image is ready, then the new one settles over it.
  // aria-busy is true from the request for a page until it lies flat (docrag.demo_shot.PAGE_JS).
  let viewSeq = 0, viewShown = 0, viewBusy = 0, scrollSeq = 0, zoomAt = ZOOMS.indexOf(1);
  let pageOn = '';                         // the key of the page on show
  const wrap = $('viewerwrap');
  const onShow = () => wrap.querySelector('.viewer:not(.under)');
  const busy = (n) => { viewBusy += n; wrap.setAttribute('aria-busy', String(viewBusy > 0)); };

  function titled(docId, page, what) {
    const d = docs.get(docId); pageOn = `${docId}:${page}`; markCards();
    $('pagetitle').replaceChildren(placeOf(docId, page) + (d ? `\u00a0of\u00a0${d.n_pages}` : ''), ' ', make('span', what === 'cited page' ? 'is-cited' : '', what));
  }

  function showEmpty(text) {
    viewShown = ++viewSeq; wrap.replaceChildren(make('p', 'empty', text)); $('pagetitle').textContent = 'Filing page';
    pageOn = ''; markCards();
  }

  function showPage(docId, page, boxes, what, chosen = false) {
    const key = `${docId}:${page}`, seq = ++viewSeq, look = JSON.stringify(boxes), cited = boxes.some((b) => b.draw);
    const redrawn = () => {                // true if this page is already the one on show
      const cur = onShow();
      if (!cur || cur.dataset.key !== key) return false;
      viewShown = seq; titled(docId, page, what);
      if (cur.dataset.look === look && !cited) { if (chosen) reach(cur); return true; }    // nothing new
      cur.dataset.look = look; glide(boxAt(cur, boxes)); drawBoxes(cur, boxes, MOVE_MS);
      if (chosen) reach(cur);
      return true;
    };
    if (redrawn()) return;
    const v = make('div', 'viewer'); v.dataset.key = key; v.dataset.look = look;
    const img = make('img'); img.alt = `Page ${page} of ${nameOf(docId)}'s fiscal ${yearOf(docId)} filing`;
    img.src = `/docs/${encodeURIComponent(docId)}/page/${page}.png`;
    v.append(img);
    busy(1);
    img.decode().catch(() => { v.classList.add('missing'); v.replaceChildren(make('p', '', 'The image of this page is not available.')); }).then(() => {
      // a newer page is on show, or an earlier update has turned to this one meanwhile
      if (seq < viewShown || redrawn()) { busy(-1); return; }
      viewShown = seq; titled(docId, page, what);
      const old = onShow(), left = wrap.scrollLeft, top = wrap.scrollTop, at = old && [old.offsetLeft, old.offsetTop, old.offsetWidth];
      if (old) old.getAnimations().forEach((a) => a.finish());
      wrap.querySelectorAll('.empty, .viewer.under').forEach((n) => n.remove());
      if (old && calm.matches) old.remove();
      else if (old) { drawBoxes(old, []); old.classList.add('under'); }
      wrap.append(v);
      const to = boxAt(v, boxes);
      scrollSeq++; wrap.scrollTop = to.top; wrap.scrollLeft = to.left;
      if (calm.matches) { drawBoxes(v, boxes); if (chosen) reach(v); busy(-1); return; }
      // the old page lies under the new one, where it was on screen
      if (old) old.style.cssText = `left:${at[0] + wrap.scrollLeft - left}px;top:${at[1] + wrap.scrollTop - top}px;width:${at[2]}px`;
      const frames = cited
        ? [{ transform: 'translateY(26px) rotate(.9deg)', opacity: 0 }, { opacity: 1, offset: .45 }, { transform: 'none', opacity: 1 }]
        : [{ transform: 'translateY(10px)', opacity: 0 }, { transform: 'none', opacity: 1 }];
      const ms = cited ? SETTLE_MS : MOVE_MS;
      drawBoxes(v, boxes, ms * .8); if (chosen) reach(v);
      // what the new page does not cover of the old one fades, once the new one is there
      if (old && cited) old.animate([{ opacity: 1 }, { opacity: 1, offset: .45 }, { opacity: 0 }], { duration: ms, fill: 'forwards' });
      v.animate(frames, { duration: ms, easing: EASE }).finished.catch(() => {}).then(() => { if (old) old.remove(); busy(-1); });
    });
  }

  // The preview's dashed box fades in with its page. The answer's is drawn edge by edge, like a
  // pencil going round the table, then its label appears.
  function drawBoxes(v, boxes, after = 0) {
    v.querySelectorAll('.box').forEach((n) => n.remove());
    if (v.classList.contains('missing')) return;           // no page, nothing to mark on it
    const mine = askSeq, drawn = () => { if (mine === askSeq) mark('box-drawn'); };
    for (const bx of boxes) {
      const b = bx.bbox, active = bx.cls.includes('active');
      const most = (b.r - b.l) * (b.b - b.t) > .4, whole = b.l < .02 && b.r > .98;
      const box = make('div', `box ${bx.cls}${b.r < .45 ? ' to-left' : ''}${whole ? ' whole' : ''}`);
      box.style.cssText = `left:${b.l * 100}%;top:${b.t * 100}%;width:${(b.r - b.l) * 100}%;height:${(b.b - b.t) * 100}%`;
      const label = bx.label ? make('span', 'box-label', bx.label) : null;
      if (bx.draw) {
        const tint = make('b'), edges = [0, 1, 2, 3].map(() => make('i'));
        box.append(...(most ? [] : [tint]), ...edges); if (label) box.append(label);
        v.append(box);
        if (calm.matches) { if (active) drawn(); continue; }
        // one line going round at one speed, so a long edge takes longer; a short one is still seen
        const [w, h] = [(b.r - b.l) * v.offsetWidth, (b.b - b.t) * v.offsetHeight];
        const least = [w, h, w, h].map((len) => Math.max(.1, len / (2 * (w + h)))), sum = least.reduce((x, y) => x + y);
        let at = after;
        const moves = edges.map((e, i) => {
          const axis = i % 2 ? 'scaleY' : 'scaleX', duration = DRAW_MS * least[i] / sum;
          const a = e.animate([{ transform: `${axis}(0)` }, { transform: 'none' }], { duration, delay: at, easing: i === 3 ? 'ease-out' : 'linear', fill: 'backwards' });
          at += duration;
          return a;
        });
        const end = { duration: LABEL_MS, delay: at, fill: 'backwards' };
        if (!most) moves.push(tint.animate([{ opacity: 0 }, { opacity: .08 }], end));
        if (label) {
          const a = label.animate([{ opacity: 0 }, { opacity: 1 }], end);
          a.finished.then(() => { if (active) drawn(); }, () => {});
          moves.push(a);
        }
        if (!desk.matches) whenSeen(box, moves);
      } else {
        if (label) box.append(label);
        v.append(box);
      }
    }
  }

  // in one column the box may lie below the screen: it is drawn when it comes into view
  function whenSeen(box, moves) {
    for (const m of moves) m.pause();
    const watch = new IntersectionObserver((seen) => {
      if (!seen.some((e) => e.isIntersecting)) return;
      watch.disconnect(); for (const m of moves) m.play();
    }, { rootMargin: '-10% 0px' });
    watch.observe(box);
  }

  // the scroll position that shows the box (the cited one first), as far as this page can scroll
  function boxAt(v, boxes) {
    const bx = boxes.find((b) => b.cls.includes('active')) || boxes[0];
    if (!bx || v.classList.contains('missing')) return { top: 0, left: 0 };
    const b = bx.bbox, high = (b.b - b.t) * v.offsetHeight;
    const above = Math.max(desk.matches ? 64 : 40, (wrap.clientHeight - high) * .32);          // room over it, for its label
    const most = v.offsetTop + v.offsetHeight + parseFloat(getComputedStyle(wrap).paddingBottom) - wrap.clientHeight;
    const fits = v.offsetTop + b.b * v.offsetHeight + 40 <= wrap.clientHeight;          // then the page's top edge stays
    const wide = (b.r - b.l) * v.offsetWidth > wrap.clientWidth - 48;    // zoomed in: to its right end, where the label is
    return {                               // no further than this page goes: a taller one may still lie under it
      top: fits ? 0 : Math.max(0, Math.min(most, v.offsetTop + b.t * v.offsetHeight - above)),
      left: Math.max(0, wide ? v.offsetLeft + b.r * v.offsetWidth + 24 - wrap.clientWidth : v.offsetLeft + (b.l + b.r) / 2 * v.offsetWidth - wrap.clientWidth / 2),
    };
  }

  function aim() {                         // at once, after the frame or the page changed its size
    const v = onShow(); if (!v) return;
    const to = boxAt(v, JSON.parse(v.dataset.look));
    scrollSeq++; wrap.scrollTop = to.top; wrap.scrollLeft = to.left;
  }

  function glide(to) {                     // on the same page: scroll there in MOVE_MS
    const seq = ++scrollSeq, from = { top: wrap.scrollTop, left: wrap.scrollLeft }, t0 = performance.now();
    if (calm.matches || (Math.abs(to.top - from.top) < 2 && Math.abs(to.left - from.left) < 2)) { wrap.scrollTop = to.top; wrap.scrollLeft = to.left; return; }
    const step = () => {
      if (seq !== scrollSeq) return;
      const x = Math.min(1, (performance.now() - t0) / MOVE_MS), e = 1 - (1 - x) ** 3;
      wrap.scrollTop = from.top + (to.top - from.top) * e; wrap.scrollLeft = from.left + (to.left - from.left) * e;
      if (x < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  }

  // ---- one column: the page comes right after the answer, cut to the part with the box ----
  // The rest of it unfolds around the box, which stays where it is on the screen. On a desk the
  // whole page is always there, and the frame round it scrolls.
  let folded = true, unfoldedAt = -Infinity;
  function fold(on) {
    if (on === folded) return;
    if (on && !desk.matches) zoomTo(HUNDRED);
    const v = onShow(), still = v && (v.querySelector('.box.active, .box') || v), y = still && still.getBoundingClientRect().top;
    folded = on; if (!on) unfoldedAt = performance.now();
    $('stagewrap').classList.toggle('unfolded', !on);
    $('unfold').textContent = on ? 'Show the whole page' : 'Show less of the page'; $('unfold').setAttribute('aria-expanded', String(!on));
    if (!v || desk.matches) return;
    aim(); window.scrollBy(0, still.getBoundingClientRect().top - y);
  }
  $('unfold').onclick = () => { fold(!folded); if (folded) $('stagewrap').scrollIntoView({ block: 'nearest' }); };
  wrap.addEventListener('click', () => { if (folded && !desk.matches && onShow()) fold(false); });

  // question, answer, page, strip, details in one column; on a desk they stand side by side. The
  // order in the document is the order on the screen, for the keyboard and for screen readers.
  function arrange() {
    const had = document.activeElement;
    if (desk.matches) $('left').after($('previewwrap'), $('stagewrap'));
    else { $('reply').after($('stagewrap')); $('viewnote').after($('previewwrap')); }
    if (had !== document.activeElement) had.focus({ preventScroll: true });
  }

  // ---- zoom: buttons, + - 0 with the page in focus, Ctrl and the wheel, a double click ----
  // (x, y), a point of the viewer, stays where it is; the middle of the view if none is given
  function zoomTo(i, x = wrap.clientWidth / 2, y = Math.min(wrap.clientHeight, window.innerHeight) / 2) {
    const next = Math.max(0, Math.min(ZOOMS.length - 1, i)), v = onShow();
    if (next === zoomAt) return;
    if (!desk.matches) fold(false);        // there is no zooming into a part that cannot be moved
    const was = v && { w: v.offsetWidth, l: v.offsetLeft, t: v.offsetTop };
    zoomAt = next; scrollSeq++;
    wrap.style.setProperty('--zoom', ZOOMS[zoomAt]);
    const percent = `${ZOOMS[zoomAt] * 100}%`;
    $('zoomreset').textContent = percent; $('zoomreset').setAttribute('aria-label', `Page zoom ${percent}, reset`);
    if (next === 0 || next === ZOOMS.length - 1) {         // the button that got there goes: keep the focus near
      if (document.activeElement === $(next ? 'zoomin' : 'zoomout')) $('zoomreset').focus();
    }
    $('zoomout').disabled = zoomAt === 0; $('zoomin').disabled = zoomAt === ZOOMS.length - 1;
    if (!v) return;
    const k = v.offsetWidth / was.w;
    wrap.scrollLeft = (wrap.scrollLeft + x - was.l) * k + v.offsetLeft - x;
    wrap.scrollTop = (wrap.scrollTop + y - was.t) * k + v.offsetTop - y;
  }
  const HUNDRED = zoomAt;
  $('zoomin').onclick = () => zoomTo(zoomAt + 1);
  $('zoomout').onclick = () => zoomTo(zoomAt - 1);
  $('zoomreset').onclick = () => zoomTo(HUNDRED);
  wrap.addEventListener('keydown', (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.key === '+' || e.key === '=') zoomTo(zoomAt + 1);
    else if (e.key === '-') zoomTo(zoomAt - 1);
    else if (e.key === '0') zoomTo(HUNDRED);
    else return;
    e.preventDefault();
  });
  const inWrap = (e) => { const r = wrap.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
  wrap.addEventListener('dblclick', (e) => performance.now() - unfoldedAt > 600 && zoomTo(zoomAt === HUNDRED ? ZOOMS.indexOf(2) : HUNDRED, ...inWrap(e)));
  let turned = 0;
  wrap.addEventListener('wheel', (e) => {
    if (!e.ctrlKey) return;                // a pinch on a trackpad arrives as this, too
    e.preventDefault(); turned += e.deltaY;
    if (Math.abs(turned) >= 40) { zoomTo(zoomAt - Math.sign(turned), ...inWrap(e)); turned = 0; }
  }, { passive: false });

  // between one column and the desk, a turned tablet for example, the page's scroll position is lost
  desk.addEventListener('change', () => {
    if (!desk.matches && zoomAt !== HUNDRED) fold(false);
    arrange(); fit(); aim();
  });
  window.addEventListener('resize', () => { if (folded && !desk.matches) aim(); });      // a turned phone

  layPile(); arrange(); fit(); $('q').focus({ preventScroll: true });
  refreshStatus();
})();

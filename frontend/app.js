'use strict';

// API base URL — set window.API_BASE in config.js to point at your backend.
// Locally this is empty (same origin). In production set it to your Render URL.
const API = (typeof window !== 'undefined' && window.API_BASE) ? window.API_BASE.replace(/\/$/, '') : '';

// ── DOM refs ──────────────────────────────────────────────────────────────────
const $ = id => document.getElementById(id);

const dropZone        = $('dropZone');
const fileInput       = $('fileInput');
const browseLink      = $('browseLink');
const fileList        = $('fileList');
const stateIdle       = $('stateIdle');
const stateDrag       = $('stateDrag');
const stateProcessing = $('stateProcessing');
const stateDone       = $('stateDone');
const processingTitle = $('processingTitle');
const processingSub   = $('processingSub');
const doneTitle       = $('doneTitle');
const doneSub         = $('doneSub');
const indexStats      = $('indexStats');
const statTotal       = $('statTotal');
const statText        = $('statText');
const statImg         = $('statImg');
const statSrcPill     = $('statSrcPill');
const statSrc         = $('statSrc');
const statusBadge     = $('statusBadge');
const statusText      = $('statusText');
const resetBtn        = $('resetBtn');
const searchBox       = $('searchBox');
const searchInput     = $('searchInput');
const searchBtn       = $('searchBtn');
const searchHint      = $('searchHint');
const topK            = $('topK');
const resultsSection  = $('resultsSection');
const resultsGrid     = $('resultsGrid');
const noResults       = $('noResults');
const noResultsHint   = $('noResultsHint');
const resultsQueryBadge = $('resultsQueryBadge');
const resultsCount    = $('resultsCount');
const toastContainer  = $('toastContainer');
const lightbox        = $('lightbox');
const lightboxBackdrop= $('lightboxBackdrop');
const lightboxImg     = $('lightboxImg');
const lightboxCaption = $('lightboxCaption');
const lightboxClose   = $('lightboxClose');
const lightboxMeta    = $('lightboxMeta');

const textModal        = $('textModal');
const textModalBackdrop= $('textModalBackdrop');
const textModalClose   = $('textModalClose');
const textModalTitle   = $('textModalTitle');
const textModalContent = $('textModalContent');
const textModalMeta    = $('textModalMeta');
const textModalCopy    = $('textModalCopy');

// ── State ─────────────────────────────────────────────────────────────────────
let allResults      = [];
let activeFilter    = 'all';
let currentPrecision = 'fp16';

// Per-precision last-indexed metadata — so switching back restores the label.
// { fp16: { title, sub } | null, int8: ..., int4: ... }
const _precisionUploadMeta = { fp16: null, int8: null, int4: null };

// ── Upload zone state machine ─────────────────────────────────────────────────
const DZ_STATES = { idle: stateIdle, drag: stateDrag, processing: stateProcessing, done: stateDone };

function showDZState(name) {
  Object.entries(DZ_STATES).forEach(([k, el]) => {
    el.hidden = k !== name;
  });
}

// ── Precision selector ────────────────────────────────────────────────────────
const picDetail = $('picDetail');
const picStatus = $('picStatus');

const PRECISION_INFO = {
  fp16: { text: 261, vision: 179, total: 440, label: 'Highest quality' },
  int8: { text: 131, vision:  92, total: 223, label: 'Balanced'        },
  int4: { text: 106, vision:  59, total: 165, label: 'Fastest / smallest' },
};

function updatePrecisionCard(precision, sessionStatus) {
  const info = PRECISION_INFO[precision] || {};
  picDetail.textContent = `Text ${info.text} MB + Vision ${info.vision} MB = ${info.total} MB  ·  ${info.label}`;

  const st = sessionStatus?.[precision];
  if (!st) { picStatus.textContent = ''; return; }

  const textLoaded   = st.text;
  const visionLoaded = st.vision;
  const both = textLoaded && visionLoaded;
  const none = !textLoaded && !visionLoaded;

  if (both) {
    picStatus.textContent = '✓ Both loaded';
    picStatus.className   = 'pic-status loaded';
  } else if (none) {
    picStatus.textContent = 'Not yet loaded';
    picStatus.className   = 'pic-status unloaded';
  } else {
    const which = textLoaded ? 'Text loaded' : 'Vision loaded';
    picStatus.textContent = `⚠ ${which} only`;
    picStatus.className   = 'pic-status partial';
  }
}

document.querySelectorAll('.precision-pill').forEach(pill => {
  pill.addEventListener('click', async () => {
    const prev = currentPrecision;
    currentPrecision = pill.dataset.precision;

    document.querySelectorAll('.precision-pill').forEach(p =>
      p.classList.toggle('active', p.dataset.precision === currentPrecision)
    );

    // Fetch fresh data for both endpoints in parallel
    const [health, prec] = await Promise.all([fetchHealth(), fetchPrecisions()]);

    updatePrecisionCard(currentPrecision, prec?.sessions);
    updatePrecisionDataDots(prec);
    if (health) updateStats(health);

    // Sync the drop zone + search state to the newly selected store
    const st = health?.stores?.[currentPrecision];
    syncDropZoneToStore(currentPrecision, st);

    // Clear stale results — they belong to the old precision's index
    if (prev !== currentPrecision) {
      allResults = [];
      resultsSection.hidden = true;
      resultsGrid.innerHTML = '';
    }
  });
});

/**
 * Update the drop zone and search enabled/disabled state to match
 * the currently active precision store.
 *
 * - Store is empty  → idle state, "Upload a PDF for [precision]"
 * - Store has data  → done state, restore last-upload label or show summary
 */
function syncDropZoneToStore(precision, storeStats) {
  const total = storeStats?.vectors_total ?? 0;

  if (total === 0) {
    // This precision store is empty — go back to idle
    showDZState('idle');
    setSearchEnabled(false);
    indexStats.hidden  = true;
    statSrcPill.hidden = true;
    searchHint.textContent = `Upload a PDF to index it with ${precision.toUpperCase()} precision.`;
  } else {
    // Restore done state for this precision
    const meta = _precisionUploadMeta[precision];
    if (meta) {
      doneTitle.textContent = meta.title;
      doneSub.textContent   = meta.sub;
    } else {
      // No record (e.g. data was already there on page load)
      const srcs = storeStats.sources?.slice(0, 2).map(s => trunc(s, 26)).join(', ') || '';
      doneTitle.textContent = srcs || `${precision.toUpperCase()} index`;
      doneSub.textContent   = `[${precision}] ${storeStats.text_count} chunks · ${storeStats.image_count} images · ${total} vectors`;
    }
    showDZState('done');
    setSearchEnabled(true);
  }
}

function updatePrecisionDataDots(prec) {
  if (!prec) return;
  document.querySelectorAll('.precision-pill').forEach(pill => {
    const p = pill.dataset.precision;
    const total = prec?.indexed?.[p] ?? 0;
    pill.classList.toggle('has-data', total > 0);
  });
}

async function fetchPrecisions() {
  try {
    const res  = await fetch(`${API}/precisions`);
    if (!res.ok) return null;
    return await res.json();
  } catch { return null; }
}

// ── Drag & drop ───────────────────────────────────────────────────────────────
dropZone.addEventListener('click', e => {
  if (e.target === browseLink || e.target.closest('#stateIdle') || e.target.closest('#stateDone')) {
    if (stateProcessing.hidden !== false) fileInput.click();
  }
});
dropZone.addEventListener('keydown', e => {
  if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fileInput.click(); }
});
browseLink.addEventListener('click', e => { e.stopPropagation(); fileInput.click(); });

dropZone.addEventListener('dragenter', e => {
  e.preventDefault();
  dropZone.classList.add('drag-over');
  showDZState('drag');
});
dropZone.addEventListener('dragover', e => e.preventDefault());
dropZone.addEventListener('dragleave', e => {
  if (!dropZone.contains(e.relatedTarget)) {
    dropZone.classList.remove('drag-over');
    // Restore whichever state is correct for the active precision
    showDZState(_precisionUploadMeta[currentPrecision] ? 'done' : 'idle');
  }
});
dropZone.addEventListener('drop', e => {
  e.preventDefault();
  dropZone.classList.remove('drag-over');
  const dropped = Array.from(e.dataTransfer.files);
  if (dropped.length) handleFiles(dropped);
});

fileInput.addEventListener('change', () => {
  const selected = Array.from(fileInput.files);
  if (selected.length) handleFiles(selected);
  fileInput.value = '';
});

// ── Helpers ───────────────────────────────────────────────────────────────────
const PDF_EXT   = /\.pdf$/i;
const IMAGE_EXT = /\.(jpe?g|png|webp|bmp|gif|tiff?)$/i;

function fileIcon(name) {
  if (PDF_EXT.test(name)) {
    return `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14 2H6a2 2 0 0 0-2 2v16h16V8z"/><polyline points="14 2 14 8 20 8"/></svg>`;
  }
  return `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/><polyline points="21 15 16 10 5 21"/></svg>`;
}

function showFilePreview(files) {
  fileList.innerHTML = '';
  files.forEach(f => {
    const el = document.createElement('div');
    el.className = 'file-list-item';
    const typeLabel = PDF_EXT.test(f.name) ? 'pdf' : 'image';
    el.innerHTML = `
      <span class="file-type-badge ftype-${typeLabel}">${fileIcon(f.name)} ${typeLabel.toUpperCase()}</span>
      <span class="file-item-name">${trunc(f.name, 40)}</span>
      <span class="file-item-size">${(f.size / 1024 / 1024).toFixed(1)} MB</span>`;
    fileList.appendChild(el);
  });
  fileList.hidden = false;
}

// ── Upload ────────────────────────────────────────────────────────────────────
async function handleFiles(files) {
  // Validate types
  const invalid = files.filter(f => !PDF_EXT.test(f.name) && !IMAGE_EXT.test(f.name));
  if (invalid.length) {
    toast('Invalid files', `Unsupported: ${invalid.map(f => f.name).join(', ')}`, 'error');
    return;
  }

  showFilePreview(files);
  showDZState('processing');

  const names = files.length === 1
    ? `"${trunc(files[0].name, 28)}"`
    : `${files.length} files`;
  processingTitle.textContent = `Processing ${names}…`;
  processingSub.textContent   = 'Embedding and indexing — this may take a moment…';

  const fd = new FormData();
  files.forEach(f => fd.append('files', f));

  try {
    const res  = await fetch(`${API}/upload?precision=${currentPrecision}`, { method: 'POST', body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Upload failed');

    // Build summary label
    const fileCount = data.files?.length ?? files.length;
    const title = fileCount === 1
      ? `"${trunc(data.files[0].filename, 30)}"`
      : `${fileCount} files indexed`;
    const sub = `[${data.precision}] ${data.total_chunks} chunks · ${data.total_images} images · ${data.total_vectors} vectors`;

    doneTitle.textContent = title;
    doneSub.textContent   = sub;

    _precisionUploadMeta[data.precision] = { title, sub };

    fileList.hidden = true;
    showDZState('done');
    setSearchEnabled(true);

    const health = await fetchHealth();
    if (health) { updateStats(health); }

    const prec = await fetchPrecisions();
    updatePrecisionDataDots(prec);
    updatePrecisionCard(currentPrecision, prec?.sessions);

    toast('Indexed!', `[${data.precision}] ${data.total_chunks} text chunks and ${data.total_images} images added.`, 'success');

  } catch (err) {
    fileList.hidden = true;
    showDZState('idle');
    toast('Upload failed', err.message || 'Unknown error.', 'error');
  }
}

// ── Health ────────────────────────────────────────────────────────────────────
async function fetchHealth() {
  try {
    const res  = await fetch(`${API}/health`);
    if (!res.ok) throw new Error(res.statusText);
    const data = await res.json();
    applyHealth(data);
    return data;
  } catch {
    setStatus('error', 'Backend unavailable');
    return null;
  }
}

function applyHealth(data) {
  const allStores  = data.stores || {};
  const grandTotal = Object.values(allStores).reduce((s, st) => s + (st.vectors_total || 0), 0);

  if (data.models_loaded) {
    setStatus('ready', `${grandTotal} vectors indexed`);
    const activeTotal = allStores[currentPrecision]?.vectors_total ?? 0;
    setSearchEnabled(activeTotal > 0);
    updateStats(data);
  } else {
    setStatus('loading', 'Loading models…');
    setSearchEnabled(false);
  }
}

function setStatus(type, msg) {
  statusBadge.className = `status-badge status-${type}`;
  statusText.textContent = msg;
}

function updateStats(data) {
  // Show stats for the currently selected precision store
  const st = data.stores?.[currentPrecision] ?? { vectors_total: 0, text_count: 0, image_count: 0, sources: [] };
  statTotal.textContent = st.vectors_total;
  statText.textContent  = st.text_count;
  statImg.textContent   = st.image_count;

  if (st.vectors_total > 0) {
    indexStats.hidden = false;
    if (st.sources && st.sources.length) {
      statSrc.textContent = st.sources.slice(0,2).map(s => trunc(s,26)).join(', ')
        + (st.sources.length > 2 ? ` +${st.sources.length-2}` : '');
      statSrcPill.hidden = false;
    }
  } else {
    indexStats.hidden = true;
    statSrcPill.hidden = true;
  }
}

function setSearchEnabled(on) {
  searchInput.disabled = !on;
  searchBtn.disabled   = !on;
  searchHint.textContent = on
    ? 'Enter keywords, a question, or describe what you\'re looking for.'
    : 'Upload a PDF to begin searching.';
}

// ── Search ────────────────────────────────────────────────────────────────────
searchBtn.addEventListener('click', doSearch);
searchInput.addEventListener('keydown', e => { if (e.key === 'Enter') doSearch(); });

async function doSearch() {
  const q = searchInput.value.trim();
  if (!q) { searchInput.focus(); return; }

  searchBtn.disabled = true;
  searchBtn.innerHTML = `<div class="spinner" style="width:15px;height:15px;border-width:2.5px;"></div> Searching…`;

  try {
    const k   = parseInt(topK.value, 10);
    const res  = await fetch(`${API}/search?${new URLSearchParams({ q, k, precision: currentPrecision })}`);
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Search failed');

    allResults   = data.results;
    activeFilter = 'all';
    setActiveFilter('all');

    resultsQueryBadge.textContent = `"${q}" · ${(data.precision || currentPrecision).toUpperCase()}`;
    resultsSection.hidden = false;
    resultsSection.scrollIntoView({ behavior: 'smooth', block: 'nearest' });

    renderResults(allResults, q.toLowerCase());

  } catch (err) {
    toast('Search error', err.message, 'error');
  } finally {
    searchBtn.disabled = false;
    searchBtn.innerHTML = `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg> Search`;
  }
}

// ── Render ────────────────────────────────────────────────────────────────────
function renderResults(results, query) {
  resultsGrid.innerHTML = '';
  const hasResults = results.length > 0;
  noResults.hidden = hasResults;
  resultsCount.textContent = hasResults
    ? `${results.length} result${results.length > 1 ? 's' : ''}`
    : '';

  if (!hasResults) {
    if (activeFilter !== 'all') {
      noResultsHint.textContent = 'Switch to "All" to see every result.';
    } else {
      noResultsHint.textContent = 'Try different keywords or upload more documents.';
    }
    return;
  }

  results.forEach((item, idx) => {
    const card = item.modality === 'text'
      ? buildTextCard(item, idx, query || '')
      : buildImageCard(item, idx);
    resultsGrid.appendChild(card);
  });
}

function buildTextCard(item, rank, query) {
  const card = el('div', 'result-card card-text');
  card.dataset.modality = 'text';

  const pct = zscorePct(item.score);
  const snippet = highlight(item.text || '', query);

  card.innerHTML = `
    <div class="card-header">
      <div class="card-badges">
        <span class="modality-badge badge-text">
          <svg width="8" height="8" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round"><path d="M14 2H6a2 2 0 0 0-2 2v16h16V8z"/></svg>
          TEXT
        </span>
        <span class="page-badge">p.&nbsp;${item.page}</span>
      </div>
      <div class="score-display">
        <div class="score-bar-track"><div class="score-bar-fill" style="width:${pct}%"></div></div>
        <span class="score-value" title="z-score (cross-modal normalised)">z=${item.score.toFixed(2)}</span>
        <span class="score-raw" title="Raw cosine similarity">cos=${item.raw_score.toFixed(3)}</span>
      </div>
    </div>
    <div class="card-body-text">
      <p class="text-snippet">${snippet}</p>
    </div>
    <div class="card-footer">
      <span class="source-label">
        <svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M14 2H6a2 2 0 0 0-2 2v16h16V8z"/></svg>
        ${esc(trunc(item.source, 28))}
      </span>
      <span class="rank-label">#${rank + 1}</span>
    </div>`;

  card.addEventListener('click', () => openTextModal(item));
  return card;
}

function buildImageCard(item, rank) {
  const card = el('div', 'result-card card-image');
  card.dataset.modality = 'image';

  const pct  = zscorePct(item.score);
  const dims = item.image_width ? `${item.image_width}×${item.image_height}` : '';

  card.innerHTML = `
    <div class="card-header">
      <div class="card-badges">
        <span class="modality-badge badge-image">
          <svg width="8" height="8" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round"><rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/><polyline points="21 15 16 10 5 21"/></svg>
          IMAGE
        </span>
        <span class="page-badge">p.&nbsp;${item.page}</span>
      </div>
      <div class="score-display">
        <div class="score-bar-track"><div class="score-bar-fill" style="width:${pct}%"></div></div>
        <span class="score-value" title="z-score (cross-modal normalised)">z=${item.score.toFixed(2)}</span>
        <span class="score-raw" title="Raw cosine similarity">cos=${item.raw_score.toFixed(3)}</span>
      </div>
    </div>
    <div class="card-body-image">
      <div class="img-container" id="imgc-${item.id}">
        <img src="${item.image_url}" alt="Image from page ${item.page}" loading="lazy"
             onerror="this.parentElement.style.opacity='.5'; this.alt='Image unavailable';" />
        <div class="img-overlay">
          <div class="img-zoom-icon">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#374151" stroke-width="2.2" stroke-linecap="round"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/><line x1="11" y1="8" x2="11" y2="14"/><line x1="8" y1="11" x2="14" y2="11"/></svg>
          </div>
        </div>
      </div>
      ${dims ? `<span class="img-dims">${dims} px</span>` : ''}
    </div>
    <div class="card-footer">
      <span class="source-label">
        <svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M14 2H6a2 2 0 0 0-2 2v16h16V8z"/></svg>
        ${esc(trunc(item.source, 28))}
      </span>
      <span class="rank-label">#${rank + 1}</span>
    </div>`;

  card.querySelector('.img-container').addEventListener('click', () => {
    openLightbox(item.image_url, `Page ${item.page} — ${item.source}`, {
      source: item.source, page: item.page, dims,
      score: `z=${item.score.toFixed(2)}  cos=${item.raw_score.toFixed(3)}`,
    });
  });

  return card;
}

// ── Filter ────────────────────────────────────────────────────────────────────
document.querySelectorAll('.filter-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    const f = btn.dataset.filter;
    setActiveFilter(f);
    const filtered = f === 'all' ? allResults : allResults.filter(r => r.modality === f);
    renderResults(filtered, searchInput.value.trim().toLowerCase());
  });
});

function setActiveFilter(f) {
  activeFilter = f;
  document.querySelectorAll('.filter-btn').forEach(b =>
    b.classList.toggle('active', b.dataset.filter === f)
  );
}

// ── Text reader modal ─────────────────────────────────────────────────────────
function openTextModal(item) {
  textModalTitle.textContent   = `${item.source} — Page ${item.page}`;
  textModalContent.textContent = item.text || '';
  textModalMeta.innerHTML = [
    `<span>📄 ${esc(trunc(item.source, 40))}</span>`,
    `<span>📖 Page ${item.page}</span>`,
    `<span>🎯 z=${item.score.toFixed(2)}  cos=${item.raw_score.toFixed(3)}</span>`,
    item.text ? `<span>📝 ${item.text.length} chars</span>` : '',
  ].filter(Boolean).join('');
  textModal.hidden = false;
  document.body.style.overflow = 'hidden';
  textModalClose.focus();
}

function closeTextModal() {
  textModal.hidden = true;
  document.body.style.overflow = '';
}

textModalClose.addEventListener('click', closeTextModal);
textModalBackdrop.addEventListener('click', closeTextModal);

textModalCopy.addEventListener('click', () => {
  const text = textModalContent.textContent;
  if (!text) return;
  navigator.clipboard.writeText(text).then(() => {
    const orig = textModalCopy.innerHTML;
    textModalCopy.innerHTML = `<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round"><polyline points="20 6 9 17 4 12"/></svg> Copied!`;
    textModalCopy.disabled = true;
    setTimeout(() => { textModalCopy.innerHTML = orig; textModalCopy.disabled = false; }, 1800);
  }).catch(() => toast('Copy failed', 'Could not access clipboard.', 'error'));
});

// ── Lightbox ──────────────────────────────────────────────────────────────────
function openLightbox(src, caption, meta) {
  lightboxImg.src = src;
  lightboxCaption.textContent = caption;
  lightboxMeta.innerHTML = [
    meta.source ? `<span>📄 ${esc(trunc(meta.source, 40))}</span>` : '',
    meta.page   ? `<span>📖 Page ${meta.page}</span>` : '',
    meta.dims   ? `<span>📐 ${meta.dims} px</span>` : '',
    meta.score  ? `<span>🎯 ${meta.score}</span>` : '',
  ].filter(Boolean).join('');
  lightbox.hidden = false;
  document.body.style.overflow = 'hidden';
  lightboxClose.focus();
}

function closeLightbox() {
  lightbox.hidden = true;
  lightboxImg.src = '';
  document.body.style.overflow = '';
}

lightboxClose.addEventListener('click', closeLightbox);
lightboxBackdrop.addEventListener('click', closeLightbox);
document.addEventListener('keydown', e => {
  if (e.key !== 'Escape') return;
  if (!lightbox.hidden)   { closeLightbox();   return; }
  if (!textModal.hidden)  { closeTextModal();  return; }
});

// ── Reset ─────────────────────────────────────────────────────────────────────
resetBtn.addEventListener('click', async () => {
  if (!confirm('Clear the entire index and all temporary files?')) return;
  try {
    const res  = await fetch(`${API}/reset`, { method: 'POST' });
    const data = await res.json();

    allResults = [];
    resultsGrid.innerHTML = '';
    resultsSection.hidden = true;
    indexStats.hidden     = true;
    statSrcPill.hidden    = true;
    setSearchEnabled(false);
    showDZState('idle');
    setStatus('ready', '0 vectors indexed');

    // Clear all per-precision upload records so drop zones all reset to idle
    Object.keys(_precisionUploadMeta).forEach(p => { _precisionUploadMeta[p] = null; });
    fileList.innerHTML = '';
    fileList.hidden    = true;
    searchHint.textContent = 'Upload a PDF to begin searching.';

    toast('Index cleared', data.message, 'info');
  } catch (err) {
    toast('Reset failed', err.message, 'error');
  }
});

// ── Toasts ────────────────────────────────────────────────────────────────────
const TOAST_ICONS = {
  success: `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#16a34a" stroke-width="2.5" stroke-linecap="round"><polyline points="20 6 9 17 4 12"/></svg>`,
  error:   `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#dc2626" stroke-width="2.5" stroke-linecap="round"><circle cx="12" cy="12" r="10"/><line x1="15" y1="9" x2="9" y2="15"/><line x1="9" y1="9" x2="15" y2="15"/></svg>`,
  info:    `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#2563eb" stroke-width="2.5" stroke-linecap="round"><circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>`,
  warning: `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#d97706" stroke-width="2.5" stroke-linecap="round"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/></svg>`,
};

function toast(title, message, type = 'info', ms = 4500) {
  const t = el('div', `toast toast-${type}`);
  t.innerHTML = `<span class="toast-icon">${TOAST_ICONS[type]||TOAST_ICONS.info}</span>
    <span class="toast-msg"><span class="toast-title">${esc(title)}</span>${esc(message)}</span>`;
  toastContainer.appendChild(t);
  const remove = () => {
    t.classList.add('toast-out');
    t.addEventListener('animationend', () => t.remove(), { once: true });
  };
  const timer = setTimeout(remove, ms);
  t.addEventListener('click', () => { clearTimeout(timer); remove(); });
}

// ── Utils ─────────────────────────────────────────────────────────────────────
function el(tag, cls)   { const e = document.createElement(tag); if (cls) e.className = cls; return e; }
function trunc(s, n=30) { return String(s).length <= n ? s : String(s).slice(0, n-1) + '…'; }
function clamp01(v)     { return Math.max(0, Math.min(1, v)); }
// Map a z-score to a 0–100% bar width: z=-2→0%, z=0→50%, z=+2→100%
function zscorePct(z)   { return Math.round(clamp01((z + 2) / 4) * 100); }
function esc(s)         { return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;'); }
function escRe(s)       { return s.replace(/[.*+?^${}()|[\]\\]/g,'\\$&'); }

function highlight(text, query) {
  const safe = esc(text);
  if (!query) return safe;
  const words = query.split(/\s+/).filter(w => w.length > 2).map(escRe);
  if (!words.length) return safe;
  return safe.replace(new RegExp(`(${words.join('|')})`, 'gi'), '<mark>$1</mark>');
}

// ── Boot ──────────────────────────────────────────────────────────────────────
(async function init() {
  setStatus('loading', 'Connecting…');
  const health = await fetchHealth();
  const prec   = await fetchPrecisions();

  // Initialise precision card for the default (fp16)
  updatePrecisionCard(currentPrecision, prec?.sessions);
  updatePrecisionDataDots(prec);

  if (health && !health.models_loaded) {
    toast('Loading models', 'ONNX sessions load on first use per precision — no startup delay.', 'info', 6000);
    const poll = setInterval(async () => {
      const h = await fetchHealth();
      if (h && h.models_loaded) {
        clearInterval(poll);
        toast('Engine ready', 'Tokenizer loaded. ONNX sessions will load on first upload.', 'success');
      }
    }, 3000);
  }
})();

/**
 * KernelForge v1 — Offline Benchmark Explorer controller.
 *
 * Security invariants:
 * - Zero innerHTML / outerHTML / eval / Function / remote requests.
 * - Normal mode refuses fixture=true documents. Explicit ?testmode=1 query
 *   enables visibly stamped TEST ONLY fixture inspection without preloading data.
 * - Invalid imports always clear stale metrics, charts, filters, and tables.
 */

import { importMeasurements, parseHardwareMetadata } from './importer.mjs';
import { formatNumber, renderCharts } from './charts.mjs';

const TEST_MODE = new URLSearchParams(window.location.search).get('testmode') === '1';

const state = {
  kind: 'idle_empty', // idle_empty | validation_error | loaded
  errorMessage: '',
  filename: null,
  format: null,
  analysis: null,
  hardware: null,
  hardwareError: '',
  activeView: 'runtime',
  filters: {
    backend: 'all',
    device: 'all',
    op: 'all',
    shape: 'all',
    scope: 'all',
    variant: 'all',
  },
};

function el(tag, className = '', text = null) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== null) node.textContent = String(text);
  return node;
}

const dom = {
  fixtureBanner: document.getElementById('fixture-mode-banner'),
  banners: document.getElementById('status-banners'),
  stateGrid: document.getElementById('state-grid'),
  dropzone: document.getElementById('dropzone'),
  fileInput: document.getElementById('benchmark-file'),
  hwInput: document.getElementById('hardware-file'),
  hwContainer: document.getElementById('hardware-meta-container'),
  pasteInput: document.getElementById('paste-input'),
  pasteFormat: document.getElementById('paste-format'),
  importPasteBtn: document.getElementById('import-paste-btn'),
  clearBtn: document.getElementById('clear-btn'),
  resultsSection: document.getElementById('results-section'),
  filterBackend: document.getElementById('filter-backend'),
  filterDevice: document.getElementById('filter-device'),
  filterOp: document.getElementById('filter-op'),
  filterShape: document.getElementById('filter-shape'),
  filterScope: document.getElementById('filter-scope'),
  filterVariant: document.getElementById('filter-variant'),
  resetFiltersBtn: document.getElementById('reset-filters-btn'),
  chartsContainer: document.getElementById('charts-container'),
  rawTableBody: document.getElementById('raw-table-body'),
  rawCount: document.getElementById('raw-count'),
  excludedSection: document.getElementById('excluded-section'),
  excludedSummary: document.getElementById('excluded-summary'),
  excludedTableBody: document.getElementById('excluded-table-body'),
  tabButtons: Array.from(document.querySelectorAll('[role="tab"]')),
};

function resetFilters() {
  state.filters = {
    backend: 'all',
    device: 'all',
    op: 'all',
    shape: 'all',
    scope: 'all',
    variant: 'all',
  };
}

function clearResultsState(kind, errorMessage = '') {
  state.kind = kind;
  state.errorMessage = errorMessage;
  state.filename = null;
  state.format = null;
  state.analysis = null;
  resetFilters();
  renderAll();
}

function handlePayload(rawText, { formatHint = 'auto', filename = '' } = {}) {
  try {
    const result = importMeasurements(rawText, {
      formatHint,
      filename,
      allowFixtures: TEST_MODE,
    });
    state.kind = 'loaded';
    state.errorMessage = '';
    state.filename = result.filename;
    state.format = result.format;
    state.analysis = result.analysis;
    resetFilters();
    renderAll();
  } catch (err) {
    // Always wipe stale views on invalid import.
    clearResultsState('validation_error', err instanceof Error ? err.message : String(err));
  }
}

function populateSelect(selectEl, values, currentValue, labelAll) {
  selectEl.replaceChildren();
  const allOpt = el('option', '', labelAll);
  allOpt.value = 'all';
  selectEl.appendChild(allOpt);
  for (const v of values) {
    const opt = el('option', '', v);
    opt.value = v;
    selectEl.appendChild(opt);
  }
  selectEl.value = values.includes(currentValue) ? currentValue : 'all';
  return selectEl.value;
}

function uniqueSorted(entries, getter) {
  return Array.from(new Set(entries.map(getter))).sort((a, b) => a.localeCompare(b));
}

function getFilteredEntries() {
  if (!state.analysis) return [];
  return state.analysis.eligible.filter((entry) => {
    const r = entry.row;
    if (state.filters.backend !== 'all' && r.backend !== state.filters.backend) return false;
    if (state.filters.device !== 'all' && r.device !== state.filters.device) return false;
    if (state.filters.op !== 'all' && r.op !== state.filters.op) return false;
    if (state.filters.shape !== 'all' && r.shape !== state.filters.shape) return false;
    if (state.filters.scope !== 'all' && r.scope !== state.filters.scope) return false;
    if (state.filters.variant !== 'all' && r.variant !== state.filters.variant) return false;
    return true;
  });
}

function renderBanner(typeClass, title, detail) {
  const b = el('div', `banner ${typeClass}`);
  const copy = el('div');
  copy.appendChild(el('strong', '', title));
  copy.appendChild(el('p', '', detail));
  b.appendChild(copy);
  return b;
}

function renderBanners() {
  dom.banners.replaceChildren();

  if (state.kind === 'idle_empty') {
    dom.banners.appendChild(
      renderBanner(
        'banner-info',
        'No measurement file loaded (empty state)',
        'Import a local KernelForge v1 benchmarks.json or benchmarks.csv file. Normal views never preload examples or synthetic data. Note: absence of a local GPU does not prevent inspecting CPU or CUDA result files.'
      )
    );
    return;
  }

  if (state.kind === 'validation_error') {
    const alert = renderBanner(
      'banner-error',
      'Import rejected — validation failed (stale results cleared)',
      state.errorMessage
    );
    alert.setAttribute('role', 'alert');
    dom.banners.appendChild(alert);
    return;
  }

  const a = state.analysis;
  if (a.fixture) {
    dom.banners.appendChild(
      renderBanner(
        'banner-fixture',
        'TEST ONLY — synthetic fixture document loaded in explicit test mode',
        'Values shown below are synthetic test data, not real hardware measurements or performance claims.'
      )
    );
  }

  if (a.dataState === 'empty') {
    dom.banners.appendChild(
      renderBanner(
        'banner-info',
        'Valid document header with zero measurement rows',
        `run_id "${a.run_id}" parsed cleanly, but rows[] is empty.`
      )
    );
  } else if (a.dataState === 'no_eligible') {
    dom.banners.appendChild(
      renderBanner(
        'banner-warn',
        'All rows were excluded — no eligible measurements to chart',
        `0 of ${a.totalRows} rows passed validation. Inspect the excluded rows table below for exact reasons.`
      )
    );
  } else if (a.dataState === 'cpu_only') {
    dom.banners.appendChild(
      renderBanner(
        'banner-cpu',
        'CPU-only measurements — no CUDA GPU rows in this file',
        'These numbers reflect CPU execution only (compute / end_to_end) and are separate from browser WebGPU/WebGL2 demos or native CUDA speedups.'
      )
    );
  } else if (a.dataState === 'mixed') {
    dom.banners.appendChild(
      renderBanner(
        'banner-info',
        'CPU and CUDA rows both present — kept strictly separate',
        'CPU and CUDA measurements are never paired or overlaid on the same chart. Each card isolates one (run_id, backend, device, op, shape, dtype, scope) group.'
      )
    );
  }

  if (a.mixedRunIds.length > 0) {
    dom.banners.appendChild(
      renderBanner(
        'banner-warn',
        `Mixed run_id rows detected and excluded (${a.mixedRunIds.length})`,
        `Top-level run_id is "${a.run_id}". Excluded foreign run_id(s): ${a.mixedRunIds.join(', ')}.`
      )
    );
  }

  if (state.hardwareError) {
    dom.banners.appendChild(
      renderBanner('banner-error', 'hardware.json error', state.hardwareError)
    );
  } else if (state.hardware && state.hardware.run_id && state.hardware.run_id !== a.run_id) {
    dom.banners.appendChild(
      renderBanner(
        'banner-warn',
        'hardware.json run_id mismatch',
        `hardware.json run_id "${state.hardware.run_id}" does not match benchmarks run_id "${a.run_id}".`
      )
    );
  }
}

function addStatCard(label, value, note) {
  const card = el('div', 'stat-card');
  card.appendChild(el('div', 'stat-label', label));
  card.appendChild(el('div', 'stat-value', value));
  if (note) card.appendChild(el('div', 'stat-note', note));
  dom.stateGrid.appendChild(card);
}

function renderStateGrid() {
  dom.stateGrid.replaceChildren();
  if (state.kind !== 'loaded' || !state.analysis) {
    addStatCard('Import State', state.kind === 'validation_error' ? 'Rejected' : 'Empty', 'No active dataset');
    addStatCard('Eligible Rows', '0', 'Waiting for valid v1 input');
    addStatCard('Excluded Rows', '0', 'Errors appear after import');
    addStatCard('GPU Hardware State', 'Not probed', 'Dashboard reads files; open WebGPU Lab separately');
    return;
  }

  const a = state.analysis;
  const backends = [a.hasCpu ? 'CPU' : null, a.hasCuda ? 'CUDA' : null].filter(Boolean).join(' + ') || 'None';
  addStatCard('Run ID', a.run_id, `${state.format ? state.format.toUpperCase() : 'data'} · schema v${a.schema_version}`);
  addStatCard('Eligible / Total', `${a.eligible.length} / ${a.totalRows}`, state.filename || 'Pasted input');
  addStatCard('Excluded Rows', String(a.excluded.length), a.excluded.length ? 'See reasons below' : 'Zero exclusions');
  addStatCard('Backends in File', backends, a.dataState === 'cpu_only' ? 'CPU-only (no GPU data)' : 'Native file data only');
}

function renderHardwareMeta() {
  dom.hwContainer.replaceChildren();
  if (!state.hardware) return;
  const grid = el('div', 'hardware-meta');
  for (const [k, v] of Object.entries(state.hardware)) {
    const item = el('div', 'meta-item');
    item.appendChild(el('span', '', k));
    item.appendChild(el('strong', '', v === null ? 'null (unknown)' : String(v)));
    grid.appendChild(item);
  }
  dom.hwContainer.appendChild(grid);
}

function renderFilters() {
  const entries = state.analysis ? state.analysis.eligible : [];
  state.filters.backend = populateSelect(
    dom.filterBackend,
    uniqueSorted(entries, (e) => e.row.backend),
    state.filters.backend,
    'All backends'
  );
  state.filters.device = populateSelect(
    dom.filterDevice,
    uniqueSorted(entries, (e) => e.row.device),
    state.filters.device,
    'All devices'
  );
  state.filters.op = populateSelect(
    dom.filterOp,
    uniqueSorted(entries, (e) => e.row.op),
    state.filters.op,
    'All ops'
  );
  state.filters.shape = populateSelect(
    dom.filterShape,
    uniqueSorted(entries, (e) => e.row.shape),
    state.filters.shape,
    'All shapes'
  );
  state.filters.scope = populateSelect(
    dom.filterScope,
    uniqueSorted(entries, (e) => e.row.scope),
    state.filters.scope,
    'All scopes'
  );
  state.filters.variant = populateSelect(
    dom.filterVariant,
    uniqueSorted(entries, (e) => e.row.variant),
    state.filters.variant,
    'All variants'
  );
}

function renderRawTable(entries) {
  dom.rawTableBody.replaceChildren();
  dom.rawCount.textContent = `${entries.length} shown`;

  if (!entries.length) {
    const tr = el('tr');
    const td = el('td', '', 'No eligible rows to display.');
    td.colSpan = 14;
    tr.appendChild(td);
    dom.rawTableBody.appendChild(tr);
    return;
  }

  for (const entry of entries) {
    const r = entry.row;
    const isSlowdown = typeof entry.speedup === 'number' && entry.speedup < 1;
    const tr = el('tr', isSlowdown ? 'row-slowdown' : '');

    const idxTd = el('td', 'num', entry.index);
    tr.appendChild(idxTd);

    const bTd = el('td');
    bTd.appendChild(
      el('span', `badge ${r.backend === 'cuda' ? 'badge-cuda' : 'badge-cpu'}`, r.backend)
    );
    tr.appendChild(bTd);

    tr.appendChild(el('td', '', r.device));
    tr.appendChild(el('td', 'mono', r.op));
    tr.appendChild(el('td', 'mono', r.shape));

    const vTd = el('td', 'mono');
    vTd.appendChild(document.createTextNode(r.variant));
    if (entry.isBaseline) {
      vTd.appendChild(document.createTextNode(' '));
      vTd.appendChild(el('span', 'badge badge-baseline', 'base'));
    } else if (entry.isCopyReference) {
      vTd.appendChild(document.createTextNode(' '));
      vTd.appendChild(el('span', 'badge badge-muted', 'copy ref'));
    }
    tr.appendChild(vTd);

    const sTd = el('td');
    sTd.appendChild(
      el('span', `badge ${entry.isTransfer ? 'badge-transfer' : 'badge-muted'}`, r.scope)
    );
    tr.appendChild(sTd);

    tr.appendChild(el('td', 'num', formatNumber(r.median_ms, 4)));
    tr.appendChild(el('td', 'num', formatNumber(r.p95_ms, 4)));
    tr.appendChild(el('td', 'num', `${r.iterations}/${r.warmup}`));

    const spTd = el('td', 'num');
    if (typeof entry.speedup === 'number') {
      spTd.appendChild(document.createTextNode(`${formatNumber(entry.speedup, 3)}x`));
      if (isSlowdown) {
        spTd.appendChild(document.createTextNode(' '));
        spTd.appendChild(el('span', 'badge badge-slowdown', 'SLOWER'));
      }
    } else {
      spTd.textContent = '—';
      if (entry.speedupNote) spTd.title = entry.speedupNote;
    }
    tr.appendChild(spTd);

    const gfTd = el('td', 'num', entry.gflops !== null ? `${formatNumber(entry.gflops, 2)}${entry.gflopsSource === 'derived' ? '*' : ''}` : '—');
    if (entry.gflopsAssumption) gfTd.title = entry.gflopsAssumption;
    tr.appendChild(gfTd);

    const gbTd = el('td', 'num', entry.gbps !== null ? `${formatNumber(entry.gbps, 2)}${entry.gbpsSource === 'derived' ? '*' : ''}` : '—');
    if (entry.gbpsAssumption) gbTd.title = entry.gbpsAssumption;
    tr.appendChild(gbTd);

    tr.appendChild(el('td', '', entry.speedupNote || ''));
    dom.rawTableBody.appendChild(tr);
  }
}

function renderExcluded() {
  dom.excludedSummary.replaceChildren();
  dom.excludedTableBody.replaceChildren();

  if (!state.analysis || state.analysis.excluded.length === 0) {
    dom.excludedSection.classList.add('hidden');
    return;
  }

  dom.excludedSection.classList.remove('hidden');

  for (const item of state.analysis.reasonSummary) {
    dom.excludedSummary.appendChild(el('span', 'reason-chip', `${item.reason}: ${item.count}`));
  }

  for (const ex of state.analysis.excluded) {
    const r = ex.row && typeof ex.row === 'object' ? ex.row : {};
    const tr = el('tr');
    tr.appendChild(el('td', 'num', ex.index));
    tr.appendChild(el('td', 'mono', r.run_id !== undefined ? String(r.run_id) : '—'));
    tr.appendChild(el('td', 'mono', r.backend !== undefined ? String(r.backend) : '—'));
    tr.appendChild(el('td', 'mono', r.op !== undefined ? String(r.op) : '—'));
    tr.appendChild(el('td', 'mono', r.variant !== undefined ? String(r.variant) : '—'));
    tr.appendChild(el('td', 'mono', r.status !== undefined ? String(r.status) : '—'));
    tr.appendChild(el('td', '', ex.reasons.join('; ')));
    dom.excludedTableBody.appendChild(tr);
  }
}

function renderTabs() {
  dom.tabButtons.forEach((btn) => {
    const active = btn.dataset.view === state.activeView;
    btn.setAttribute('aria-selected', active ? 'true' : 'false');
    btn.tabIndex = active ? 0 : -1;
  });
}

function renderAll() {
  dom.fixtureBanner.classList.toggle('hidden', !TEST_MODE);
  renderBanners();
  renderStateGrid();
  renderHardwareMeta();
  renderTabs();

  const showResults = state.kind === 'loaded' && state.analysis !== null;
  dom.resultsSection.classList.toggle('hidden', !showResults);
  if (!showResults) {
    dom.chartsContainer.replaceChildren();
    dom.rawTableBody.replaceChildren();
    dom.rawCount.textContent = '0 shown';
    dom.excludedTableBody.replaceChildren();
    dom.excludedSummary.replaceChildren();
    dom.excludedSection.classList.add('hidden');
    return;
  }

  renderFilters();
  const filtered = getFilteredEntries();
  renderCharts(dom.chartsContainer, filtered, state.activeView, {
    fixtureMode: state.analysis.fixture,
  });
  renderRawTable(filtered);
  renderExcluded();
}

function setActiveView(view) {
  state.activeView = view;
  renderTabs();
  if (state.kind === 'loaded' && state.analysis) {
    renderCharts(dom.chartsContainer, getFilteredEntries(), state.activeView, {
      fixtureMode: state.analysis.fixture,
    });
  }
}

// Wire events. Clearing the value lets the same path be chosen again after a new run.
for (const input of [dom.fileInput, dom.hwInput]) {
  input.addEventListener('click', () => {
    input.value = '';
  });
}

dom.fileInput.addEventListener('change', async () => {
  const file = dom.fileInput.files?.[0];
  if (!file) return;
  try {
    const text = await file.text();
    handlePayload(text, { formatHint: 'auto', filename: file.name });
  } catch (err) {
    clearResultsState('validation_error', `Could not read file: ${err.message}`);
  }
});

dom.hwInput.addEventListener('change', async () => {
  const file = dom.hwInput.files?.[0];
  if (!file) return;
  try {
    const text = await file.text();
    state.hardware = parseHardwareMetadata(text);
    state.hardwareError = '';
  } catch (err) {
    state.hardware = null;
    state.hardwareError = err instanceof Error ? err.message : String(err);
  }
  renderAll();
});

dom.importPasteBtn.addEventListener('click', () => {
  handlePayload(dom.pasteInput.value, {
    formatHint: dom.pasteFormat.value,
    filename: 'pasted-input',
  });
});

dom.clearBtn.addEventListener('click', () => {
  dom.fileInput.value = '';
  dom.hwInput.value = '';
  dom.pasteInput.value = '';
  state.hardware = null;
  state.hardwareError = '';
  clearResultsState('idle_empty');
});

for (const [key, selectEl] of [
  ['backend', dom.filterBackend],
  ['device', dom.filterDevice],
  ['op', dom.filterOp],
  ['shape', dom.filterShape],
  ['scope', dom.filterScope],
  ['variant', dom.filterVariant],
]) {
  selectEl.addEventListener('change', () => {
    state.filters[key] = selectEl.value;
    if (state.kind === 'loaded' && state.analysis) {
      const filtered = getFilteredEntries();
      renderCharts(dom.chartsContainer, filtered, state.activeView, {
        fixtureMode: state.analysis.fixture,
      });
      renderRawTable(filtered);
    }
  });
}

dom.resetFiltersBtn.addEventListener('click', () => {
  resetFilters();
  renderAll();
});

dom.tabButtons.forEach((btn, idx) => {
  btn.addEventListener('click', () => setActiveView(btn.dataset.view));
  btn.addEventListener('keydown', (e) => {
    let targetIdx = null;
    if (e.key === 'ArrowRight') targetIdx = (idx + 1) % dom.tabButtons.length;
    if (e.key === 'ArrowLeft') targetIdx = (idx - 1 + dom.tabButtons.length) % dom.tabButtons.length;
    if (e.key === 'Home') targetIdx = 0;
    if (e.key === 'End') targetIdx = dom.tabButtons.length - 1;
    if (targetIdx !== null) {
      e.preventDefault();
      dom.tabButtons[targetIdx].focus();
      setActiveView(dom.tabButtons[targetIdx].dataset.view);
    }
  });
});

// Drag and drop support
['dragenter', 'dragover'].forEach((evt) => {
  dom.dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    dom.dropzone.classList.add('is-dragover');
  });
});

['dragleave', 'drop'].forEach((evt) => {
  dom.dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    dom.dropzone.classList.remove('is-dragover');
  });
});

dom.dropzone.addEventListener('drop', async (e) => {
  const file = e.dataTransfer?.files?.[0];
  if (!file) return;
  try {
    const text = await file.text();
    handlePayload(text, { formatHint: 'auto', filename: file.name });
  } catch (err) {
    clearResultsState('validation_error', `Could not read dropped file: ${err.message}`);
  }
});

renderAll();

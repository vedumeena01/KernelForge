/**
 * KernelForge v1 — Safe SVG bar chart builder.
 *
 * Uses document.createElementNS + textContent exclusively.
 * Zero innerHTML, zero HTML string interpolation.
 * Keeps every (run_id, backend, device, op, shape, dtype, scope) group separate.
 */

const SVG_NS = 'http://www.w3.org/2000/svg';

function svgEl(tag, attrs = {}, text = null) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v !== null && v !== undefined) {
      node.setAttribute(k, String(v));
    }
  }
  if (text !== null) {
    node.textContent = String(text);
  }
  return node;
}

function el(tag, className = '', text = null) {
  const node = document.createElement(tag);
  if (className) {
    node.className = className;
  }
  if (text !== null) {
    node.textContent = String(text);
  }
  return node;
}

export function formatNumber(value, digits = 3) {
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    return '—';
  }
  const abs = Math.abs(value);
  if (abs === 0) return '0';
  if (abs >= 1000) return value.toFixed(1);
  if (abs >= 10) return value.toFixed(2);
  if (abs >= 0.01) return value.toFixed(digits);
  return value.toExponential(2);
}

function groupEntries(entries) {
  const map = new Map();
  for (const entry of entries) {
    if (!map.has(entry.groupKey)) {
      map.set(entry.groupKey, []);
    }
    map.get(entry.groupKey).push(entry);
  }
  return Array.from(map.values());
}

function createDiagonalPatternDefs(patternId) {
  const defs = svgEl('defs');
  const pattern = svgEl('pattern', {
    id: patternId,
    width: '8',
    height: '8',
    patternUnits: 'userSpaceOnUse',
    patternTransform: 'rotate(45)',
  });
  pattern.appendChild(svgEl('rect', { width: '8', height: '8', fill: '#f85149', 'fill-opacity': '0.32' }));
  pattern.appendChild(svgEl('line', { x1: '0', y1: '0', x2: '0', y2: '8', stroke: '#ff7b72', 'stroke-width': '2.5' }));
  defs.appendChild(pattern);
  return defs;
}

function metricLabel(metric) {
  if (metric === 'runtime') return 'Median runtime (ms, lower is better)';
  if (metric === 'speedup') return 'Speedup vs baseline (baseline / candidate, higher is better)';
  if (metric === 'gflops') return 'Throughput (GFLOP/s, higher is better)';
  return 'Effective bandwidth (GB/s, higher is better)';
}

function buildBarSvg(group, metric, cardIndex) {
  const width = 620;
  const labelW = 148;
  const rightPad = 142;
  const barX = labelW;
  const barMaxW = width - labelW - rightPad;
  const rowH = 34;
  const topPad = 24;
  const bottomPad = 18;

  const points = [];
  for (const entry of group) {
    let val = null;
    let source = null;
    if (metric === 'runtime') {
      val = entry.row.median_ms;
    } else if (metric === 'speedup') {
      val = entry.speedup;
    } else if (metric === 'gflops') {
      val = entry.gflops;
      source = entry.gflopsSource;
    } else if (metric === 'gbps') {
      val = entry.gbps;
      source = entry.gbpsSource;
    }
    if (typeof val === 'number' && Number.isFinite(val) && val > 0) {
      points.push({ entry, val, source });
    }
  }

  if (points.length === 0) {
    return null;
  }

  // Sort for scannability without mutating input.
  if (metric === 'runtime') {
    points.sort((a, b) => a.val - b.val);
  } else {
    points.sort((a, b) => b.val - a.val);
  }

  const maxVal =
    metric === 'speedup'
      ? Math.max(1.2, ...points.map((p) => p.val))
      : Math.max(...points.map((p) => p.val));
  const safeMax = maxVal > 0 ? maxVal * 1.08 : 1;

  const height = topPad + points.length * rowH + bottomPad;
  const titleId = `chart-title-${metric}-${cardIndex}`;
  const patternId = `slow-hatch-${metric}-${cardIndex}`;

  const svg = svgEl('svg', {
    viewBox: `0 0 ${width} ${height}`,
    class: 'chart-svg',
    role: 'img',
    'aria-labelledby': titleId,
  });

  const head = group[0].row;
  svg.appendChild(
    svgEl(
      'title',
      { id: titleId },
      `${head.backend} ${head.device} ${head.op} ${head.shape} ${head.scope} ${metricLabel(metric)}`
    )
  );
  svg.appendChild(createDiagonalPatternDefs(patternId));

  // Baseline axis ticks (0, 50%, 100%).
  for (const frac of [0, 0.5, 1]) {
    const x = barX + barMaxW * frac;
    svg.appendChild(
      svgEl('line', {
        x1: x,
        y1: topPad - 6,
        x2: x,
        y2: height - bottomPad,
        stroke: '#253349',
        'stroke-width': frac === 0 ? '1.2' : '0.8',
      })
    );
    const tickVal = safeMax * frac;
    const tickText = metric === 'speedup' ? `${formatNumber(tickVal, 2)}x` : formatNumber(tickVal, 2);
    svg.appendChild(
      svgEl(
        'text',
        {
          x,
          y: topPad - 10,
          fill: '#7b8fa8',
          'font-size': '10',
          'font-family': 'ui-monospace, Consolas, monospace',
          'text-anchor': frac === 0 ? 'start' : frac === 1 ? 'end' : 'middle',
        },
        tickText
      )
    );
  }

  // 1.0x reference line for speedup.
  if (metric === 'speedup') {
    const xOne = barX + (1 / safeMax) * barMaxW;
    svg.appendChild(
      svgEl('line', {
        x1: xOne,
        y1: topPad - 6,
        x2: xOne,
        y2: height - bottomPad,
        stroke: '#d29922',
        'stroke-width': '1.6',
        'stroke-dasharray': '4 3',
      })
    );
    svg.appendChild(
      svgEl(
        'text',
        {
          x: xOne,
          y: height - 4,
          fill: '#f2cc60',
          'font-size': '10',
          'font-family': 'ui-monospace, Consolas, monospace',
          'text-anchor': 'middle',
        },
        '1.0x baseline'
      )
    );
  }

  points.forEach((pt, idx) => {
    const y = topPad + idx * rowH;
    const barY = y + 6;
    const barH = 18;
    const barW = Math.max(2, (pt.val / safeMax) * barMaxW);
    const { entry } = pt;
    const isSlowdown = metric === 'speedup' && pt.val < 1;

    let fill = '#58a6ff';
    let stroke = 'none';
    if (entry.isTransfer) {
      fill = '#bc8cff';
    } else if (entry.row.backend === 'cuda') {
      fill = '#3fb950';
    }
    if (entry.isBaseline && metric === 'runtime') {
      fill = '#8b949e';
    }
    if (isSlowdown) {
      fill = `url(#${patternId})`;
      stroke = '#ff7b72';
    }

    // Truncate long variant names safely via SVG text (full name in <title>).
    const labelText =
      entry.row.variant.length > 20 ? `${entry.row.variant.slice(0, 19)}…` : entry.row.variant;
    const labelNode = svgEl(
      'text',
      {
        x: labelW - 10,
        y: barY + 13,
        fill: entry.isBaseline ? '#e8eef6' : '#c9d7e8',
        'font-size': '11.5',
        'font-weight': entry.isBaseline ? '700' : '500',
        'font-family': 'ui-monospace, Consolas, monospace',
        'text-anchor': 'end',
      },
      labelText
    );
    labelNode.appendChild(svgEl('title', {}, `${entry.row.variant} (row ${entry.index})`));
    svg.appendChild(labelNode);

    const rect = svgEl('rect', {
      x: barX,
      y: barY,
      width: barW,
      height: barH,
      rx: 3,
      fill,
      stroke,
      'stroke-width': isSlowdown ? '1.2' : '0',
    });
    const unit =
      metric === 'runtime'
        ? ' ms'
        : metric === 'speedup'
          ? 'x'
          : metric === 'gflops'
            ? ' GFLOP/s'
            : ' GB/s';
    const srcNote = pt.source === 'derived' ? ' [derived]' : pt.source === 'reported' ? ' [reported]' : '';
    rect.appendChild(
      svgEl(
        'title',
        {},
        `${entry.row.variant}: ${formatNumber(pt.val, 4)}${unit}${srcNote}${isSlowdown ? ' (SLOWER than baseline)' : ''}`
      )
    );
    svg.appendChild(rect);

    let readout = `${formatNumber(pt.val, 3)}${unit}`;
    if (metric === 'runtime' && entry.isBaseline) readout += ' [base]';
    if (isSlowdown) readout += ' SLOWER';
    if ((metric === 'gflops' || metric === 'gbps') && pt.source === 'derived') readout += ' *';

    svg.appendChild(
      svgEl(
        'text',
        {
          x: barX + barW + 7,
          y: barY + 13,
          fill: isSlowdown ? '#ff9b96' : '#dce6f2',
          'font-size': '11',
          'font-weight': isSlowdown ? '700' : '500',
          'font-family': 'ui-monospace, Consolas, monospace',
        },
        readout
      )
    );
  });

  return { svg, plottedCount: points.length, omittedCount: group.length - points.length };
}

/**
 * Render comparable grouped SVG charts into container.
 */
export function renderCharts(container, entries, metric, { fixtureMode = false } = {}) {
  container.replaceChildren();

  if (!entries.length) {
    const empty = el('div', 'empty-state');
    empty.appendChild(el('strong', '', 'No eligible rows match the current filters'));
    empty.appendChild(el('p', '', 'Adjust filters or import a valid KernelForge measurement file.'));
    container.appendChild(empty);
    return;
  }

  const groups = groupEntries(entries);
  const grid = el('div', 'charts-grid');
  let renderedCards = 0;
  let skippedGroups = 0;

  groups.forEach((group, idx) => {
    const sample = group[0];
    const head = sample.row;
    const built = buildBarSvg(group, metric, idx);
    if (!built) {
      skippedGroups += 1;
      return;
    }

    const card = el(
      'article',
      `chart-card ${sample.isTransfer ? 'chart-card-transfer' : head.backend === 'cuda' ? 'chart-card-cuda' : 'chart-card-cpu'}`
    );

    const headRow = el('div', 'chart-head');
    headRow.appendChild(el('h3', 'chart-title', `${head.op} · ${head.shape}`));
    const badges = el('div', 'chart-meta');
    if (fixtureMode) {
      badges.appendChild(el('span', 'badge badge-fixture', 'TEST ONLY'));
    }
    badges.appendChild(
      el('span', `badge ${head.backend === 'cuda' ? 'badge-cuda' : 'badge-cpu'}`, head.backend.toUpperCase())
    );
    badges.appendChild(
      el('span', `badge ${sample.isTransfer ? 'badge-transfer' : 'badge-muted'}`, head.scope)
    );
    headRow.appendChild(badges);
    card.appendChild(headRow);

    const sub = el('div', 'chart-meta');
    sub.appendChild(el('span', '', `Device: ${head.device}`));
    sub.appendChild(el('span', '', `· dtype: ${head.dtype}`));
    if (sample.isTransfer) {
      sub.appendChild(el('span', '', '· Transfer timing (no kernel speedup)'));
    } else if (sample.baselineVariant) {
      const hasBase = group.some((g) => g.isBaseline);
      const hasPairedBase = group.some((g) => g.baselineMedianMs !== null);
      const suffix = hasBase
        ? ''
        : hasPairedBase
          ? ' (filtered out of view)'
          : ' (missing in group)';
      sub.appendChild(
        el('span', '', `· Baseline: ${sample.baselineVariant}${suffix}`)
      );
    }
    card.appendChild(sub);

    card.appendChild(built.svg);

    const notes = [];
    notes.push(metricLabel(metric));
    if (metric === 'speedup') {
      const hasSlowdown = group.some((g) => typeof g.speedup === 'number' && g.speedup < 1);
      if (hasSlowdown) {
        notes.push('Hatched coral bars mark slowdowns (< 1.0x vs baseline).');
      }
      if (built.omittedCount > 0) {
        notes.push(`${built.omittedCount} row(s) omitted (baseline, copy ref, transfer, or missing baseline).`);
      }
    }
    if (metric === 'gflops' || metric === 'gbps') {
      const hasDerived = group.some((g) =>
        metric === 'gflops' ? g.gflopsSource === 'derived' : g.gbpsSource === 'derived'
      );
      if (hasDerived) {
        const sampleAssumption = group.find((g) =>
          metric === 'gflops' ? g.gflopsAssumption : g.gbpsAssumption
        );
        const text =
          metric === 'gflops' ? sampleAssumption?.gflopsAssumption : sampleAssumption?.gbpsAssumption;
        notes.push(`* Derived from shape/median_ms (${text || 'documented assumption'}).`);
      }
    }
    card.appendChild(el('p', 'chart-footnote', notes.join(' ')));

    grid.appendChild(card);
    renderedCards += 1;
  });

  if (renderedCards === 0) {
    const empty = el('div', 'empty-state');
    empty.appendChild(el('strong', '', 'No comparable series for this metric'));
    if (metric === 'speedup') {
      empty.appendChild(
        el(
          'p',
          '',
          'Speedup requires a non-transfer candidate paired with its matching baseline (same run_id, backend, device, op, shape, dtype, scope). Baselines, copy refs, and h2d/d2h rows have no speedup.'
        )
      );
    } else if (metric === 'gflops') {
      empty.appendChild(
        el('p', '', 'GFLOP/s is hidden where not applicable (for example transpose or transfer scopes).')
      );
    } else {
      empty.appendChild(el('p', '', 'No positive values are available for the selected rows and view.'));
    }
    container.appendChild(empty);
    return;
  }

  container.appendChild(grid);
  if (skippedGroups > 0) {
    container.appendChild(
      el(
        'p',
        'chart-footnote',
        `${skippedGroups} group(s) hidden because no comparable ${metric} values exist (impossible comparisons are never shown).`
      )
    );
  }
}

import { CadViewer } from './viewer.js';

const $ = (id) => document.getElementById(id);

const state = {
  shards: [],
  shard: '',
  page: 1,
  pageSize: 30,
  totalPages: 1,
  items: [],
  selected: new Map(), // id -> { shard, id, has_query, detail_description }
  activeId: null,
  activeDetail: null,
  viewer: null,
  wireframe: false,
  renderSeq: 0,
  searchTimer: null,
  trayOpen: false,
  exportTimer: null,
};

function escapeHtml(text) {
  return String(text ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function highlightPython(code) {
  const source = String(code ?? '');
  const tokenRe = /("""[\s\S]*?"""|'''[\s\S]*?'''|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|#[^\n]*|\b(?:import|from|as|def|return|for|in|if|elif|else|while|with|not|and|or|is|None|True|False|lambda|class|pass|break|continue|try|except|raise|yield)\b|\b\d+(?:\.\d+)?\b)/g;
  let output = '';
  let last = 0;
  let match;
  while ((match = tokenRe.exec(source))) {
    output += escapeHtml(source.slice(last, match.index));
    const token = match[0];
    if (token.startsWith('#')) {
      output += `<span class="tok-com">${escapeHtml(token)}</span>`;
    } else if (token.startsWith('"') || token.startsWith("'")) {
      output += `<span class="tok-str">${escapeHtml(token)}</span>`;
    } else if (/^\d/.test(token)) {
      output += `<span class="tok-num">${escapeHtml(token)}</span>`;
    } else {
      output += `<span class="tok-kw">${escapeHtml(token)}</span>`;
    }
    last = match.index + token.length;
  }
  output += escapeHtml(source.slice(last));
  return output;
}

function fmtNumber(value, digits = 2) {
  if (value === null || value === undefined) return '—';
  const num = Number(value);
  if (!Number.isFinite(num)) return String(value);
  return num.toLocaleString('en-US', { maximumFractionDigits: digits });
}

function switchTab(name) {
  document.querySelectorAll('#detailTabs .tab').forEach((tab) => {
    tab.classList.toggle('active', tab.dataset.tab === name);
  });
  document.querySelectorAll('.tab-body').forEach((body) => {
    body.hidden = body.dataset.panel !== name;
  });
}

/* ------------------------------------------------------------- shards */
async function loadShards() {
  try {
    const res = await fetch('/api/futurecad/shards');
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    state.shards = data.shards || [];
    const select = $('shardSelect');
    if (!state.shards.length) {
      select.innerHTML = '<option value="">未找到 rewritten/*.parquet</option>';
      $('itemList').innerHTML = '<div class="empty">data/FutureCAD/rewritten/ 下没有 parquet 分片。</div>';
      return;
    }
    const groups = new Map();
    for (const s of state.shards) {
      if (!groups.has(s.split)) groups.set(s.split, []);
      groups.get(s.split).push(s);
    }
    const splitLabels = { test: '测试集 (test)', validation: '验证集 (validation)', train: '训练集 (train)', other: '其他' };
    const html = [];
    for (const [split, items] of groups) {
      html.push(`<optgroup label="${escapeHtml(splitLabels[split] || split)}">`);
      for (const s of items) {
        html.push(`<option value="${escapeHtml(s.shard)}">${escapeHtml(s.name)}（${s.num_rows.toLocaleString()} 条 · ${s.size_mb} MB）</option>`);
      }
      html.push('</optgroup>');
    }
    select.innerHTML = html.join('');
    state.shard = state.shards[0].shard;
    select.value = state.shard;
    state.page = 1;
    await loadItems();
  } catch (err) {
    $('shardStats').textContent = '加载失败';
    $('itemList').innerHTML = `<div class="empty">加载分片失败：${escapeHtml(err.message || err)}</div>`;
  }
}

async function loadExistingExports() {
  try {
    const res = await fetch('/api/futurecad/exports');
    const data = await res.json();
    if (!res.ok) return;
    const exportsList = data.exports || [];
    const el = $('existingExports');
    if (!exportsList.length) {
      el.innerHTML = '';
      return;
    }
    const pills = exportsList.slice(0, 8).map((item) => {
      const splitStr = Object.entries(item.splits || {}).map(([k, v]) => `${k.replace('_data', '')}:${v}`).join(' ');
      return `<span class="fc-exp-pill" title="${escapeHtml(item.config_path)}">${escapeHtml(item.name)}（${escapeHtml(splitStr || item.total)}）</span>`;
    });
    el.innerHTML = `<span>已有数据集：</span>${pills.join('')}`;
  } catch (_) {
    // ignore
  }
}

/* -------------------------------------------------------------- items */
async function loadItems() {
  if (!state.shard) return;
  $('itemList').innerHTML = '<div class="empty">正在读取并筛选分片…</div>';
  const params = new URLSearchParams({
    shard: state.shard,
    q: $('searchInput').value.trim(),
    compat: $('compatFilter').value,
    op: $('opFilter').value,
    max_lines: $('maxLinesFilter').value,
    sort: $('sortSelect').value,
    page: String(state.page),
    page_size: String(state.pageSize),
  });
  try {
    const res = await fetch(`/api/futurecad/items?${params.toString()}`);
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    state.items = data.items || [];
    state.page = data.page || 1;
    state.totalPages = data.total_pages || 1;

    $('shardStats').textContent = `总 ${data.total_in_shard} · 标准 ${data.standard_in_shard} · Query ${data.query_in_shard}`;
    $('matchCount').textContent = `匹配 ${data.total.toLocaleString()} 条`;
    $('pageJump').value = String(state.page);
    $('pageJump').max = String(state.totalPages);
    $('pageTotal').textContent = `/ ${state.totalPages} 页`;
    $('btnPrevPage').disabled = state.page <= 1;
    $('btnNextPage').disabled = state.page >= state.totalPages;

    renderItems();
  } catch (err) {
    $('itemList').innerHTML = `<div class="empty">加载列表失败：${escapeHtml(err.message || err)}</div>`;
  }
}

function renderItems() {
  const list = $('itemList');
  if (!state.items.length) {
    list.innerHTML = '<div class="empty">当前筛选条件下没有匹配的模型。</div>';
    return;
  }
  list.innerHTML = state.items.map((item) => {
    const isActive = item.id === state.activeId;
    const isSel = state.selected.has(item.id);
    const opTags = (item.ops || []).slice(0, 6).map((op) => {
      const cls = op === 'cq.Query' ? 'fc-tag warn' : 'fc-tag';
      return `<span class="${cls}">${escapeHtml(op)}</span>`;
    }).join('');
    const dot = item.rendered ? '<span class="fc-dot" title="已缓存 3D 模型"></span>' : '';
    const desc = item.detail_description || item.overall_description || '(无描述)';
    return `<div class="fc-item${isActive ? ' active' : ''}${isSel ? ' selected' : ''}" data-id="${escapeHtml(item.id)}">
      <input class="fc-item-check" type="checkbox" data-check="${escapeHtml(item.id)}"${isSel ? ' checked' : ''} />
      <div class="fc-item-body">
        <div class="fc-item-top">
          <span class="fc-item-id">${escapeHtml(item.id)}</span>
          <span class="fc-item-meta">${dot}${item.code_lines} 行</span>
        </div>
        <div class="fc-item-desc" title="${escapeHtml(desc)}">${escapeHtml(desc)}</div>
        <div class="fc-tags">${opTags}</div>
      </div>
    </div>`;
  }).join('');

  list.querySelectorAll('.fc-item').forEach((node) => {
    const id = node.dataset.id;
    const checkbox = node.querySelector('.fc-item-check');
    checkbox.addEventListener('click', (ev) => {
      ev.stopPropagation();
      const item = state.items.find((x) => x.id === id);
      if (item) toggleSelect(item);
    });
    node.addEventListener('click', () => {
      const item = state.items.find((x) => x.id === id);
      if (item) previewModel(item.shard, item.id);
    });
  });
}

/* ---------------------------------------------------------- selection */
function toggleSelect(item) {
  if (state.selected.has(item.id)) {
    state.selected.delete(item.id);
  } else {
    state.selected.set(item.id, {
      id: item.id,
      shard: item.shard,
      has_query: Boolean(item.has_query),
      detail_description: item.detail_description || '',
    });
  }
  syncSelectionUI();
}

function syncSelectionUI() {
  $('selectedCount').textContent = String(state.selected.size);
  $('btnExport').disabled = state.selected.size === 0;
  $('btnClearSelected').disabled = state.selected.size === 0;

  document.querySelectorAll('.fc-item').forEach((node) => {
    const id = node.dataset.id;
    const isSel = state.selected.has(id);
    node.classList.toggle('selected', isSel);
    const cb = node.querySelector('.fc-item-check');
    if (cb) cb.checked = isSel;
  });

  const btnCur = $('btnToggleCurrent');
  if (state.activeDetail) {
    const inBasket = state.selected.has(state.activeDetail.id);
    btnCur.disabled = false;
    btnCur.classList.toggle('in-basket', inBasket);
    btnCur.textContent = inBasket ? '✓ 已加入样本（点击移除）' : '+ 加入实验样本';
  } else {
    btnCur.disabled = true;
    btnCur.classList.remove('in-basket');
    btnCur.textContent = '+ 加入实验样本';
  }

  renderTray();
}

function renderTray() {
  const tray = $('selectedTray');
  if (!state.trayOpen) {
    tray.hidden = true;
    return;
  }
  tray.hidden = false;
  if (state.selected.size === 0) {
    tray.innerHTML = '<span class="fc-geo-muted">还没有选中任何模型</span>';
    return;
  }
  const chips = [];
  for (const item of state.selected.values()) {
    chips.push(`<span class="fc-chip${item.has_query ? ' warn' : ''}" data-preview-id="${escapeHtml(item.id)}" data-preview-shard="${escapeHtml(item.shard)}" title="${escapeHtml(item.shard)}${item.has_query ? ' · 含 cq.Query' : ''}">
      ${escapeHtml(item.id)}
      <button type="button" data-remove="${escapeHtml(item.id)}" title="移除">×</button>
    </span>`);
  }
  tray.innerHTML = chips.join('');
  tray.querySelectorAll('button[data-remove]').forEach((btn) => {
    btn.addEventListener('click', (ev) => {
      ev.stopPropagation();
      state.selected.delete(btn.dataset.remove);
      syncSelectionUI();
    });
  });
  tray.querySelectorAll('.fc-chip').forEach((chip) => {
    chip.addEventListener('click', () => {
      previewModel(chip.dataset.previewShard, chip.dataset.previewId);
    });
  });
}

/* --------------------------------------------------------- 3D preview */
async function previewModel(shard, id) {
  const seq = ++state.renderSeq;
  state.activeId = id;
  document.querySelectorAll('.fc-item').forEach((node) => {
    node.classList.toggle('active', node.dataset.id === id);
  });

  $('currentModelTitle').textContent = `模型 ${id}`;
  $('currentShardBadge').hidden = false;
  $('currentShardBadge').textContent = shard.replace('rewritten/', '');
  $('currentStatusBadge').hidden = false;
  $('currentStatusBadge').className = 'badge info';
  $('currentStatusBadge').textContent = '渲染中…';
  $('modelBanner').hidden = true;
  $('btnDownloadStep').hidden = true;
  $('btnDownloadCode').hidden = true;

  const overlay = $('viewerOverlay');
  overlay.style.display = 'flex';
  overlay.querySelector('p').textContent = `正在用 CadQuery 内核渲染 ${id}（首次需执行代码并缓存）…`;

  try {
    const params = new URLSearchParams({ shard, id, allow_query_noop: 'true' });
    const res = await fetch(`/api/futurecad/model?${params.toString()}`);
    const detail = await res.json();
    if (seq !== state.renderSeq) return;
    if (!res.ok) throw new Error(detail.error || `HTTP ${res.status}`);

    state.activeDetail = detail;
    const ok = detail.status === 'success';
    $('currentStatusBadge').className = `badge ${ok ? 'ok' : 'bad'}`;
    $('currentStatusBadge').textContent = ok ? '✓ 渲染成功' : `✗ ${detail.status || '失败'}`;

    // Banner for warnings / errors
    const banner = $('modelBanner');
    if (!ok) {
      banner.hidden = false;
      banner.className = 'fc-banner error';
      banner.textContent = `执行失败：${detail.error || detail.status}`;
    } else if (detail.warnings && detail.warnings.length) {
      banner.hidden = false;
      banner.className = 'fc-banner';
      banner.textContent = `提示：${detail.warnings.join('；')}`;
    } else {
      banner.hidden = true;
    }

    // Download links
    if (detail.step_url) {
      $('btnDownloadStep').href = detail.step_url;
      $('btnDownloadStep').hidden = false;
    }
    if (detail.code_url) {
      $('btnDownloadCode').href = detail.code_url;
      $('btnDownloadCode').download = `${detail.id}.py`;
      $('btnDownloadCode').hidden = false;
    }

    // Descriptions & code
    $('descPanel').innerHTML = `
      <div class="fc-desc-block">
        <div class="fc-desc-label">详细描述 (detail_description)</div>
        <div class="fc-desc-text">${escapeHtml(detail.detail_description || '(空)')}</div>
      </div>
      <div class="fc-desc-block">
        <div class="fc-desc-label">整体描述 (overall_description)</div>
        <div class="fc-desc-text">${escapeHtml(detail.overall_description || '(空)')}</div>
      </div>
    `;
    $('transpiledCode').innerHTML = detail.transpiled_code
      ? highlightPython(detail.transpiled_code)
      : '<span class="tok-com">（无转译代码）</span>';
    $('originalCode').innerHTML = detail.original_code
      ? highlightPython(detail.original_code)
      : '<span class="tok-com">（无原始代码）</span>';

    // Geometry metrics
    const g = detail.geometry || {};
    if (g.bbox_size && g.bbox_size.length === 3) {
      const bbox = g.bbox_size.map((v) => fmtNumber(v, 2)).join(' × ');
      $('geoStrip').innerHTML = [
        `<span>包围盒 <b>${escapeHtml(bbox)}</b> mm</span>`,
        `<span>体积 <b>${fmtNumber(g.volume, 2)}</b> mm³</span>`,
        `<span>表面积 <b>${fmtNumber(g.area, 2)}</b> mm²</span>`,
        `<span>面 <b>${g.faces ?? '—'}</b></span>`,
        `<span>边 <b>${g.edges ?? '—'}</b></span>`,
        `<span>圆柱面 <b>${g.cylinders ?? '—'}</b></span>`,
        `<span>实体 <b>${g.solid_count ?? '—'}</b></span>`,
        `<span>有效 <b>${g.is_valid === true ? '✓' : (g.is_valid === false ? '✗' : '—')}</b></span>`,
      ].join('');
    } else {
      $('geoStrip').innerHTML = '<span class="fc-geo-muted">无几何测量数据</span>';
    }

    // Mark cached dot in list
    const listItem = state.items.find((x) => x.id === id);
    if (listItem && ok && detail.stl_url) {
      listItem.rendered = true;
      renderItems();
    }

    // Load STL
    if (detail.stl_url) {
      await state.viewer.loadURL(detail.stl_url);
      if (seq !== state.renderSeq) return;
      state.viewer.setWireframe(state.wireframe);
      overlay.style.display = 'none';
    } else {
      state.viewer.clear();
      overlay.style.display = 'flex';
      overlay.querySelector('p').textContent = ok ? '没有生成可预览的 STL 网格' : `未能生成 3D 模型（${detail.status}）`;
    }

    syncSelectionUI();
  } catch (err) {
    if (seq !== state.renderSeq) return;
    state.viewer.clear();
    $('currentStatusBadge').className = 'badge bad';
    $('currentStatusBadge').textContent = '✗ 加载失败';
    $('modelBanner').hidden = false;
    $('modelBanner').className = 'fc-banner error';
    $('modelBanner').textContent = String(err.message || err);
    overlay.style.display = 'flex';
    overlay.querySelector('p').textContent = `渲染失败：${err.message || err}`;
  }
}

/* ------------------------------------------------------------- export */
async function startExport() {
  if (state.selected.size === 0) return;
  const name = $('exportName').value.trim();
  if (!name) {
    alert('请填写数据集名称（仅限字母、数字、下划线、连字符）');
    return;
  }
  const items = Array.from(state.selected.values()).map((it) => ({
    shard: it.shard,
    id: it.id,
  }));
  const body = {
    name,
    items,
    description_level: $('exportDescLevel').value,
    split_mode: $('exportSplitMode').value,
    area_rel_tolerance: Number($('exportAreaTol').value),
    skip_query: $('exportSkipQuery').checked,
  };

  $('btnExport').disabled = true;
  $('exportResult').hidden = true;
  $('exportProgress').hidden = false;
  $('exportProgressMsg').textContent = `正在提交导出任务（共 ${items.length} 个模型）…`;

  try {
    const res = await fetch('/api/futurecad/export', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    pollExportJob(data.job_id);
  } catch (err) {
    $('exportProgress').hidden = true;
    $('exportResult').hidden = false;
    $('exportResult').className = 'fc-export-result error';
    $('exportResult').textContent = `导出失败：${err.message || err}`;
    $('btnExport').disabled = state.selected.size === 0;
  }
}

async function pollExportJob(jobId) {
  if (state.exportTimer) clearTimeout(state.exportTimer);
  try {
    const res = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`);
    const job = await res.json();
    if (!res.ok) throw new Error(job.error || `HTTP ${res.status}`);

    $('exportProgressMsg').textContent = job.message || '导出处理中…';
    if (job.state === 'done') {
      $('exportProgress').hidden = true;
      $('btnExport').disabled = state.selected.size === 0;
      const r = job.result || {};
      const rejectedText = r.rejected
        ? `（跳过 ${r.rejected} 个：${(r.rejected_items || []).slice(0, 5).map((x) => `${x.id}(${x.reason})`).join('、')}${r.rejected > 5 ? '…' : ''}）`
        : '';
      const splitsText = Object.entries(r.split_counts || {}).map(([k, v]) => `${k}=${v}`).join('，');
      const box = $('exportResult');
      box.hidden = false;
      box.className = 'fc-export-result';
      box.innerHTML = `
        <div><b>✓ 导出完成</b>：保留 <b>${r.kept}</b> / ${r.requested} 个样本 ${escapeHtml(rejectedText)} · 划分：${escapeHtml(splitsText)}</div>
        <div style="margin-top:4px;font-size:11.5px;opacity:0.9;">文件：${escapeHtml((r.files || []).join(' · '))}</div>
        <div class="fc-cmd-row">
          <div class="fc-cmd-box" id="exportCmdText">${escapeHtml(r.command || '')}</div>
          <button class="ghost small" id="btnCopyCmd">复制运行命令</button>
        </div>
      `;
      $('btnCopyCmd').addEventListener('click', async () => {
        try {
          await navigator.clipboard.writeText(r.command || '');
          $('btnCopyCmd').textContent = '✓ 已复制';
          setTimeout(() => { $('btnCopyCmd').textContent = '复制运行命令'; }, 1800);
        } catch (_) {
          // fallback
        }
      });
      loadExistingExports();
      return;
    }
    if (job.state === 'error') {
      $('exportProgress').hidden = true;
      $('btnExport').disabled = state.selected.size === 0;
      $('exportResult').hidden = false;
      $('exportResult').className = 'fc-export-result error';
      $('exportResult').textContent = `导出失败：${job.error || '未知错误'}`;
      return;
    }
    state.exportTimer = setTimeout(() => pollExportJob(jobId), 700);
  } catch (err) {
    $('exportProgress').hidden = true;
    $('btnExport').disabled = state.selected.size === 0;
    $('exportResult').hidden = false;
    $('exportResult').className = 'fc-export-result error';
    $('exportResult').textContent = `轮询任务失败：${err.message || err}`;
  }
}

/* --------------------------------------------------------------- init */
function init() {
  state.viewer = new CadViewer($('cadCanvas'));

  $('shardSelect').addEventListener('change', () => {
    state.shard = $('shardSelect').value;
    state.page = 1;
    loadItems();
  });
  $('searchInput').addEventListener('input', () => {
    if (state.searchTimer) clearTimeout(state.searchTimer);
    state.searchTimer = setTimeout(() => {
      state.page = 1;
      loadItems();
    }, 260);
  });
  for (const id of ['compatFilter', 'opFilter', 'maxLinesFilter', 'sortSelect']) {
    $(id).addEventListener('change', () => {
      state.page = 1;
      loadItems();
    });
  }

  $('btnPrevPage').addEventListener('click', () => {
    if (state.page > 1) {
      state.page -= 1;
      loadItems();
    }
  });
  $('btnNextPage').addEventListener('click', () => {
    if (state.page < state.totalPages) {
      state.page += 1;
      loadItems();
    }
  });
  $('pageJump').addEventListener('change', () => {
    const val = Math.max(1, Math.min(state.totalPages, Number($('pageJump').value) || 1));
    state.page = val;
    loadItems();
  });

  $('btnSelectPage').addEventListener('click', () => {
    for (const item of state.items) {
      state.selected.set(item.id, {
        id: item.id,
        shard: item.shard,
        has_query: Boolean(item.has_query),
        detail_description: item.detail_description || '',
      });
    }
    syncSelectionUI();
  });
  $('btnDeselectPage').addEventListener('click', () => {
    for (const item of state.items) {
      state.selected.delete(item.id);
    }
    syncSelectionUI();
  });
  $('btnRandomAdd').addEventListener('click', () => {
    const candidates = state.items.filter((it) => !state.selected.has(it.id));
    for (let i = candidates.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [candidates[i], candidates[j]] = [candidates[j], candidates[i]];
    }
    for (const item of candidates.slice(0, 10)) {
      state.selected.set(item.id, {
        id: item.id,
        shard: item.shard,
        has_query: Boolean(item.has_query),
        detail_description: item.detail_description || '',
      });
    }
    syncSelectionUI();
  });

  $('btnToggleTray').addEventListener('click', () => {
    state.trayOpen = !state.trayOpen;
    $('btnToggleTray').textContent = state.trayOpen ? '收起已选' : '查看/管理已选';
    renderTray();
  });
  $('btnClearSelected').addEventListener('click', () => {
    state.selected.clear();
    syncSelectionUI();
  });
  $('btnToggleCurrent').addEventListener('click', () => {
    if (!state.activeDetail) return;
    toggleSelect(state.activeDetail);
  });
  $('btnExport').addEventListener('click', startExport);

  $('btnFit').addEventListener('click', () => state.viewer.fit());
  $('btnReset').addEventListener('click', () => state.viewer.resetView());
  $('btnWireframe').addEventListener('click', () => {
    state.wireframe = !state.wireframe;
    state.viewer.setWireframe(state.wireframe);
    $('btnWireframe').textContent = state.wireframe ? '实体' : '线框';
  });

  document.querySelectorAll('#detailTabs .tab').forEach((tab) => {
    tab.addEventListener('click', () => switchTab(tab.dataset.tab));
  });

  window.addEventListener('resize', () => state.viewer.resize());
  window.addEventListener('keydown', (ev) => {
    const tag = (ev.target && ev.target.tagName) ? ev.target.tagName.toLowerCase() : '';
    if (tag === 'input' || tag === 'textarea' || tag === 'select') return;
    if (!state.items.length) return;
    if (ev.key === 'ArrowDown' || ev.key === 'ArrowUp') {
      ev.preventDefault();
      const idx = state.items.findIndex((x) => x.id === state.activeId);
      const nextIdx = ev.key === 'ArrowDown'
        ? (idx < 0 ? 0 : Math.min(state.items.length - 1, idx + 1))
        : (idx < 0 ? 0 : Math.max(0, idx - 1));
      const item = state.items[nextIdx];
      if (item) {
        previewModel(item.shard, item.id);
        const node = $('itemList').querySelector(`.fc-item[data-id="${CSS.escape(item.id)}"]`);
        if (node) node.scrollIntoView({ block: 'nearest' });
      }
    } else if (ev.key === ' ') {
      const item = state.items.find((x) => x.id === state.activeId);
      if (item) {
        ev.preventDefault();
        toggleSelect(item);
      }
    }
  });

  syncSelectionUI();
  loadShards();
  loadExistingExports();
}

init();

(() => {
  const $ = (id) => document.getElementById(id);
  const KEY_STORAGE = 'rad_ui_api_key';

  const state = {
    apiKey: localStorage.getItem(KEY_STORAGE) || '',
    authRequired: false,
    bootstrap: null,
    snap: null,
    modelsData: null,
    es: null,
    logLevel: 'all',
    logQuery: '',
    catalogQuery: '',
    chatHistory: [],
    chatBusy: false,
    fluxBusy: false,
    settingsDirty: false,
    matrixPhase: 0,
    rafId: 0,
  };

  function grabUrlKey() {
    const u = new URL(window.location.href);
    const k = u.searchParams.get('api_key');
    if (k) {
      state.apiKey = k;
      localStorage.setItem(KEY_STORAGE, k);
      u.searchParams.delete('api_key');
      window.history.replaceState({}, '', u.pathname + u.search + u.hash);
    }
  }

  function authHeaders(extra) {
    const h = Object.assign({}, extra || {});
    if (state.apiKey) {
      h['X-API-Key'] = state.apiKey;
      h['Authorization'] = 'Bearer ' + state.apiKey;
    }
    return h;
  }

  function withKey(url) {
    if (!state.apiKey) return url;
    const sep = url.includes('?') ? '&' : '?';
    return url + sep + 'api_key=' + encodeURIComponent(state.apiKey);
  }

  function esc(s) {
    return String(s == null ? '' : s)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function fmtNum(n) {
    if (n == null || isNaN(n)) return '0';
    if (n >= 1e6) return (n / 1e6).toFixed(2) + 'M';
    if (n >= 1e4) return (n / 1e3).toFixed(1) + 'K';
    return Math.round(n).toLocaleString();
  }

  function fmtBytes(b) {
    if (!b || b <= 0) return '0 B';
    const gb = b / (1024 ** 3);
    if (gb >= 1) return gb.toFixed(gb >= 10 ? 1 : 2) + ' GB';
    const mb = b / (1024 ** 2);
    return mb.toFixed(0) + ' MB';
  }

  function fmtMs(ms) {
    if (!ms || ms <= 0) return '--';
    if (ms >= 1000) return (ms / 1000).toFixed(2) + 's';
    return Math.round(ms) + 'ms';
  }

  function fmtTime(unixSec) {
    if (!unixSec) return '--:--:--';
    const d = new Date(unixSec * 1000);
    return d.toTimeString().slice(0, 8);
  }

  function fmtUptime(sec) {
    const s = Math.max(0, Math.floor(sec || 0));
    const h = Math.floor(s / 3600);
    const m = Math.floor((s % 3600) / 60);
    const r = s % 60;
    return [h, m, r].map((v) => String(v).padStart(2, '0')).join(':');
  }

  async function apiFetch(path, opts) {
    const o = Object.assign({}, opts || {});
    o.headers = authHeaders(o.headers);
    const res = await fetch(path, o);
    if (res.status === 401) {
      openAuthModal();
      throw new Error('unauthorized');
    }
    return res;
  }

  function openAuthModal(errMsg) {
    $('authModal').classList.remove('hidden');
    if (errMsg) {
      $('authErr').textContent = errMsg;
      $('authErr').classList.remove('hidden');
    } else {
      $('authErr').classList.add('hidden');
    }
    setTimeout(() => $('authKeyInput').focus(), 40);
  }

  function closeAuthModal() {
    $('authModal').classList.add('hidden');
    $('authErr').classList.add('hidden');
  }

  function setupTabs() {
    $('tabBar').addEventListener('click', (e) => {
      const btn = e.target.closest('.tab');
      if (!btn) return;
      const target = btn.dataset.tab;
      document.querySelectorAll('.tab').forEach((t) => t.classList.toggle('active', t === btn));
      document.querySelectorAll('.panel').forEach((p) => p.classList.toggle('active', p.id === 'tab-' + target));
      if (target === 'models' && !state.modelsData) {
        loadModels();
      }
      if (state.snap) {
        drawAllCharts(state.snap);
      }
    });
  }

  function setupCanvas(canvas) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(10, Math.floor(rect.width));
    const h = Math.max(10, Math.floor(rect.height));
    if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
      canvas.width = Math.floor(w * dpr);
      canvas.height = Math.floor(h * dpr);
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }

  function drawSparkline(canvasId, values, color, fillTop, unit) {
    const canvas = $(canvasId);
    if (!canvas) return;
    const { ctx, w, h } = setupCanvas(canvas);
    ctx.clearRect(0, 0, w, h);

    const padR = 40;
    const padT = 8;
    const padB = 8;
    const plotW = Math.max(20, w - padR);
    const plotH = Math.max(12, h - padT - padB);

    const maxRaw = values.reduce((m, v) => Math.max(m, v || 0), 0);
    const maxY = maxRaw > 0 ? maxRaw * 1.18 : 10;

    ctx.strokeStyle = 'rgba(30, 38, 51, 0.7)';
    ctx.lineWidth = 1;
    ctx.font = '10px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.fillStyle = '#616f82';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';

    [0, 0.5, 1].forEach((f) => {
      const y = padT + plotH * (1 - f);
      ctx.beginPath();
      ctx.moveTo(0, Math.round(y) + 0.5);
      ctx.lineTo(plotW, Math.round(y) + 0.5);
      ctx.stroke();
      const lblVal = maxY * f;
      const lbl = lblVal >= 1000 ? (lblVal / 1000).toFixed(1) + 'k' : lblVal >= 10 ? Math.round(lblVal) : lblVal.toFixed(1);
      ctx.fillText(String(lbl), w - 2, y);
    });

    if (!values.length) return;
    const n = values.length;
    const step = n > 1 ? plotW / (n - 1) : plotW;

    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const x = i * step;
      const y = padT + plotH * (1 - Math.min(1, (values[i] || 0) / maxY));
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }

    const grad = ctx.createLinearGradient(0, padT, 0, padT + plotH);
    grad.addColorStop(0, fillTop);
    grad.addColorStop(1, 'rgba(0,0,0,0)');

    ctx.strokeStyle = color;
    ctx.lineWidth = 1.8;
    ctx.stroke();

    ctx.lineTo((n - 1) * step, padT + plotH);
    ctx.lineTo(0, padT + plotH);
    ctx.closePath();
    ctx.fillStyle = grad;
    ctx.fill();

    const lastV = values[n - 1] || 0;
    if (lastV > 0) {
      const lx = (n - 1) * step;
      const ly = padT + plotH * (1 - Math.min(1, lastV / maxY));
      ctx.beginPath();
      ctx.arc(lx, ly, 3, 0, Math.PI * 2);
      ctx.fillStyle = color;
      ctx.fill();
    }
  }

  function drawEngineMatrix(snap) {
    const canvas = $('matrixCanvas');
    if (!canvas || !snap) return;
    const { ctx, w, h } = setupCanvas(canvas);
    ctx.clearRect(0, 0, w, h);

    const arch = (snap.model && snap.model.arch) || {};
    const kinds = Array.isArray(arch.layer_kinds) && arch.layer_kinds.length ? arch.layer_kinds : new Array(32).fill(1);
    const hasImg = !!(snap.image && snap.image.loaded);
    const phase = (snap.summary && snap.summary.phase) || 'idle';
    const busy = phase !== 'idle';
    const gpu0 = (snap.hardware && snap.hardware.gpus && snap.hardware.gpus[0]) || null;
    const util = gpu0 ? (gpu0.gpu_util_pct || 0) / 100 : 0;

    const imgStripH = hasImg ? 18 : 0;
    const gridH = h - imgStripH - (hasImg ? 6 : 0);
    const total = kinds.length;
    const cols = total >= 40 ? 10 : total >= 24 ? 8 : Math.max(4, total);
    const rows = Math.ceil(total / cols);
    const gap = 4;
    const cellW = Math.max(8, (w - gap * (cols - 1)) / cols);
    const cellH = Math.max(8, (gridH - gap * (rows - 1)) / rows);

    const t = state.matrixPhase;

    for (let i = 0; i < total; i++) {
      const c = i % cols;
      const r = Math.floor(i / cols);
      const x = c * (cellW + gap);
      const y = r * (cellH + gap);
      const k = kinds[i];
      const isAttn = k === 2 || k === 4;
      const isPle = k === 3 || k === 4;

      const wave = busy
        ? 0.45 + 0.55 * Math.pow(0.5 + 0.5 * Math.sin(t * 0.14 - i * 0.35), 2)
        : 0.22 + util * 0.45;

      const fill = isAttn
        ? 'rgba(56, 189, 248, ' + (0.16 + 0.52 * wave).toFixed(3) + ')'
        : 'rgba(52, 211, 153, ' + (0.14 + 0.48 * wave).toFixed(3) + ')';
      const stroke = isAttn
        ? 'rgba(56, 189, 248, ' + (0.35 + 0.4 * wave).toFixed(3) + ')'
        : 'rgba(52, 211, 153, ' + (0.28 + 0.35 * wave).toFixed(3) + ')';

      ctx.fillStyle = fill;
      ctx.strokeStyle = stroke;
      ctx.lineWidth = 1;
      roundRect(ctx, x + 0.5, y + 0.5, cellW - 1, cellH - 1, 3);
      ctx.fill();
      ctx.stroke();

      if (isPle) {
        ctx.fillStyle = '#fbbf24';
        ctx.beginPath();
        ctx.arc(x + cellW - 4.5, y + 4.5, 1.8, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    if (hasImg) {
      const sy = gridH + 6;
      const imgBusy = phase === 'imaging';
      const labelW = 112;
      ctx.fillStyle = 'rgba(167, 139, 250, 0.14)';
      ctx.strokeStyle = 'rgba(167, 139, 250, 0.42)';
      ctx.lineWidth = 1;
      roundRect(ctx, 0.5, sy + 0.5, labelW - 1, imgStripH - 1, 3);
      ctx.fill();
      ctx.stroke();
      ctx.font = '9.5px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.fillStyle = '#ddd6fe';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('FLUX.3 DiT + VAE', labelW / 2, sy + imgStripH / 2 + 0.5);

      const segs = 8;
      const startX = labelW + gap;
      const remW = Math.max(20, w - startX);
      const segW = (remW - gap * (segs - 1)) / segs;
      for (let i = 0; i < segs; i++) {
        const sx = startX + i * (segW + gap);
        const wv = imgBusy ? 0.45 + 0.55 * (0.5 + 0.5 * Math.sin(t * 0.18 - i * 0.5)) : 0.22;
        ctx.fillStyle = 'rgba(167, 139, 250, ' + (0.14 + 0.58 * wv).toFixed(3) + ')';
        ctx.strokeStyle = 'rgba(167, 139, 250, ' + (0.35 + 0.45 * wv).toFixed(3) + ')';
        roundRect(ctx, sx + 0.5, sy + 0.5, segW - 1, imgStripH - 1, 3);
        ctx.fill();
        ctx.stroke();
      }
    }
  }

  function roundRect(ctx, x, y, w, h, r) {
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.arcTo(x + w, y, x + w, y + h, r);
    ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r);
    ctx.arcTo(x, y, x + w, y, r);
    ctx.closePath();
  }

  function drawTokenBars(reqs) {
    const canvas = $('tokBarChart');
    if (!canvas) return;
    const { ctx, w, h } = setupCanvas(canvas);
    ctx.clearRect(0, 0, w, h);

    const llmReqs = (reqs || []).filter((r) => r.kind !== 'image').slice(0, 20).reverse();
    if (!llmReqs.length) {
      ctx.font = '11px -apple-system, BlinkMacSystemFont, sans-serif';
      ctx.fillStyle = '#616f82';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('Waiting for completed LLM requests', w / 2, h / 2);
      return;
    }
    const maxTot = llmReqs.reduce((m, r) => Math.max(m, (r.prompt_tokens || 0) + (r.output_tokens || 0)), 1);
    const padB = 12;
    const padT = 8;
    const plotH = h - padB - padT;
    const gap = 4;
    const barW = Math.max(6, Math.min(22, (w - gap * (llmReqs.length - 1)) / llmReqs.length));
    const startX = Math.max(0, w - (barW + gap) * llmReqs.length + gap);

    llmReqs.forEach((r, i) => {
      const x = startX + i * (barW + gap);
      const pH = ((r.prompt_tokens || 0) / maxTot) * plotH;
      const oH = ((r.output_tokens || 0) / maxTot) * plotH;
      const baseY = padT + plotH;

      ctx.fillStyle = 'rgba(56, 189, 248, 0.72)';
      ctx.fillRect(x, baseY - pH, barW, pH);
      ctx.fillStyle = 'rgba(52, 211, 153, 0.9)';
      ctx.fillRect(x, baseY - pH - oH, barW, Math.max(oH > 0 ? 2 : 0, oH));
    });
  }

  function drawAllCharts(snap) {
    const hist = snap.history || [];
    const decVals = hist.map((p) => p.decode_tps || 0);
    const ppVals = hist.map((p) => p.prefill_tps || 0);
    drawSparkline('decChart', decVals, '#34d399', 'rgba(52, 211, 153, 0.28)', 'tok/s');
    drawSparkline('ppChart', ppVals, '#38bdf8', 'rgba(56, 189, 248, 0.25)', 'tok/s');
    drawEngineMatrix(snap);
    drawTokenBars(snap.requests || []);
  }

  function renderTopAndHero(snap) {
    const m = snap.model || {};
    const sum = snap.summary || {};
    const cnt = snap.counters || {};
    const hw = snap.hardware || {};
    const gpu0 = (hw.gpus && hw.gpus[0]) || null;

    $('verPill').textContent = 'v' + (snap.version || '0.54');
    $('llmName').textContent = m.name || 'No LLM';
    $('kvPill').textContent = (m.kv_cache_mode || 'f16').toUpperCase() + ' · ' + fmtNum(m.max_ctx || 0);
    $('specPill').textContent = (m.spec_mode || 'none').toUpperCase();
    $('addrPill').textContent = ':' + (snap.api_port || 8088);

    if (m.image_model) {
      $('imgPill').classList.remove('hidden');
      $('imgName').textContent = m.image_model;
    } else {
      $('imgPill').classList.add('hidden');
    }

    const phase = sum.phase || 'idle';
    const sp = $('statusPill');
    sp.className = 'status-pill status-' + phase;
    $('statusText').textContent = phase.charAt(0).toUpperCase() + phase.slice(1);

    const decDisp = sum.display_decode_tps || 0;
    $('decVal').textContent = decDisp.toFixed(1);
    $('decPeak').textContent = 'PEAK ' + (sum.best_decode_tps || 0).toFixed(1);
    const actN = cnt.requests_active || 0;
    const specAvg = cnt.spec_avg_emit || 0;
    const specTxt = specAvg > 0 ? ' · ' + (m.spec_mode || 'spec').toUpperCase() + ' ' + specAvg.toFixed(2) + 'x' : '';
    $('decSub').textContent = actN > 0
      ? actN + ' active slot · live decode' + specTxt
      : (sum.last_decode_tps > 0 ? 'last request · ' + (m.max_seqs || 1) + ' slot ready' + specTxt : 'idle · ' + (m.max_seqs || 1) + ' slot ready');

    const ppDisp = sum.last_prefill_tps || 0;
    $('ppVal').textContent = Math.round(ppDisp).toLocaleString();
    $('ppPeak').textContent = 'PEAK ' + Math.round(sum.best_prefill_tps || 0).toLocaleString();
    if ((sum.last_prompt_tokens || 0) > 0) {
      const pct = Math.round(((sum.last_cached_tokens || 0) * 100) / sum.last_prompt_tokens);
      $('ppSub').textContent = fmtNum(sum.last_prompt_tokens) + ' tok in ' + fmtMs(sum.last_prefill_ms) + ' · ' + pct + '% cached';
    } else {
      $('ppSub').textContent = 'no prompts processed yet';
    }

    const arch = m.arch || {};
    if (arch.n_layer) {
      const moe = arch.n_expert ? ' · ' + arch.n_expert + 'x' + arch.n_expert_used + ' MoE' : '';
      const hyb = arch.n_linear_layers ? arch.n_linear_layers + ' GDN + ' + arch.n_attn_layers + ' QSA' : arch.n_layer + 'L';
      $('archSummary').textContent = hyb + moe;
    } else {
      $('archSummary').textContent = m.name || 'RAD Runtime';
    }

    if (gpu0) {
      $('gpuShortName').textContent = gpu0.name;
      const usedGb = gpu0.vram_used_bytes / (1024 ** 3);
      const totGb = gpu0.vram_total_bytes / (1024 ** 3);
      const pct = totGb > 0 ? Math.round((usedGb / totGb) * 100) : 0;
      $('vramSummary').textContent = usedGb.toFixed(1) + ' / ' + totGb.toFixed(1) + ' GB';
      $('msVram').textContent = pct + '%';
      $('msGpu').textContent = Math.round(gpu0.gpu_util_pct || 0) + '%';
      $('msTemp').textContent = gpu0.temp_c != null ? Math.round(gpu0.temp_c) + 'C' : '--';
      $('msPwr').textContent = gpu0.power_w != null ? Math.round(gpu0.power_w) + 'W' : '--';
    }

    $('cntReqs').textContent = String((snap.requests || []).length);
    $('cntSlots').textContent = String((snap.slots || []).length);
    $('cntLogs').textContent = String((snap.logs || []).length);

    $('sumUptime').textContent = 'UP ' + fmtUptime(sum.uptime_secs);
    $('kvBestDec').textContent = (sum.best_decode_tps || 0).toFixed(1) + ' tok/s';
    $('kvBestPp').textContent = Math.round(sum.best_prefill_tps || 0).toLocaleString() + ' tok/s';
    $('kvReqOk').textContent = fmtNum(cnt.requests_ok || 0);
    $('kvReqErr').textContent = fmtNum(cnt.requests_err || 0);
    $('kvPromptTot').textContent = fmtNum(cnt.prompt_tokens_total || 0);
    $('kvGenTot').textContent = fmtNum(cnt.generated_tokens_total || 0);
    $('kvCacheSaved').textContent = fmtNum(cnt.prefix_cache_tokens_saved_total || 0) + ' tok';
    $('kvSpecAvg').textContent = specAvg > 0 ? specAvg.toFixed(2) + 'x' : '--';

    const logs = snap.logs || [];
    const lastLog = logs.length ? logs[logs.length - 1] : null;
    if (lastLog) {
      $('sbTicker').textContent = '[' + lastLog.subsystem + '] ' + lastLog.message;
      $('sbDot').className = 'dot ' + (lastLog.level === 'error' ? 'dot-rose' : lastLog.level === 'warn' ? 'dot-amber' : 'dot-emerald');
    }
    $('sbReqs').textContent = 'REQ ' + fmtNum((cnt.requests_ok || 0) + ((snap.image && snap.image.images_generated) || 0));
    $('sbGen').textContent = 'GEN ' + fmtNum(cnt.generated_tokens_total || 0);
    $('sbImg').textContent = 'IMG ' + fmtNum((snap.image && snap.image.images_generated) || 0);
    $('sbUp').textContent = 'UP ' + fmtUptime(sum.uptime_secs);
  }

  function renderRequests(snap) {
    const reqs = snap.requests || [];
    const tb = $('reqTbody');
    if (!reqs.length) {
      tb.innerHTML = '<tr><td colspan="10" class="empty-cell">No completed requests yet. Use Playground &amp; FLUX.3 or send a request to :' + esc(snap.api_port || 8088) + '.</td></tr>';
      return;
    }
    tb.innerHTML = reqs.map((r) => {
      const isImg = r.kind === 'image';
      const cachePct = r.prompt_tokens > 0 ? Math.round((r.cached_tokens * 100) / r.prompt_tokens) + '%' : '--';
      return '<tr>'
        + '<td>' + esc(fmtTime(r.ts_unix)) + '</td>'
        + '<td class="val-hi">' + esc(r.id) + '</td>'
        + '<td><span class="tag ' + (isImg ? 'tag-image' : 'tag-llm') + '">' + (isImg ? 'FLUX.3' : 'LLM') + '</span></td>'
        + '<td class="num">' + (isImg ? '--' : fmtNum(r.prompt_tokens)) + '</td>'
        + '<td class="num">' + (isImg ? '--' : esc(cachePct)) + '</td>'
        + '<td class="num">' + (isImg ? esc(r.extra || '1 img') : fmtNum(r.output_tokens)) + '</td>'
        + '<td class="num">' + esc(fmtMs(r.ttft_ms)) + '</td>'
        + '<td class="num val-cy">' + (isImg ? '--' : Math.round(r.prefill_tps || 0).toLocaleString()) + '</td>'
        + '<td class="num val-em">' + (isImg ? '--' : (r.decode_tps || 0).toFixed(1)) + '</td>'
        + '<td class="num">' + esc(fmtMs(r.duration_ms)) + '</td>'
        + '</tr>';
    }).join('');
  }

  function renderSlots(snap) {
    const slots = snap.slots || [];
    const m = snap.model || {};
    const cnt = snap.counters || {};
    const sum = snap.summary || {};
    const img = snap.image || {};

    $('slotsMeta').textContent = fmtNum(m.max_ctx || 0) + ' max ctx · ' + (m.kv_cache_mode || 'f16').toUpperCase();
    $('slotsGrid').innerHTML = slots.map((s) => {
      const pct = s.ctx_limit > 0 ? Math.min(100, (s.ctx_used * 100) / s.ctx_limit) : 0;
      const busy = s.status !== 'idle';
      const tps = busy ? s.live_decode_tps : s.last_decode_tps;
      const cachePct = s.prompt_tokens > 0 ? Math.round((s.cached_tokens * 100) / s.prompt_tokens) : 0;
      const specAvg = s.spec_rounds > 0 ? (s.spec_accepted / s.spec_rounds).toFixed(2) + 'x' : '--';
      return '<div class="slot-card ' + (busy ? 'busy' : '') + '">'
        + '<div class="slot-top">'
        + '<strong>Slot ' + s.id + '</strong>'
        + '<span class="tag ' + (busy ? 'tag-active' : 'tag-idle') + '">' + esc(s.status) + '</span>'
        + '</div>'
        + '<div class="kv-grid">'
        + '<div class="kv-item"><span>Decode Speed</span><strong class="val-em">' + (tps || 0).toFixed(1) + ' tok/s</strong></div>'
        + '<div class="kv-item"><span>Last Prefill</span><strong class="val-cy">' + Math.round(s.last_prefill_tps || 0).toLocaleString() + ' tok/s</strong></div>'
        + '<div class="kv-item"><span>Prompt / Cache</span><strong>' + fmtNum(s.prompt_tokens) + ' (' + cachePct + '%)</strong></div>'
        + '<div class="kv-item"><span>Spec (' + esc(s.spec_mode) + ')</span><strong>' + specAvg + '</strong></div>'
        + '</div>'
        + '<div class="panel-sub">Context: ' + fmtNum(s.ctx_used) + ' / ' + fmtNum(s.ctx_limit) + ' (' + pct.toFixed(1) + '%)</div>'
        + '<div class="prog-track"><div class="prog-fill" style="width:' + Math.max(pct, s.ctx_used > 0 ? 1 : 0).toFixed(2) + '%"></div></div>'
        + '</div>';
    }).join('');

    $('kvFmtVal').textContent = (m.kv_cache_mode || 'f16').toUpperCase();
    $('pcEntries').textContent = String(sum.prefix_cache_entries || 0);
    $('pcHeld').textContent = fmtNum(sum.prefix_cache_tokens_held || 0) + ' tok';
    $('pcHits').textContent = fmtNum(cnt.prefix_cache_hits_total || 0);
    $('pcSaved').textContent = fmtNum(cnt.prefix_cache_tokens_saved_total || 0) + ' tok';
    $('pfChunk').textContent = String(m.prefill_chunk_size || 512);

    $('imgPipeStatus').textContent = img.loaded ? (img.status === 'generating' ? 'Generating' : 'Ready') : 'Disabled';
    $('fpModel').textContent = img.loaded ? img.model_id : 'Not loaded';
    $('fpCount').textContent = String(img.images_generated || 0);
    $('fpSize').textContent = img.images_generated > 0 ? img.width + 'x' + img.height + ' (' + img.steps + 'st)' : '--';
    $('fpTotal').textContent = img.last_total_ms > 0 ? (img.last_total_ms / 1000).toFixed(2) + 's' : '--';
    $('fpSplit').textContent = img.last_total_ms > 0
      ? Math.round(img.last_text_ms) + ' / ' + Math.round(img.last_denoise_ms) + ' / ' + Math.round(img.last_vae_ms) + ' ms'
      : '--';
    $('fpSeed').textContent = img.last_seed ? String(img.last_seed) : '--';

    if (img.last_url) {
      $('fpThumbWrap').classList.remove('hidden');
      const url = withKey(img.last_url);
      if ($('fpThumb').dataset.src !== url) {
        $('fpThumb').dataset.src = url;
        $('fpThumb').src = url;
      }
    }
  }

  function renderHardware(snap) {
    const hw = snap.hardware || {};
    const m = snap.model || {};
    const arch = m.arch || {};

    $('hwBackend').textContent = hw.backend || 'Native';
    $('hwCpu').textContent = hw.cpu_model || '--';
    $('hwCpuUtil').textContent = (hw.cpu_cores || 0) + ' cores · ' + (hw.cpu_util_pct || 0).toFixed(1) + '%';
    $('hwRam').textContent = fmtBytes(hw.ram_used_bytes) + ' / ' + fmtBytes(hw.ram_total_bytes);
    $('hwOs').textContent = hw.os_arch || '--';
    $('hwArchName').textContent = arch.arch_name || m.name || '--';

    const gpus = hw.gpus || [];
    $('gpuGrid').innerHTML = gpus.length ? gpus.map((g) => {
      const pct = g.vram_total_bytes > 0 ? (g.vram_used_bytes * 100) / g.vram_total_bytes : 0;
      return '<div class="card">'
        + '<div class="gpu-card-head">'
        + '<span class="gpu-name">' + esc(g.name) + '</span>'
        + '<span class="ver-pill">' + esc(g.card) + ' · ' + esc(g.vendor) + '</span>'
        + '</div>'
        + '<div class="panel-sub" style="margin-bottom:6px">VRAM: ' + fmtBytes(g.vram_used_bytes) + ' / ' + fmtBytes(g.vram_total_bytes) + ' (' + pct.toFixed(1) + '%)</div>'
        + '<div class="prog-track"><div class="prog-fill vram" style="width:' + Math.min(100, pct).toFixed(1) + '%"></div></div>'
        + '<div class="gpu-metrics">'
        + '<div class="kv-item"><span>Utilization</span><strong>' + Math.round(g.gpu_util_pct || 0) + '%</strong></div>'
        + '<div class="kv-item"><span>Edge Temp</span><strong>' + (g.temp_c != null ? g.temp_c.toFixed(1) + ' C' : '--') + '</strong></div>'
        + '<div class="kv-item"><span>Junction</span><strong>' + (g.junction_temp_c != null ? g.junction_temp_c.toFixed(1) + ' C' : '--') + '</strong></div>'
        + '<div class="kv-item"><span>Power</span><strong>' + (g.power_w != null ? g.power_w.toFixed(1) + ' W' : '--') + '</strong></div>'
        + '<div class="kv-item"><span>Core Clock</span><strong>' + (g.sclk_mhz != null ? g.sclk_mhz + ' MHz' : '--') + '</strong></div>'
        + '<div class="kv-item"><span>Mem Clock</span><strong>' + (g.mclk_mhz != null ? g.mclk_mhz + ' MHz' : '--') + '</strong></div>'
        + '</div>'
        + '</div>';
    }).join('') : '<div class="card"><span class="panel-sub">No GPU hardware telemetry detected on this host.</span></div>';

    const chips = [
      'Backend: ' + (hw.backend || 'Native'),
      'KV Cache: ' + (m.kv_cache_mode || 'f16').toUpperCase(),
      'Max Ctx: ' + fmtNum(m.max_ctx || 0),
      'Speculative: ' + (m.spec_mode || 'none').toUpperCase(),
      'Prefix Cache: Active',
    ];
    if (arch.n_linear_layers) chips.push('GDN Linear: ' + arch.n_linear_layers + 'L');
    if (arch.n_attn_layers) chips.push('QSA Attention: ' + arch.n_attn_layers + 'L');
    if (arch.n_expert) chips.push('MoE: ' + arch.n_expert + 'x' + arch.n_expert_used);
    if (arch.hc_mult > 1) chips.push('Hyper-Conn: ' + arch.hc_mult + '-stream');
    if (arch.n_ple_layers) chips.push('PLE: ' + arch.n_ple_layers + 'L');
    if (arch.n_mtp_layers) chips.push('MTP Heads: ' + arch.n_mtp_layers);
    if (m.image_model) chips.push('Image: ' + m.image_model);
    $('featureChips').innerHTML = chips.map((c) => '<span class="fchip">' + esc(c) + '</span>').join('');
  }

  function renderSettings(snap) {
    const s = snap.settings;
    if (s && !state.settingsDirty) {
      $('setOverrideSampling').checked = !!s.override_sampling;
      $('setTemp').value = Number(s.default_temperature).toFixed(2);
      $('setTopP').value = Number(s.default_top_p).toFixed(2);
      $('setTopK').value = s.default_top_k;
      $('setMaxTok').value = s.default_max_tokens;
      $('setThinking').checked = !!s.default_thinking;
      $('setSpec').checked = !!s.spec_enabled;
      $('setPrefixCache').checked = !!s.prefix_cache_enabled;
      $('setMtpDepth').value = s.mtp_depth;
      $('setFluxSteps').value = s.flux_default_steps;
      $('setFluxW').value = s.flux_default_width;
      $('setFluxH').value = s.flux_default_height;
    }

    const host = window.location.hostname || '127.0.0.1';
    const port = snap.api_port || 8088;
    const base = 'http://' + host + ':' + port;
    const model = (snap.model && snap.model.name) || 'qwen4-35b-a3b';
    const authLine = state.authRequired ? '  -H "Authorization: Bearer $RAD_API_KEY" \\\n' : '';
    $('snippetPort').textContent = base;

    $('snipChat').textContent = 'curl ' + base + '/v1/chat/completions \\\n'
      + '  -H "Content-Type: application/json" \\\n'
      + authLine
      + '  -d \'{"model":"' + model + '","messages":[{"role":"user","content":"Explain GDN vs QSA."}],"stream":true}\'';

    $('snipAnthropic').textContent = 'curl ' + base + '/v1/messages \\\n'
      + '  -H "Content-Type: application/json" \\\n'
      + (state.authRequired ? '  -H "x-api-key: $RAD_API_KEY" \\\n' : '')
      + '  -d \'{"model":"' + model + '","max_tokens":1024,"messages":[{"role":"user","content":"Hello RAD!"}]}\'';

    $('snipFlux').textContent = 'curl ' + base + '/v1/images/generations \\\n'
      + '  -H "Content-Type: application/json" \\\n'
      + authLine
      + '  -d \'{"prompt":"Obsidian glass datacenter at dusk, architectural lighting","size":"1024x1024","steps":16}\'';
  }

  function renderLogs(snap) {
    const logs = (snap.logs || []).slice().reverse();
    const q = state.logQuery.trim().toLowerCase();
    const filtered = logs.filter((l) => {
      if (state.logLevel !== 'all' && l.level !== state.logLevel) return false;
      if (q && !(l.message.toLowerCase().includes(q) || l.subsystem.toLowerCase().includes(q))) return false;
      return true;
    });
    const el = $('logList');
    if (!filtered.length) {
      el.innerHTML = '<div class="empty-cell">No log events match the current filter.</div>';
      return;
    }
    el.innerHTML = filtered.map((l) => {
      const cls = l.level === 'error' ? 'log-error' : l.level === 'warn' ? 'log-warn' : 'log-info';
      return '<div class="log-row">'
        + '<span class="log-ts">' + esc(fmtTime(l.ts_unix)) + '</span>'
        + '<span class="' + cls + '">' + esc(l.level.toUpperCase()) + '</span>'
        + '<span class="log-sub">' + esc(l.subsystem) + '</span>'
        + '<span class="log-msg">' + esc(l.message) + '</span>'
        + '</div>';
    }).join('');
  }

  async function loadModels() {
    try {
      const res = await apiFetch('/api/ui/models');
      const data = await res.json();
      state.modelsData = data;
      renderModels(data);
    } catch (_) {}
  }

  function renderModels(data) {
    if (!data) return;
    const local = data.local || [];
    const catalog = data.catalog || [];
    $('cntModels').textContent = String(local.length);
    $('modelsDirPath').textContent = data.models_dir || 'Auto-detect unavailable';

    const loaded = [];
    if (data.loaded && data.loaded.llm) {
      const l = data.loaded.llm;
      loaded.push('<div class="loaded-card">'
        + '<div class="slot-top"><h4>' + esc(l.name) + '</h4><span class="tag tag-active">LLM ACTIVE</span></div>'
        + '<div class="path">' + esc(l.path) + '</div>'
        + '<div class="panel-sub">Arch: ' + esc(l.arch || 'native') + ' · Ctx: ' + fmtNum(l.max_ctx) + ' · KV: ' + esc((l.kv_cache || 'f16').toUpperCase()) + ' · Spec: ' + esc((l.spec_mode || 'none').toUpperCase()) + '</div>'
        + '</div>');
    }
    if (data.loaded && data.loaded.image) {
      const im = data.loaded.image;
      loaded.push('<div class="loaded-card">'
        + '<div class="slot-top"><h4>' + esc(im.name) + '</h4><span class="tag tag-image">IMAGE ACTIVE</span></div>'
        + '<div class="path">' + esc(im.path || '') + '</div>'
        + '<div class="panel-sub">OpenAI /v1/images/generations · fal.ai · ComfyUI compatible</div>'
        + '</div>');
    }
    $('loadedModelsGrid').innerHTML = loaded.join('') || '<div class="panel-sub">No active models loaded.</div>';

    $('localModelsTbody').innerHTML = local.length ? local.map((m) => {
      const tagCls = m.modality === 'image' ? 'tag-image' : m.modality === 'drafter' ? 'tag-drafter' : m.modality === 'video' ? 'tag-video' : 'tag-llm';
      const cmd = m.modality === 'image'
        ? 'rad serve --image-model "' + m.path + '" --ui'
        : 'rad serve -m "' + m.path + '" --ui';
      return '<tr>'
        + '<td class="val-hi">' + esc(m.name) + '</td>'
        + '<td><span class="tag ' + tagCls + '">' + esc(m.modality) + '</span></td>'
        + '<td>' + esc(m.kind.toUpperCase()) + '</td>'
        + '<td class="num">' + esc(fmtBytes(m.size_bytes)) + '</td>'
        + '<td><span class="tag ' + (m.active ? 'tag-active' : 'tag-idle') + '">' + (m.active ? 'Loaded' : 'On Disk') + '</span></td>'
        + '<td><button class="btn-xs copy-cmd" data-cmd="' + esc(cmd) + '">Copy CLI</button></td>'
        + '</tr>';
    }).join('') : '<tr><td colspan="6" class="empty-cell">No local models found in directory.</td></tr>';

    renderCatalogTable(catalog);
  }

  function renderCatalogTable(catalog) {
    const q = state.catalogQuery.trim().toLowerCase();
    const list = (catalog || []).filter((c) => {
      if (!q) return true;
      return c.name.toLowerCase().includes(q)
        || c.repo.toLowerCase().includes(q)
        || c.description.toLowerCase().includes(q);
    });
    $('catalogTbody').innerHTML = list.map((c) => {
      const tagCls = c.modality === 'image' ? 'tag-image' : c.modality === 'video' ? 'tag-video' : 'tag-llm';
      return '<tr>'
        + '<td class="val-hi">' + esc(c.name) + '</td>'
        + '<td><span class="tag ' + tagCls + '">' + esc(c.modality) + '</span></td>'
        + '<td>' + esc(c.repo) + '</td>'
        + '<td style="white-space:normal;max-width:420px">' + esc(c.description) + '</td>'
        + '<td><button class="btn-xs copy-cmd" data-cmd="rad pull ' + esc(c.name) + '">Copy pull</button></td>'
        + '</tr>';
    }).join('');
  }

  function applySnapshot(snap) {
    state.snap = snap;
    renderTopAndHero(snap);
    renderRequests(snap);
    renderSlots(snap);
    renderHardware(snap);
    renderSettings(snap);
    renderLogs(snap);
    drawAllCharts(snap);
    ensureMatrixLoop(snap);
  }

  function ensureMatrixLoop(snap) {
    const busy = snap && snap.summary && snap.summary.phase && snap.summary.phase !== 'idle';
    if (busy && !state.rafId) {
      const step = () => {
        state.matrixPhase += 1;
        if (state.snap) drawEngineMatrix(state.snap);
        const stillBusy = state.snap && state.snap.summary && state.snap.summary.phase !== 'idle';
        if (stillBusy) {
          state.rafId = requestAnimationFrame(step);
        } else {
          state.rafId = 0;
        }
      };
      state.rafId = requestAnimationFrame(step);
    }
  }

  function connectSse() {
    if (state.es) {
      state.es.close();
      state.es = null;
    }
    const url = withKey('/api/ui/events');
    const es = new EventSource(url);
    state.es = es;
    $('sbConn').textContent = 'SSE LIVE';
    $('sbConn').style.color = 'var(--emerald)';
    es.addEventListener('telemetry', (ev) => {
      try {
        const snap = JSON.parse(ev.data);
        applySnapshot(snap);
      } catch (_) {}
    });
    es.onerror = () => {
      $('sbConn').textContent = 'RECONNECTING';
      $('sbConn').style.color = 'var(--amber)';
    };
  }

  async function sendChat() {
    if (state.chatBusy) return;
    const inp = $('chatInput');
    const text = inp.value.trim();
    if (!text) return;
    inp.value = '';
    state.chatBusy = true;
    $('btnSendChat').disabled = true;

    const feed = $('chatFeed');
    const empty = feed.querySelector('.chat-empty');
    if (empty) empty.remove();

    state.chatHistory.push({ role: 'user', content: text });
    const uDiv = document.createElement('div');
    uDiv.className = 'msg msg-user';
    uDiv.textContent = text;
    feed.appendChild(uDiv);

    const aDiv = document.createElement('div');
    aDiv.className = 'msg msg-assistant';
    const thinkEl = document.createElement('div');
    thinkEl.className = 'msg-think hidden';
    const bodyEl = document.createElement('div');
    const metaEl = document.createElement('div');
    metaEl.className = 'msg-meta';
    metaEl.textContent = 'Prefilling...';
    aDiv.appendChild(thinkEl);
    aDiv.appendChild(bodyEl);
    aDiv.appendChild(metaEl);
    feed.appendChild(aDiv);
    feed.scrollTop = feed.scrollHeight;

    const model = (state.snap && state.snap.model && state.snap.model.name) || 'qwen4-35b-a3b';
    const t0 = performance.now();
    let firstTokAt = 0;
    let tokCount = 0;
    let fullText = '';
    let fullThink = '';

    try {
      const res = await apiFetch('/v1/chat/completions', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          model,
          messages: state.chatHistory,
          stream: true,
          stream_options: { include_usage: true },
          temperature: parseFloat($('chatTemp').value) || 0.0,
          max_tokens: parseInt($('chatMaxTok').value, 10) || 512,
          chat_template_kwargs: { enable_thinking: $('chatThink').checked },
        }),
      });
      if (!res.ok) {
        const err = await res.text();
        throw new Error(err || ('HTTP ' + res.status));
      }
      const reader = res.body.getReader();
      const dec = new TextDecoder();
      let buf = '';
      let usage = null;
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        const lines = buf.split('\n');
        buf = lines.pop() || '';
        for (const raw of lines) {
          const line = raw.trim();
          if (!line.startsWith('data:')) continue;
          const payload = line.slice(5).trim();
          if (payload === '[DONE]') continue;
          try {
            const obj = JSON.parse(payload);
            if (obj.usage) usage = obj.usage;
            const ch = obj.choices && obj.choices[0];
            const d = ch && ch.delta;
            if (d) {
              if (d.reasoning_content) {
                if (!firstTokAt) firstTokAt = performance.now();
                tokCount += 1;
                fullThink += d.reasoning_content;
                thinkEl.classList.remove('hidden');
                thinkEl.textContent = fullThink;
              }
              if (d.content) {
                if (!firstTokAt) firstTokAt = performance.now();
                tokCount += 1;
                fullText += d.content;
                bodyEl.textContent = fullText;
              }
              const elapsedS = Math.max(0.01, (performance.now() - (firstTokAt || t0)) / 1000);
              metaEl.textContent = tokCount + ' chunks · ' + (tokCount / elapsedS).toFixed(1) + ' tok/s';
              feed.scrollTop = feed.scrollHeight;
            }
          } catch (_) {}
        }
      }
      const totalMs = performance.now() - t0;
      const ttft = firstTokAt ? firstTokAt - t0 : totalMs;
      const outTok = (usage && usage.completion_tokens) || tokCount;
      const genS = Math.max(0.005, (performance.now() - (firstTokAt || t0)) / 1000);
      metaEl.textContent = outTok + ' tok · ' + (outTok / genS).toFixed(1) + ' tok/s · TTFT ' + Math.round(ttft) + 'ms';
      state.chatHistory.push({ role: 'assistant', content: fullText });
    } catch (e) {
      bodyEl.textContent = 'Error: ' + e.message;
      metaEl.textContent = 'Failed';
      metaEl.style.color = 'var(--rose)';
    } finally {
      state.chatBusy = false;
      $('btnSendChat').disabled = false;
    }
  }

  async function generateFlux() {
    if (state.fluxBusy) return;
    const prompt = $('fluxPrompt').value.trim();
    if (!prompt) return;
    state.fluxBusy = true;
    $('btnGenFlux').disabled = true;
    $('fluxStudioMeta').textContent = 'Generating...';
    $('fluxTimingLine').textContent = 'Running FLUX.3 Klein pipeline...';
    try {
      const seedRaw = $('fluxSeed').value.trim();
      const body = {
        prompt,
        size: $('fluxSize').value,
        steps: parseInt($('fluxSteps').value, 10) || 16,
        response_format: 'url',
      };
      if (seedRaw !== '') body.seed = parseInt(seedRaw, 10);
      const res = await apiFetch('/v1/images/generations', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      const data = await res.json();
      if (!res.ok) throw new Error((data.error && data.error.message) || 'Image generation failed');
      const item = data.data && data.data[0];
      const tm = data.timings || {};
      if (item && item.url) {
        const imgUrl = withKey(item.url);
        $('fluxPlaceholder').classList.add('hidden');
        $('fluxPreview').src = imgUrl;
        $('fluxPreview').classList.remove('hidden');
        $('fluxDownload').href = imgUrl;
        $('fluxDownload').classList.remove('hidden');
      }
      $('fluxStudioMeta').textContent = (tm.width || 1024) + 'x' + (tm.height || 1024) + ' · seed ' + (tm.seed || '--');
      $('fluxTimingLine').textContent = 'Total ' + ((tm.total_ms || 0) / 1000).toFixed(2) + 's (TE ' + Math.round(tm.text_ms || 0) + 'ms · DiT ' + Math.round(tm.denoise_ms || 0) + 'ms · VAE ' + Math.round(tm.vae_ms || 0) + 'ms)';
    } catch (e) {
      $('fluxStudioMeta').textContent = 'Error';
      $('fluxTimingLine').textContent = e.message;
    } finally {
      state.fluxBusy = false;
      $('btnGenFlux').disabled = false;
    }
  }

  function wireControls() {
    const flushFn = async () => {
      try {
        await apiFetch('/api/ui/cache/clear', { method: 'POST' });
      } catch (_) {}
    };
    $('btnFlushCache').addEventListener('click', flushFn);
    $('btnFlushCache2').addEventListener('click', flushFn);
    $('btnSettingsFlush').addEventListener('click', flushFn);

    $('btnResetStats').addEventListener('click', async () => {
      try {
        await apiFetch('/api/ui/stats/reset', { method: 'POST' });
      } catch (_) {}
    });

    $('btnAuthKey').addEventListener('click', () => openAuthModal());

    $('authForm').addEventListener('submit', async (e) => {
      e.preventDefault();
      const k = $('authKeyInput').value.trim();
      if (!k) return;
      state.apiKey = k;
      try {
        const res = await fetch('/api/ui/snapshot', { headers: authHeaders() });
        if (!res.ok) {
          state.apiKey = '';
          openAuthModal('Invalid API key.');
          return;
        }
        localStorage.setItem(KEY_STORAGE, k);
        closeAuthModal();
        const snap = await res.json();
        applySnapshot(snap);
        loadModels();
        connectSse();
      } catch (_) {
        openAuthModal('Connection error.');
      }
    });

    $('btnSendChat').addEventListener('click', sendChat);
    $('chatInput').addEventListener('keydown', (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
        e.preventDefault();
        sendChat();
      }
    });
    $('btnClearChat').addEventListener('click', () => {
      state.chatHistory = [];
      $('chatFeed').innerHTML = '<div class="chat-empty">Conversation cleared.</div>';
    });

    $('btnGenFlux').addEventListener('click', generateFlux);
    $('btnRefreshModels').addEventListener('click', loadModels);
    $('catalogFilter').addEventListener('input', (e) => {
      state.catalogQuery = e.target.value;
      if (state.modelsData) renderCatalogTable(state.modelsData.catalog);
    });

    document.querySelector('.log-filters').addEventListener('click', (e) => {
      const chip = e.target.closest('.chip');
      if (!chip) return;
      state.logLevel = chip.dataset.lvl;
      document.querySelectorAll('.log-filters .chip').forEach((c) => c.classList.toggle('active', c === chip));
      if (state.snap) renderLogs(state.snap);
    });
    $('logSearch').addEventListener('input', (e) => {
      state.logQuery = e.target.value;
      if (state.snap) renderLogs(state.snap);
    });

    $('settingsForm').addEventListener('input', () => {
      state.settingsDirty = true;
      $('settingsSavedMsg').textContent = 'Unsaved changes';
    });
    $('settingsForm').addEventListener('submit', async (e) => {
      e.preventDefault();
      const body = {
        override_sampling: $('setOverrideSampling').checked,
        default_temperature: parseFloat($('setTemp').value) || 0.0,
        default_top_p: parseFloat($('setTopP').value) || 0.95,
        default_top_k: parseInt($('setTopK').value, 10) || 0,
        default_max_tokens: parseInt($('setMaxTok').value, 10) || 4096,
        default_thinking: $('setThinking').checked,
        spec_enabled: $('setSpec').checked,
        mtp_depth: parseInt($('setMtpDepth').value, 10) || 0,
        prefix_cache_enabled: $('setPrefixCache').checked,
        flux_default_steps: parseInt($('setFluxSteps').value, 10) || 16,
        flux_default_width: parseInt($('setFluxW').value, 10) || 1024,
        flux_default_height: parseInt($('setFluxH').value, 10) || 1024,
      };
      try {
        const res = await apiFetch('/api/ui/settings', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
        });
        if (res.ok) {
          state.settingsDirty = false;
          $('settingsSavedMsg').textContent = 'Saved live';
        }
      } catch (_) {
        $('settingsSavedMsg').textContent = 'Save failed';
      }
    });

    document.body.addEventListener('click', (e) => {
      const btn = e.target.closest('.copy-btn');
      if (btn) {
        const el = $(btn.dataset.copy);
        if (el && navigator.clipboard) {
          navigator.clipboard.writeText(el.textContent);
          btn.textContent = 'Copied';
          setTimeout(() => { btn.textContent = 'Copy'; }, 1200);
        }
        return;
      }
      const cbtn = e.target.closest('.copy-cmd');
      if (cbtn && navigator.clipboard) {
        navigator.clipboard.writeText(cbtn.dataset.cmd || '');
        const prev = cbtn.textContent;
        cbtn.textContent = 'Copied';
        setTimeout(() => { cbtn.textContent = prev; }, 1200);
      }
    });

    window.addEventListener('resize', () => {
      if (state.snap) drawAllCharts(state.snap);
    });
  }

  async function init() {
    grabUrlKey();
    setupTabs();
    wireControls();
    try {
      const bres = await fetch('/api/ui/bootstrap');
      const boot = await bres.json();
      state.bootstrap = boot;
      state.authRequired = !!boot.auth_required;
      $('verPill').textContent = 'v' + (boot.version || '0.54');
      $('llmName').textContent = boot.model_name || 'No LLM';
      $('kvPill').textContent = (boot.kv_cache_mode || 'f16').toUpperCase() + ' · ' + fmtNum(boot.max_ctx || 0);
      $('specPill').textContent = (boot.spec_mode || 'none').toUpperCase();
      $('addrPill').textContent = ':' + (boot.api_port || 8088);
      if (boot.image_model) {
        $('imgPill').classList.remove('hidden');
        $('imgName').textContent = boot.image_model;
      }
      if (state.authRequired) {
        $('btnAuthKey').classList.remove('hidden');
      }
      const sres = await fetch('/api/ui/snapshot', { headers: authHeaders() });
      if (sres.status === 401) {
        openAuthModal();
        return;
      }
      const snap = await sres.json();
      applySnapshot(snap);
      loadModels();
      connectSse();
    } catch (e) {
      $('sbTicker').textContent = 'Failed to connect: ' + e.message;
    }
  }

  init();
})();

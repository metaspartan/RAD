(() => {
  const $ = (id) => document.getElementById(id);
  const KEY_STORAGE = 'rad_ui_api_key';
  const SESSION_STORAGE = 'rad_ui_session';

  const state = {
    apiKey: localStorage.getItem(KEY_STORAGE) || '',
    sessionToken: sessionStorage.getItem(SESSION_STORAGE) || '',
    theme: localStorage.getItem('rad_ui_theme') || 'dark',
    hudCollapsed: localStorage.getItem('rad_ui_hud_collapsed') === '1',
    chatRailOpen: localStorage.getItem('rad_ui_chat_rail') !== '0',
    chatFocus: false,
    reqFilterKind: 'all',
    reqQuery: '',
    selectedReqId: null,
    snipClientTab: 'openai',
    chatTurnSpark: [],
    lastChatMetrics: null,
    benchBusy: false,
    benchAbort: null,
    benchHistory: [],
    benchScore: { solo: null, prefix: null, conc: null },
    authRequired: false,
    uiPasswordSet: false,
    security: null,
    revealedKeys: new Set(),
    bootstrap: null,
    snap: null,
    modelsData: null,
    es: null,
    logLevel: 'all',
    logQuery: '',
    localModFilter: 'all',
    localModelQuery: '',
    catalogModFilter: 'all',
    catalogQuery: '',
    chatHistory: [],
    chatBusy: false,
    chatAbort: null,
    fluxBusy: false,
    audioBusy: false,
    switchingTarget: null,
    settingsDirty: false,
    matrixPhase: 0,
    hoverCol: -1,
    rafId: 0,
    cellSeeds: null,
  };

  function showToast(msg, kind) {
    const wrap = $('toastWrap');
    if (!wrap) return;
    const el = document.createElement('div');
    el.className = 'toast' + (kind === 'warn' ? ' toast-warn' : kind === 'err' ? ' toast-err' : '');
    el.textContent = msg;
    wrap.appendChild(el);
    requestAnimationFrame(() => el.classList.add('show'));
    setTimeout(() => {
      el.classList.remove('show');
      setTimeout(() => el.remove(), 200);
    }, 2600);
  }

  function fmtShortDur(secs) {
    const s = Math.max(0, Math.round(secs || 0));
    if (s >= 3600) {
      const h = Math.floor(s / 3600);
      const m = Math.floor((s % 3600) / 60);
      return m > 0 ? (h + 'h ' + m + 'm') : (h + 'h');
    }
    if (s >= 60) {
      const m = Math.floor(s / 60);
      const rem = s % 60;
      return rem > 0 ? (m + 'm ' + rem + 's') : (m + 'm');
    }
    return s + 's';
  }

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
    if (state.sessionToken) {
      h['X-RAD-Session'] = state.sessionToken;
    }
    if (state.apiKey) {
      h['X-API-Key'] = state.apiKey;
      h['Authorization'] = 'Bearer ' + state.apiKey;
    }
    return h;
  }

  function withKey(url) {
    const tok = state.sessionToken || state.apiKey;
    if (!tok) return url;
    const sep = url.includes('?') ? '&' : '?';
    return url + sep + 'api_key=' + encodeURIComponent(tok);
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
    if (n >= 1e6) return (n / 1e6).toFixed(2).replace(/\.00$/, '') + 'M';
    if (n >= 1e4) return (n / 1e3).toFixed(1) + 'K';
    return Math.round(n).toLocaleString();
  }

  function fmtBytes(b) {
    if (!b || b <= 0) return '0 B';
    const gb = b / (1024 ** 3);
    if (gb >= 1) return gb.toFixed(gb >= 10 ? 1 : 2) + ' GB';
    return (b / (1024 ** 2)).toFixed(0) + ' MB';
  }

  function fmtMs(ms) {
    if (!ms || ms <= 0) return '--';
    if (ms >= 1000) return (ms / 1000).toFixed(2) + 's';
    return Math.round(ms) + 'ms';
  }

  function fmtTime(unixSec) {
    if (!unixSec) return '--:--:--';
    return new Date(unixSec * 1000).toTimeString().slice(0, 8);
  }

  function fmtUptime(sec) {
    const s = Math.max(0, Math.floor(sec || 0));
    const h = Math.floor(s / 3600);
    const m = Math.floor((s % 3600) / 60);
    const r = s % 60;
    return [h, m, r].map((v) => String(v).padStart(2, '0')).join(':');
  }

  function hashSeed(n) {
    let x = (n + 0x9e3779b9) >>> 0;
    x = Math.imul(x ^ (x >>> 16), 0x85ebca6b) >>> 0;
    x = Math.imul(x ^ (x >>> 13), 0xc2b2ae35) >>> 0;
    return ((x ^ (x >>> 16)) >>> 0) / 4294967296;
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
    const isPwd = !!state.uiPasswordSet;
    if ($('authTitle')) $('authTitle').textContent = isPwd ? 'RAD WEB UI LOCKED' : 'RAD CONSOLE AUTH';
    if ($('authBadge')) $('authBadge').textContent = isPwd ? 'password' : '--api-key';
    if ($('authCopy')) {
      $('authCopy').textContent = isPwd
        ? 'Enter your Web UI password to unlock live telemetry, API keys, and playground controls.'
        : 'Enter your RAD API key to unlock live telemetry, runtime settings, and playground endpoints.';
    }
    if ($('authKeyInput')) {
      $('authKeyInput').placeholder = isPwd ? 'Web UI password' : 'API key';
    }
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
      if ((target === 'models' || target === 'studio' || target === 'realtime' || target === 'audio' || target === 'video' || target === '3d') && !state.modelsData) {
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

  function niceCeiling(v) {
    if (v <= 0) return 100;
    const mag = Math.pow(10, Math.floor(Math.log10(v)));
    const norm = v / mag;
    if (norm <= 1.2) return 1.5 * mag;
    if (norm <= 2) return 2.5 * mag;
    if (norm <= 4) return 5 * mag;
    if (norm <= 8) return 10 * mag;
    return 12 * mag;
  }

  function drawSparkline(canvasId, values, activeColor, idleColor, fillRgba, isActive) {
    const canvas = $(canvasId);
    if (!canvas) return;
    const { ctx, w, h } = setupCanvas(canvas);
    ctx.clearRect(0, 0, w, h);

    const padT = 18;
    const padB = 4;
    const plotW = w;
    const plotH = Math.max(16, h - padT - padB);
    const baseY = padT + plotH;

    const maxRaw = values.reduce((m, v) => Math.max(m, v || 0), 0);
    const maxY = niceCeiling(maxRaw);

    const midY = Math.round(padT + plotH * 0.5) + 0.5;
    ctx.save();
    ctx.setLineDash([2, 4]);
    ctx.strokeStyle = 'rgba(82, 89, 101, 0.25)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, midY);
    ctx.lineTo(plotW, midY);
    ctx.stroke();
    ctx.restore();

    ctx.strokeStyle = getComputedStyle(document.documentElement).getPropertyValue('--line').trim() || '#1c2026';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, Math.round(baseY) + 0.5);
    ctx.lineTo(plotW, Math.round(baseY) + 0.5);
    ctx.stroke();

    const lbl = maxY >= 1000 ? (maxY / 1000).toFixed(maxY >= 10000 ? 0 : 1) + 'k' : String(Math.round(maxY));
    ctx.font = '10px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.fillStyle = getComputedStyle(document.documentElement).getPropertyValue('--ink-3').trim() || '#626c7a';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'top';
    ctx.fillText(lbl, plotW, 2);

    if (!values.length) return;
    const pts = values.slice(-180);
    const slots = Math.max(pts.length, 60);
    const step = plotW / (slots - 1);
    const offset = slots - pts.length;
    const stroke = isActive ? activeColor : idleColor;

    ctx.save();
    ctx.beginPath();
    for (let i = 0; i < pts.length; i++) {
      const x = (offset + i) * step;
      const v = Math.max(0, pts[i] || 0);
      const y = baseY - Math.min(1, v / maxY) * plotH;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = stroke;
    ctx.lineWidth = isActive ? 2.0 : 1.5;
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    if (isActive) {
      ctx.shadowColor = activeColor;
      ctx.shadowBlur = 10;
    }
    ctx.stroke();
    ctx.restore();

    ctx.beginPath();
    for (let i = 0; i < pts.length; i++) {
      const x = (offset + i) * step;
      const v = Math.max(0, pts[i] || 0);
      const y = baseY - Math.min(1, v / maxY) * plotH;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.lineTo((offset + pts.length - 1) * step, baseY);
    ctx.lineTo(offset * step, baseY);
    ctx.closePath();
    const grad = ctx.createLinearGradient(0, padT, 0, baseY);
    grad.addColorStop(0, fillRgba);
    grad.addColorStop(1, 'rgba(0,0,0,0)');
    ctx.fillStyle = grad;
    ctx.fill();

    if (isActive && pts.length > 0) {
      const lx = (offset + pts.length - 1) * step;
      const lv = Math.max(0, pts[pts.length - 1] || 0);
      const ly = baseY - Math.min(1, lv / maxY) * plotH;
      ctx.beginPath();
      ctx.arc(lx, ly, 6.0, 0, Math.PI * 2);
      ctx.fillStyle = fillRgba;
      ctx.fill();
      ctx.beginPath();
      ctx.arc(lx, ly, 2.8, 0, Math.PI * 2);
      ctx.fillStyle = activeColor;
      ctx.fill();
    }
  }

  const ACTIVE_GPU_PHASES = new Set(['loading', 'prefilling', 'generating', 'imaging', 'video', '3d', 'audio']);

  function hasResidentModel(snap) {
    if (!snap) return false;
    const sum = snap.summary || {};
    if (sum.llm_resident === true) return true;
    if (sum.image_resident === true) return true;
    if (sum.video_resident === true) return true;
    if (sum.mesh3d_resident === true) return true;
    if (sum.audio_resident === true) return true;
    if (snap.image && snap.image.loaded && snap.image.status !== 'standby') return true;
    return false;
  }

  function isGpuWorking(snap) {
    if (!snap || !snap.summary) return false;
    const phase = snap.summary.phase || 'idle';
    if (!ACTIVE_GPU_PHASES.has(phase)) return false;
    if (phase === 'loading') return true;
    return hasResidentModel(snap);
  }

  function drawTopology(snap) {
    const canvas = $('matrixCanvas');
    if (!canvas || !snap) return;
    const { ctx, w, h } = setupCanvas(canvas);
    ctx.clearRect(0, 0, w, h);

    const arch = (snap.model && snap.model.arch) || {};
    const kinds = Array.isArray(arch.layer_kinds) && arch.layer_kinds.length ? arch.layer_kinds : new Array(32).fill(1);
    const cols = kinds.length;
    const rows = 14;
    const sum = snap.summary || {};
    const phase = sum.phase || 'idle';
    const llmResident = sum.llm_resident === true;
    const resident = hasResidentModel(snap);
    const loading = phase === 'loading';
    const working = isGpuWorking(snap);
    const gpu0 = (snap.hardware && snap.hardware.gpus && snap.hardware.gpus[0]) || null;
    const vramFrac = gpu0 && gpu0.vram_total_bytes > 0 ? Math.min(1, gpu0.vram_used_bytes / gpu0.vram_total_bytes) : 0;

    const topRail = 5;
    const barGap = 8;
    const barH = 3;
    const gridH = Math.max(36, h - topRail - barGap - barH - 2);
    const gapX = cols >= 36 ? 2 : 3;
    const gapY = 2;
    const cellW = Math.max(3, (w - gapX * (cols - 1)) / cols);
    const cellH = Math.max(3, (gridH - gapY * (rows - 1)) / rows);

    if (!state.cellSeeds || state.cellSeeds.length !== cols * rows) {
      state.cellSeeds = new Float32Array(cols * rows);
      for (let i = 0; i < cols * rows; i++) {
        state.cellSeeds[i] = hashSeed(i * 13 + 7);
      }
    }

    const t = working ? state.matrixPhase : 0;
    const waveSpeed = loading ? 0.34 : (phase === 'prefilling' ? 0.68 : 0.52);
    const activeWaveCol = working ? ((t * waveSpeed) % cols) : -10;
    const secondaryWaveCol = working ? (((t * waveSpeed) + cols * 0.5) % cols) : -10;
    const isMediaWork = phase === 'imaging' || phase === 'video' || phase === '3d' || phase === 'audio';
    const loadedCols = resident ? cols : 0;

    if (working && activeWaveCol >= 0) {
      const scanX = activeWaveCol * (cellW + gapX);
      const sGrad = ctx.createLinearGradient(scanX - 28, 0, scanX + 28, 0);
      const beamRgba = phase === 'prefilling' ? 'rgba(111, 148, 184, 0.14)' : (loading ? 'rgba(229, 164, 77, 0.14)' : 'rgba(46, 230, 166, 0.13)');
      sGrad.addColorStop(0, 'rgba(0,0,0,0)');
      sGrad.addColorStop(0.5, beamRgba);
      sGrad.addColorStop(1, 'rgba(0,0,0,0)');
      ctx.fillStyle = sGrad;
      ctx.fillRect(Math.max(0, scanX - 28), topRail, 56, gridH);
    }

    for (let c = 0; c < cols; c++) {
      const k = kinds[c];
      const isAttn = k === 2 || k === 4;
      const isPle = k === 3 || k === 4;
      const x = c * (cellW + gapX);
      const isHover = c === state.hoverCol;

      if (!resident && !loading) {
        ctx.fillStyle = isHover ? 'rgba(125, 136, 150, 0.55)' : 'rgba(38, 44, 54, 0.45)';
        ctx.fillRect(x, 1, cellW, 1.5);
      } else if (loading) {
        const dLoad = Math.abs(c - activeWaveCol);
        const lPulse = Math.max(0, 1 - dLoad / 5.0);
        ctx.fillStyle = lPulse > 0.2 ? 'rgba(229, 164, 77, ' + (0.35 + lPulse * 0.6).toFixed(2) + ')' : 'rgba(56, 64, 76, 0.5)';
        ctx.fillRect(x, 0.5, cellW, 2);
      } else if (isPle && llmResident) {
        ctx.fillStyle = working ? '#e5a44d' : 'rgba(229, 164, 77, 0.55)';
        ctx.fillRect(x, 0, cellW, 2.5);
      } else if (isAttn && llmResident) {
        ctx.fillStyle = isHover ? '#a8c6e5' : (working ? '#5c7fa3' : 'rgba(74, 102, 132, 0.65)');
        ctx.fillRect(x, 1, cellW, 1.5);
      } else if (isHover) {
        ctx.fillStyle = '#2ee6a6';
        ctx.fillRect(x, 0.5, cellW, 2);
      } else {
        ctx.fillStyle = 'rgba(64, 74, 88, 0.45)';
        ctx.fillRect(x, 1, cellW, 1.5);
      }

      const distWave = Math.min(Math.abs(c - activeWaveCol), cols - Math.abs(c - activeWaveCol));
      const distWave2 = Math.min(Math.abs(c - secondaryWaveCol), cols - Math.abs(c - secondaryWaveCol));
      const colPulse = working ? Math.max(Math.max(0, 1 - distWave / 5.5), Math.max(0, 1 - distWave2 / 4.2) * 0.55) : 0;

      for (let r = 0; r < rows; r++) {
        const y = topRail + r * (cellH + gapY);
        const seed = state.cellSeeds[c * rows + r];

        let color;
        if (!resident && !loading) {
          color = isHover ? 'rgba(74, 84, 98, 0.42)' : 'rgba(26, 31, 38, 0.55)';
        } else if (loading) {
          const fillWave = Math.max(0, 1 - Math.abs(c - activeWaveCol) / 6.0);
          if (fillWave > 0.25 && seed > 0.35) {
            color = 'rgba(229, 164, 77, ' + (0.24 + fillWave * 0.58).toFixed(2) + ')';
          } else {
            color = 'rgba(34, 40, 50, ' + (0.5 + seed * 0.25).toFixed(2) + ')';
          }
        } else if (!working) {
          if (isHover) {
            color = (isAttn && llmResident) ? 'rgba(130, 178, 224, 0.65)' : 'rgba(46, 230, 166, 0.52)';
          } else if (llmResident) {
            if (isAttn) {
              color = 'rgba(92, 128, 164, ' + (0.22 + seed * 0.14).toFixed(2) + ')';
            } else {
              color = 'rgba(48, 57, 70, ' + (0.48 + seed * 0.22).toFixed(2) + ')';
            }
          } else if (c < loadedCols) {
            color = 'rgba(72, 92, 114, ' + (0.28 + seed * 0.14).toFixed(2) + ')';
          } else {
            color = 'rgba(26, 31, 38, 0.55)';
          }
        } else if (isHover) {
          color = isAttn ? 'rgba(130, 178, 224, 0.78)' : 'rgba(46, 230, 166, 0.68)';
        } else if (isMediaWork) {
          const activeCell = Math.sin(t * 0.18 + seed * 16 + c * 0.6 + r * 0.35) > 0.58;
          if (activeCell && colPulse > 0.2) {
            color = phase === '3d' ? '#2ee6a6' : phase === 'audio' ? '#9ac4eb' : '#e5a44d';
          } else if (colPulse > 0.1) {
            color = phase === '3d'
              ? 'rgba(46, 230, 166, ' + (0.18 + colPulse * 0.36).toFixed(2) + ')'
              : phase === 'audio'
                ? 'rgba(111, 148, 184, ' + (0.2 + colPulse * 0.36).toFixed(2) + ')'
                : 'rgba(229, 164, 77, ' + (0.18 + colPulse * 0.36).toFixed(2) + ')';
          } else {
            color = 'rgba(42, 48, 58, ' + (0.45 + seed * 0.25).toFixed(2) + ')';
          }
        } else {
          const routed = Math.sin(t * 0.19 + seed * 18 + c * 0.72 + r * 0.25) > 0.66 ? 1 : 0;
          if (routed > 0.5 && colPulse > 0.22) {
            color = (isAttn || phase === 'prefilling') ? '#a7d0f5' : (colPulse > 0.65 ? '#6ef7c4' : '#2ee6a6');
          } else if (isAttn) {
            const lum = 0.24 + seed * 0.24 + colPulse * 0.42;
            color = 'rgba(111, 148, 184, ' + lum.toFixed(2) + ')';
          } else if (phase === 'prefilling' && colPulse > 0.16) {
            color = 'rgba(128, 174, 218, ' + (0.24 + colPulse * 0.44).toFixed(2) + ')';
          } else if (seed > 0.82 && colPulse > 0.1) {
            color = 'rgba(46, 230, 166, ' + (0.28 + colPulse * 0.56).toFixed(2) + ')';
          } else {
            color = 'rgba(44, 52, 64, ' + (0.46 + seed * 0.22 + colPulse * 0.22).toFixed(2) + ')';
          }
        }
        ctx.fillStyle = color;
        ctx.fillRect(x, y, cellW, cellH);
      }
    }

    const barY = topRail + gridH + barGap;
    ctx.fillStyle = '#181c22';
    ctx.fillRect(0, barY, w, barH);
    const hasMedia = !!(sum.image_resident || sum.video_resident || sum.mesh3d_resident || sum.audio_resident || (snap.image && snap.image.loaded && snap.image.status !== 'standby'));
    if (!resident && !loading) {
      if (vramFrac > 0.005) {
        ctx.fillStyle = 'rgba(120, 130, 145, 0.35)';
        ctx.fillRect(0, barY, Math.max(0, w * vramFrac), barH);
      }
    } else if (llmResident) {
      const llmW = Math.max(0, w * vramFrac * (hasMedia ? 0.84 : 1.0));
      const mediaW = hasMedia ? Math.max(0, w * vramFrac * 0.16) : 0;
      ctx.fillStyle = working ? '#2ee6a6' : 'rgba(46, 230, 166, 0.58)';
      ctx.fillRect(0, barY, llmW, barH);
      if (mediaW > 1) {
        ctx.fillStyle = working ? '#6f94b8' : 'rgba(111, 148, 184, 0.6)';
        ctx.fillRect(llmW + 1, barY, Math.max(0, mediaW - 1), barH);
      }
    } else {
      ctx.fillStyle = loading ? '#e5a44d' : (working ? '#6f94b8' : 'rgba(111, 148, 184, 0.58)');
      ctx.fillRect(0, barY, Math.max(0, w * vramFrac), barH);
    }

    updateTopoFooter(snap);
  }

  function updateTopoFooter(snap) {
    const arch = (snap.model && snap.model.arch) || {};
    const kinds = Array.isArray(arch.layer_kinds) ? arch.layer_kinds : [];
    const sum = snap.summary || {};
    const phase = sum.phase || 'idle';
    const resident = hasResidentModel(snap);
    const llmResident = sum.llm_resident === true;
    const img = snap.image || {};
    if (state.hoverCol >= 0 && state.hoverCol < kinds.length) {
      const k = kinds[state.hoverCol];
      const kvMode = ((snap.model && snap.model.kv_cache_mode) || 'f16').toUpperCase();
      const kindTxt = k === 4 ? 'QSA + PLE' : k === 3 ? 'GDN + PLE' : k === 2 ? 'QSA Attention · ' + kvMode + ' KV' : 'GDN Recurrent';
      const moeTxt = arch.n_expert ? ' · ' + arch.n_expert + 'x' + arch.n_expert_used + ' MoE' : '';
      $('topoLeft').textContent = 'L' + String(state.hoverCol).padStart(2, '0') + ' · ' + kindTxt + moeTxt;
      $('topoRight').textContent = !resident
        ? 'Unloaded'
        : (arch.hc_mult > 1 ? arch.hc_mult + '-stream HC' : (arch.arch_name || 'resident'));
      return;
    }
    if (!resident && phase !== 'loading') {
      $('topoLeft').textContent = 'VRAM empty · standby';
      $('topoRight').textContent = 'No active weights';
      return;
    }
    if (phase === 'loading') {
      $('topoLeft').textContent = 'Loading weights into VRAM...';
      $('topoRight').textContent = ((snap.model && snap.model.kv_cache_mode) || 'f16').toUpperCase() + ' KV';
      return;
    }
    if (llmResident && arch.n_layer) {
      const hyb = arch.n_linear_layers ? arch.n_linear_layers + ' GDN · ' + arch.n_attn_layers + ' QSA' : arch.n_layer + ' layers';
      const moe = arch.n_expert ? ' · ' + arch.n_expert + 'x' + arch.n_expert_used + ' MoE' : '';
      $('topoLeft').textContent = hyb + moe;
    } else if (resident) {
      const resNames = [];
      if (sum.image_resident || (img.loaded && img.status !== 'standby')) resNames.push('Image');
      if (sum.video_resident) resNames.push('Video');
      if (sum.mesh3d_resident) resNames.push('3D');
      if (sum.audio_resident) resNames.push('Audio');
      $('topoLeft').textContent = (resNames.length ? resNames.join(' · ') : 'Pipeline') + ' resident';
    } else {
      $('topoLeft').textContent = 'Hybrid Runtime';
    }
    const unloadNote = typeof sum.unload_in_secs === 'number'
      ? (' · unload ' + fmtShortDur(sum.unload_in_secs))
      : '';
    const rightState = phase === 'generating'
      ? 'active decode'
      : phase === 'prefilling'
        ? 'active prefill'
        : phase === 'tool_wait'
          ? 'idle · tool wait'
          : isGpuWorking(snap)
            ? phase + ' active'
            : ('resident · idle' + unloadNote);
    $('topoRight').textContent = img.loaded && img.status === 'generating'
      ? 'FLUX.3 busy'
      : ((snap.model && snap.model.kv_cache_mode) || 'f16').toUpperCase() + ' KV · ' + rightState;
  }

  function drawTokenBars(reqs) {
    const canvas = $('tokBarChart');
    if (!canvas) return;
    const { ctx, w, h } = setupCanvas(canvas);
    ctx.clearRect(0, 0, w, h);

    const list = (reqs || []).filter((r) => r.kind !== 'image').slice(0, 22).reverse();
    ctx.strokeStyle = '#1c2026';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, h - 1.5);
    ctx.lineTo(w, h - 1.5);
    ctx.stroke();

    if (!list.length) {
      ctx.font = '11px -apple-system, BlinkMacSystemFont, sans-serif';
      ctx.fillStyle = '#525965';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('No requests yet', w / 2, h / 2);
      return;
    }

    const maxTot = list.reduce((m, r) => Math.max(m, (r.prompt_tokens || 0) + (r.output_tokens || 0)), 1);
    const padT = 8;
    const plotH = h - padT - 3;
    const gap = 3;
    const barW = Math.max(5, Math.min(18, (w - gap * (list.length - 1)) / list.length));
    const startX = Math.max(0, w - (barW + gap) * list.length + gap);

    list.forEach((r, i) => {
      const x = startX + i * (barW + gap);
      const pH = ((r.prompt_tokens || 0) / maxTot) * plotH;
      const oH = ((r.output_tokens || 0) / maxTot) * plotH;
      const baseY = h - 2;
      ctx.fillStyle = '#506f8e';
      ctx.fillRect(x, baseY - pH, barW, pH);
      ctx.fillStyle = '#2ee6a6';
      ctx.fillRect(x, baseY - pH - oH, barW, Math.max(oH > 0 ? 2 : 0, oH));
    });
  }

  function drawAllCharts(snap) {
    const hist = snap.history || [];
    const phase = (snap.summary && snap.summary.phase) || 'idle';
    const isLight = state.theme === 'light';
    const decIdle = isLight ? '#334155' : '#d8dee6';
    const ppIdle = isLight ? '#475569' : '#7d8896';
    const mintCol = isLight ? '#059669' : '#2ee6a6';
    const slateCol = isLight ? '#2563eb' : '#6f94b8';
    const ochreCol = isLight ? '#d97706' : '#e5a44d';
    const roseCol = isLight ? '#dc2626' : '#e06c75';
    const decVals = hist.map((p) => p.decode_tps || 0);
    const ppVals = hist.map((p) => p.prefill_tps || 0);
    const ttftVals = hist.map((p) => p.ttft_ms || 0);
    const pwrVals = hist.map((p) => p.power_w || 0);
    const tmpVals = hist.map((p) => p.temp_c || 0);
    drawSparkline('decChart', decVals, mintCol, decIdle, 'rgba(46, 230, 166, 0.14)', phase === 'generating');
    drawSparkline('ppChart', ppVals, slateCol, ppIdle, 'rgba(111, 148, 184, 0.16)', phase === 'prefilling');
    drawSparkline('ttftSparkChart', ttftVals, slateCol, ppIdle, 'rgba(111, 148, 184, 0.14)', phase === 'prefilling');
    drawSparkline('powerSparkChart', pwrVals, ochreCol, ochreCol, 'rgba(229, 164, 77, 0.14)', isGpuWorking(snap));
    drawSparkline('hwPowerSpark', pwrVals, ochreCol, ochreCol, 'rgba(229, 164, 77, 0.16)', isGpuWorking(snap));
    drawSparkline('hwTempSpark', tmpVals, roseCol, roseCol, 'rgba(224, 108, 117, 0.14)', isGpuWorking(snap));
    const railPts = state.chatTurnSpark.length >= 2 ? state.chatTurnSpark : decVals.slice(-48);
    drawSparkline('chatRailSpark', railPts, mintCol, decIdle, 'rgba(46, 230, 166, 0.15)', state.chatBusy || phase === 'generating');
    drawTopology(snap);
    drawTokenBars(snap.requests || []);
  }

  function detectSiliconBadge(hw) {
    const backend = String((hw && hw.backend) || '').toLowerCase();
    const gpus = (hw && hw.gpus) || [];
    const g0 = gpus[0] || {};
    const gName = String(g0.name || '').toLowerCase();
    const gVen = String(g0.vendor || '').toLowerCase();
    const cnt = gpus.length;
    const prefix = cnt > 1 ? (cnt + 'x ') : '';
    if (gVen === 'tenstorrent' || backend.includes('tenstorrent') || gName.includes('blackhole') || gName.includes('p150')) {
      return { label: prefix + 'Tenstorrent Blackhole', cls: 'bk-tt' };
    }
    if (backend.includes('rocm') || backend.includes('hip') || gVen.includes('amd') || gName.includes('r9700') || gName.includes('radeon')) {
      const tag = gName.includes('r9700') || gName.includes('9070') || gName.includes('gfx12') ? 'ROCm RDNA4' : 'AMD ROCm';
      return { label: prefix + tag, cls: 'bk-rocm' };
    }
    if (backend.includes('cuda') || gVen.includes('nvidia') || gName.includes('rtx') || gName.includes('b200') || gName.includes('gb10')) {
      const tag = (gName.includes('50') || gName.includes('b200') || gName.includes('gb10') || gName.includes('blackwell')) ? 'CUDA Blackwell' : 'NVIDIA CUDA';
      return { label: prefix + tag, cls: 'bk-cuda' };
    }
    if (backend.includes('metal') || gVen.includes('apple') || gName.includes('apple')) {
      return { label: 'Apple Metal', cls: 'bk-metal' };
    }
    return { label: (hw && hw.backend) || 'Native CPU', cls: '' };
  }

  function renderHudAndBadges(snap) {
    const m = snap.model || {};
    const sum = snap.summary || {};
    const cnt = snap.counters || {};
    const hw = snap.hardware || {};
    const slots = snap.slots || [];
    const gpus = hw.gpus || [];
    const phase = sum.phase || 'idle';

    const badge = detectSiliconBadge(hw);
    if ($('backendBadge')) {
      $('backendBadge').textContent = badge.label;
      $('backendBadge').className = 'hw-backend-badge' + (badge.cls ? (' ' + badge.cls) : '');
    }

    const decDisp = phase === 'generating'
      ? (sum.live_decode_tps || sum.live_avg_decode_tps || sum.display_decode_tps || 0)
      : (sum.display_decode_tps || 0);
    if ($('hudDec')) $('hudDec').textContent = decDisp.toFixed(1);
    if ($('hudPp')) $('hudPp').textContent = Math.round(sum.last_prefill_tps || 0).toLocaleString();

    const ttftP50 = sum.ttft_p50_ms || sum.last_prefill_ms || 0;
    const ttftP99 = sum.ttft_p99_ms || ttftP50;
    if ($('hudTtft')) {
      $('hudTtft').textContent = ttftP50 > 0 ? (fmtMs(ttftP50) + ' / ' + fmtMs(ttftP99)) : '-- / --';
    }
    const liveItl = phase === 'generating' && decDisp > 0.1 ? (1000.0 / decDisp) : 0;
    const itlP50 = sum.itl_p50_ms || liveItl;
    const itlP99 = sum.itl_p99_ms || itlP50;
    if ($('hudItl')) {
      $('hudItl').textContent = itlP50 > 0 ? (itlP50.toFixed(1) + ' / ' + itlP99.toFixed(1) + 'ms') : '-- / --';
    }

    const specRatio = (phase === 'generating' && sum.live_spec_emit > 0) ? sum.live_spec_emit : (cnt.spec_avg_emit || 0);
    const specLabel = (m.spec_mode || 'none').toUpperCase();
    if ($('hudSpec')) {
      $('hudSpec').textContent = specRatio > 0
        ? (specRatio.toFixed(2) + 'x · ' + specLabel)
        : (m.spec_enabled ? ('standby · ' + specLabel) : 'off');
    }

    const actSlots = slots.filter((s) => s.status !== 'idle').length || (cnt.requests_active || 0);
    const maxSlots = slots.length || m.max_seqs || 1;
    if ($('hudSlots')) $('hudSlots').textContent = actSlots + '/' + maxSlots;
    if ($('hudSlotDots')) {
      const shown = Math.min(maxSlots, 12);
      let dots = '';
      for (let i = 0; i < shown; i++) {
        const s = slots[i];
        const cls = s && s.status === 'generating' ? ' gen' : (s && s.status === 'prefilling' ? ' pre' : '');
        dots += '<i class="hud-sdot' + cls + '" title="Slot ' + (i + 1) + ': ' + esc((s && s.status) || 'idle') + '"></i>';
      }
      $('hudSlotDots').innerHTML = dots;
    }

    const vramUsed = gpus.reduce((a, g) => a + (g.vram_used_bytes || 0), 0);
    const vramTot = gpus.reduce((a, g) => a + (g.vram_total_bytes || 0), 0);
    const l1Used = gpus.reduce((a, g) => a + (g.l1_used_bytes || 0), 0);
    const l1Tot = gpus.reduce((a, g) => a + (g.l1_total_bytes || 0), 0);
    const mf = snap.mflashkv || {};
    const vramPct = vramTot > 0 ? Math.min(100, (vramUsed * 100) / vramTot) : 0;
    const l1Pct = l1Tot > 0 ? Math.min(100 - vramPct, (l1Used * 100) / l1Tot * 0.2) : 0;
    const pfPct = mf.enabled && mf.ram_budget_bytes > 0
      ? Math.min(Math.max(0, 100 - vramPct - l1Pct), (mf.ram_used_bytes * 100) / mf.ram_budget_bytes * 0.15)
      : ((sum.prefix_cache_tokens_held || 0) > 0 ? Math.min(Math.max(0, 100 - vramPct - l1Pct), 6) : 0);

    if ($('hudMemLbl')) {
      $('hudMemLbl').textContent = vramTot > 0
        ? ((vramUsed / (1024 ** 3)).toFixed(1) + '/' + (vramTot / (1024 ** 3)).toFixed(1) + 'G')
        : (fmtBytes(hw.ram_used_bytes) + '/' + fmtBytes(hw.ram_total_bytes));
    }
    if ($('hmVram')) $('hmVram').style.width = vramPct.toFixed(1) + '%';
    if ($('hmL1')) $('hmL1').style.width = l1Pct.toFixed(1) + '%';
    if ($('hmPrefix')) $('hmPrefix').style.width = pfPct.toFixed(1) + '%';
    if ($('hudMemWrap')) {
      const parts = ['VRAM: ' + fmtBytes(vramUsed) + ' / ' + fmtBytes(vramTot)];
      if (l1Tot > 0) parts.push('L1 SRAM: ' + (l1Used / (1024 ** 2)).toFixed(1) + '/' + (l1Tot / (1024 ** 2)).toFixed(0) + ' MB');
      parts.push('Prefix Pool: ' + fmtNum(sum.prefix_cache_tokens_held || 0) + ' tok');
      parts.push('Host RAM: ' + fmtBytes(hw.ram_used_bytes) + ' / ' + fmtBytes(hw.ram_total_bytes));
      $('hudMemWrap').title = parts.join(' · ');
    }

    const totPwr = gpus.reduce((a, g) => a + (g.power_w || 0), 0);
    const maxTmp = gpus.reduce((mx, g) => (g.temp_c != null && (mx == null || g.temp_c > mx) ? g.temp_c : mx), null);
    const clk = gpus.length && gpus[0].sclk_mhz != null ? gpus[0].sclk_mhz : null;
    const pwrStr = totPwr > 0 ? Math.round(totPwr) + 'W' : '--W';
    const tmpStr = maxTmp != null ? Math.round(maxTmp) + 'C' : '--C';
    const clkStr = clk != null ? clk + 'MHz' : '--MHz';
    if ($('hudHw')) $('hudHw').textContent = pwrStr + ' · ' + tmpStr + ' · ' + clkStr;
    if ($('reqTtftP5099')) $('reqTtftP5099').textContent = ttftP50 > 0 ? ('p50 ' + fmtMs(ttftP50) + ' · p99 ' + fmtMs(ttftP99)) : '--';
    if ($('reqPwrTemp')) $('reqPwrTemp').textContent = pwrStr + ' · ' + tmpStr;
    if ($('reqSparkMeta')) $('reqSparkMeta').textContent = (ttftP50 > 0 ? fmtMs(ttftP50) : '-- ms') + ' · ' + pwrStr;
    if ($('hwPowerNow')) $('hwPowerNow').textContent = pwrStr;
    if ($('hwTempNow')) $('hwTempNow').textContent = tmpStr;
    if ($('benchModelSub')) {
      $('benchModelSub').textContent = 'Target: ' + (m.name || 'active LLM') + ' · ' + badge.label + ' · /v1/chat/completions';
    }
  }

  function renderChatRail(snap) {
    if (!$('chatTelRail')) return;
    const sum = (snap && snap.summary) || {};
    const m = (snap && snap.model) || {};
    const cnt = (snap && snap.counters) || {};
    const slots = (snap && snap.slots) || [];
    const hw = (snap && snap.hardware) || {};
    const gpus = hw.gpus || [];
    const phase = sum.phase || 'idle';
    const activeSlot = slots.find((s) => s.status !== 'idle') || slots[0] || null;

    const pill = $('crPhase');
    if (pill) {
      if (state.chatBusy || phase === 'generating') {
        pill.textContent = phase === 'prefilling' ? 'PREFILL' : 'DECODING';
        pill.className = 'cr-pill ' + (phase === 'prefilling' ? 'live-pre' : 'live-gen');
      } else if (phase === 'prefilling') {
        pill.textContent = 'PREFILL';
        pill.className = 'cr-pill live-pre';
      } else {
        pill.textContent = 'IDLE';
        pill.className = 'cr-pill';
      }
    }

    const lm = state.lastChatMetrics;
    const liveDec = phase === 'generating'
      ? (sum.live_decode_tps || sum.live_avg_decode_tps || 0)
      : (lm && lm.decodeTps > 0 ? lm.decodeTps : (sum.display_decode_tps || 0));
    if ($('crDecVal')) $('crDecVal').textContent = liveDec.toFixed(1);

    const ttft = lm && lm.ttftMs > 0 ? lm.ttftMs : (sum.last_prefill_ms || 0);
    const itl = liveDec > 0.1 ? (1000 / liveDec) : (lm && lm.itlMs > 0 ? lm.itlMs : (sum.itl_p50_ms || 0));
    if ($('crTtft')) $('crTtft').textContent = ttft > 0 ? fmtMs(ttft) : '--';
    if ($('crItl')) $('crItl').textContent = itl > 0 ? (itl.toFixed(1) + 'ms') : '--';
    if ($('crPrefill')) $('crPrefill').textContent = (sum.last_prefill_tps || 0) > 0 ? (Math.round(sum.last_prefill_tps).toLocaleString() + ' t/s') : '--';

    let cachePctTxt = '--';
    if (lm && lm.promptTok > 0 && lm.cachedTok != null) {
      cachePctTxt = Math.round((lm.cachedTok * 100) / lm.promptTok) + '%';
    } else if (sum.last_prompt_tokens > 0) {
      cachePctTxt = Math.round(((sum.last_cached_tokens || 0) * 100) / sum.last_prompt_tokens) + '%';
    }
    if ($('crCache')) $('crCache').textContent = cachePctTxt;

    const specRatio = (phase === 'generating' && sum.live_spec_emit > 0) ? sum.live_spec_emit : (cnt.spec_avg_emit || 0);
    if ($('crSpec')) $('crSpec').textContent = specRatio > 0 ? (specRatio.toFixed(2) + 'x') : ((m.spec_mode || 'off').toUpperCase());

    const tokTxt = state.chatBusy
      ? fmtNum(sum.live_tokens || (lm && lm.outTok) || 0)
      : (lm ? (fmtNum(lm.outTok || 0) + ' out') : fmtNum(cnt.generated_tokens_total || 0));
    if ($('crTokens')) $('crTokens').textContent = tokTxt;

    if (activeSlot && activeSlot.ctx_limit > 0) {
      const pct = Math.min(100, (activeSlot.ctx_used * 100) / activeSlot.ctx_limit);
      if ($('crCtxBar')) $('crCtxBar').style.width = pct.toFixed(1) + '%';
      if ($('crCtxLbl')) $('crCtxLbl').textContent = fmtNum(activeSlot.ctx_used) + ' / ' + fmtNum(activeSlot.ctx_limit) + ' (' + pct.toFixed(1) + '%)';
      if ($('crSlotTag')) $('crSlotTag').textContent = 'Slot ' + (activeSlot.id + 1) + ' · ' + activeSlot.status;
    }

    const totPwr = gpus.reduce((a, g) => a + (g.power_w || 0), 0);
    const maxTmp = gpus.reduce((mx, g) => (g.temp_c != null && (mx == null || g.temp_c > mx) ? g.temp_c : mx), null);
    if ($('crHwThermal')) {
      $('crHwThermal').textContent = (maxTmp != null ? Math.round(maxTmp) + 'C' : '--C') + ' · ' + (totPwr > 0 ? Math.round(totPwr) + 'W' : '--W');
    }
  }

  function renderTopAndHero(snap) {
    const m = snap.model || {};
    const sum = snap.summary || {};
    const cnt = snap.counters || {};
    const hw = snap.hardware || {};
    const gpu0 = (hw.gpus && hw.gpus[0]) || null;

    $('verPill').textContent = 'v' + (snap.version || '0.54');
    $('llmName').textContent = m.name || 'No LLM';
    $('topMeta').textContent = (m.kv_cache_mode || 'f16').toUpperCase() + ' · ' + fmtNum(m.max_ctx || 0) + ' · ' + (m.spec_mode || 'none').toUpperCase();
    $('addrPill').textContent = (window.location.hostname || '127.0.0.1') + ':' + (snap.api_port || 8088);

    if (m.image_model) {
      $('imgPill').classList.remove('hidden');
      $('imgName').textContent = m.image_model;
    } else {
      $('imgPill').classList.add('hidden');
    }

    const phase = sum.phase || 'idle';
    const activeTools = Array.isArray(sum.active_tools) ? sum.active_tools : [];
    const waitSecs = sum.tool_wait_secs || 0;
    const toolsShort = activeTools.length > 1
      ? activeTools[0] + ' +' + (activeTools.length - 1)
      : (activeTools[0] || 'tool');
    const stEl = $('statusText');
    stEl.className = 'top-status status-' + phase;
    if (phase === 'tool_wait') {
      stEl.textContent = 'Tool · ' + toolsShort + (waitSecs > 0 ? ' · ' + waitSecs + 's' : '');
      stEl.title = 'Client executing tool: ' + activeTools.join(', ');
    } else if (phase === 'prefilling') {
      stEl.textContent = sum.live_prompt_tokens > 0
        ? 'Prefilling · ' + fmtNum(sum.live_prompt_tokens)
        : 'Prefilling';
      stEl.title = '';
    } else if (phase === 'loading') {
      stEl.textContent = 'Loading...';
      stEl.title = 'Loading model weights into GPU memory';
    } else if (phase === 'standby') {
      stEl.textContent = 'Standby';
      stEl.title = 'Weights unloaded to free VRAM (reloads on next request)';
    } else if (phase === 'imaging') {
      stEl.textContent = 'FLUX.3';
      stEl.title = '';
    } else if (phase === 'video') {
      stEl.textContent = 'Video';
      stEl.title = 'Generating video on GPU';
    } else if (phase === '3d') {
      stEl.textContent = '3D Mesh';
      stEl.title = 'Generating 3D mesh on GPU';
    } else if (phase === 'audio') {
      stEl.textContent = 'Audio';
      stEl.title = 'Synthesizing audio on GPU';
    } else {
      stEl.textContent = phase.charAt(0).toUpperCase() + phase.slice(1);
      stEl.title = '';
    }

    const topLlmBtn = $('btnTopLlmCtl');
    if (m.name && $('llmName')) {
      $('llmName').textContent = m.name;
    }
    if ($('topMeta')) {
      $('topMeta').textContent = (m.kv_cache_mode || 'f16').toUpperCase() + ' · ' + fmtNum(m.max_ctx || 0) + ' · ' + (m.spec_mode || 'none').toUpperCase();
    }
    if ($('llmAliasInput') && document.activeElement !== $('llmAliasInput') && m.name) {
      $('llmAliasInput').value = m.name;
    }
    if (topLlmBtn) {
      if (m.llm_loaded) {
        topLlmBtn.classList.remove('hidden');
        const lLd = !!sum.llm_loading;
        const lRes = sum.llm_resident !== false;
        topLlmBtn.dataset.act = lRes ? 'unload' : 'load';
        topLlmBtn.textContent = lLd ? 'Loading LLM...' : (lRes ? 'Unload LLM' : 'Load LLM');
        topLlmBtn.disabled = lLd;
      } else {
        topLlmBtn.classList.add('hidden');
      }
    }

    if (m.image_model) {
      if ($('imgPill')) $('imgPill').classList.remove('hidden');
      if ($('imgName')) $('imgName').textContent = m.image_model;
      const iLd = !!sum.image_loading;
      const iRes = sum.image_resident === true;
      if ($('fluxStudioMeta') && !state.fluxBusy) {
        $('fluxStudioMeta').textContent = m.image_model + ' · ' + (iLd ? 'loading...' : (iRes ? 'resident' : 'standby'));
      }
      const iBtn = $('btnImgLoadCtl');
      if (iBtn) {
        iBtn.classList.remove('hidden');
        iBtn.dataset.act = iRes ? 'unload' : 'load';
        iBtn.textContent = iLd ? 'Loading...' : (iRes ? 'Unload' : 'Load');
        iBtn.disabled = iLd;
      }
    } else {
      if ($('fluxStudioMeta') && !state.fluxBusy) $('fluxStudioMeta').textContent = 'Not loaded';
      if ($('btnImgLoadCtl')) $('btnImgLoadCtl').classList.add('hidden');
    }

    if (m.audio_model && $('audioModelLabel')) {
      const aLd = !!sum.audio_loading;
      const aRes = sum.audio_resident === true;
      $('audioModelLabel').textContent = m.audio_model + ' · ' + (aLd ? 'loading...' : (aRes ? 'resident' : 'standby'));
      const aBtn = $('btnAudioLoadCtl');
      if (aBtn) {
        aBtn.classList.remove('hidden');
        aBtn.dataset.act = aRes ? 'unload' : 'load';
        aBtn.textContent = aLd ? 'Loading...' : (aRes ? 'Unload' : 'Load');
        aBtn.disabled = aLd;
      }
    } else {
      if ($('audioModelLabel')) $('audioModelLabel').textContent = 'Not loaded';
      if ($('btnAudioLoadCtl')) $('btnAudioLoadCtl').classList.add('hidden');
    }
    if (m.video_model && $('videoModelLabel')) {
      const vLd = !!sum.video_loading;
      const vRes = sum.video_resident === true;
      $('videoModelLabel').textContent = m.video_model + ' · ' + (vLd ? 'loading...' : (vRes ? 'resident' : 'standby'));
      const vBtn = $('btnVideoLoadCtl');
      if (vBtn) {
        vBtn.classList.remove('hidden');
        vBtn.dataset.act = vRes ? 'unload' : 'load';
        vBtn.textContent = vLd ? 'Loading...' : (vRes ? 'Unload' : 'Load');
        vBtn.disabled = vLd;
      }
    } else {
      if ($('videoModelLabel')) $('videoModelLabel').textContent = 'Not loaded';
      if ($('btnVideoLoadCtl')) $('btnVideoLoadCtl').classList.add('hidden');
    }
    if (m.mesh3d_model && $('mesh3dModelLabel')) {
      const mLd = !!sum.mesh3d_loading;
      const mRes = sum.mesh3d_resident === true;
      $('mesh3dModelLabel').textContent = m.mesh3d_model + ' · ' + (mLd ? 'loading...' : (mRes ? 'resident' : 'standby'));
      const mBtn = $('btn3dLoadCtl');
      if (mBtn) {
        mBtn.classList.remove('hidden');
        mBtn.dataset.act = mRes ? 'unload' : 'load';
        mBtn.textContent = mLd ? 'Loading...' : (mRes ? 'Unload' : 'Load');
        mBtn.disabled = mLd;
      }
    } else {
      if ($('mesh3dModelLabel')) $('mesh3dModelLabel').textContent = 'Not loaded';
      if ($('btn3dLoadCtl')) $('btn3dLoadCtl').classList.add('hidden');
    }

    const decDisp = phase === 'generating'
      ? (sum.live_decode_tps || sum.live_avg_decode_tps || sum.display_decode_tps || 0)
      : (sum.display_decode_tps || 0);
    const decEl = $('decVal');
    decEl.textContent = decDisp.toFixed(1);
    decEl.classList.toggle('live', phase === 'generating');
    const heroDec = document.querySelector('.hero-decode');
    const heroPp = document.querySelector('.hero-prefill');
    const heroTopo = document.querySelector('.hero-topo');
    if (heroDec) heroDec.classList.toggle('is-active', phase === 'generating');
    if (heroPp) heroPp.classList.toggle('is-active', phase === 'prefilling');
    if (heroTopo) heroTopo.classList.toggle('is-active', isGpuWorking(snap));

    const decModeEl = $('decMode');
    const sessAvgDec = sum.session_avg_decode_tps || 0;
    const actN = cnt.requests_active || 0;
    const maxSlots = (snap.slots && snap.slots.length) || m.max_seqs || 1;
    const specAvg = cnt.spec_avg_emit || 0;
    const liveSpec = sum.live_spec_emit || 0;
    const specTxt = specAvg > 0 ? ' · ' + (m.spec_mode || 'spec').toUpperCase() + ' ' + specAvg.toFixed(2) + 'x' : '';

    if (phase === 'generating') {
      const liveAvg = sum.live_avg_decode_tps || 0;
      decModeEl.className = 'k-note k-mint';
      decModeEl.textContent = liveAvg > 0 ? ('live · req avg ' + liveAvg.toFixed(1)) : 'live decode';
      const lSpecTxt = liveSpec > 0
        ? ' · ' + (m.spec_mode || 'spec').toUpperCase() + ' ' + liveSpec.toFixed(2) + 'x'
        : specTxt;
      $('decSub').textContent = fmtNum(sum.live_tokens || 0) + ' tok' + lSpecTxt + ' · ' + Math.max(1, actN) + '/' + maxSlots + ' busy';
    } else if (phase === 'tool_wait') {
      decModeEl.className = 'k-note k-ochre';
      decModeEl.textContent = 'tool · ' + toolsShort + (waitSecs > 0 ? ' (' + waitSecs + 's)' : '');
      $('decSub').textContent = 'awaiting tool result' + (sessAvgDec > 0 ? ' · avg ' + sessAvgDec.toFixed(1) : '') + specTxt;
    } else if (phase === 'prefilling') {
      decModeEl.className = 'k-note k-slate';
      decModeEl.textContent = 'prefilling prompt';
      $('decSub').textContent = 'reading ' + fmtNum(sum.live_prompt_tokens || 0) + ' tok · ' + maxSlots + (maxSlots === 1 ? ' slot' : ' slots') + specTxt;
    } else {
      decModeEl.className = 'k-note';
      decModeEl.textContent = (sessAvgDec > 0 ? ('avg ' + sessAvgDec.toFixed(1) + ' · ') : '') + 'peak ' + (sum.best_decode_tps || 0).toFixed(1);
      $('decSub').textContent = maxSlots + (maxSlots === 1 ? ' slot' : ' slots') + ' · idle' + specTxt;
    }

    const ppDisp = sum.last_prefill_tps || 0;
    const ppEl = $('ppVal');
    ppEl.textContent = Math.round(ppDisp).toLocaleString();
    ppEl.classList.toggle('live', phase === 'prefilling');
    const ppModeEl = $('ppMode');
    if (phase === 'prefilling') {
      ppModeEl.className = 'k-note k-slate';
      ppModeEl.textContent = 'reading ' + fmtNum(sum.live_prompt_tokens || 0) + ' tok';
      $('ppSub').textContent = 'prefilling active prompt...';
    } else {
      ppModeEl.className = 'k-note';
      ppModeEl.textContent = 'peak ' + Math.round(sum.best_prefill_tps || 0).toLocaleString();
      if ((sum.last_prompt_tokens || 0) > 0) {
        const cached = sum.last_cached_tokens || 0;
        const newTok = Math.max(0, sum.last_prompt_tokens - cached);
        const pct = Math.round((cached * 100) / sum.last_prompt_tokens);
        $('ppSub').textContent = cached > 0
          ? fmtNum(sum.last_prompt_tokens) + ' tok (' + fmtNum(newTok) + ' new · ' + pct + '% cached) · ' + fmtMs(sum.last_prefill_ms)
          : fmtNum(sum.last_prompt_tokens) + ' tok in ' + fmtMs(sum.last_prefill_ms) + ' · cold';
      } else {
        $('ppSub').textContent = 'no prompts processed yet';
      }
    }

    const cl = hw.cluster;
    const gpusAll = hw.gpus || [];
    if (cl && cl.enabled && cl.nodes && cl.nodes.length > 1) {
      const usedB = cl.combined_vram_used_bytes || cl.nodes.reduce((a, n) => a + (n.vram_used_bytes || 0), 0);
      const totB = cl.combined_vram_total_bytes || cl.nodes.reduce((a, n) => a + (n.vram_total_bytes || 0), 0);
      const avgU = cl.avg_gpu_util_pct != null
        ? cl.avg_gpu_util_pct
        : cl.nodes.reduce((a, n) => a + (n.gpu_util_pct || 0), 0) / cl.nodes.length;
      const maxT = cl.max_temp_c != null
        ? cl.max_temp_c
        : cl.nodes.reduce((m, n) => (n.temp_c != null && (m == null || n.temp_c > m) ? n.temp_c : m), null);
      const totP = cl.combined_power_w != null
        ? cl.combined_power_w
        : cl.nodes.reduce((a, n) => a + (n.power_w || 0), 0);
      const baseName = (cl.nodes[0] && cl.nodes[0].gpu_name) || (gpu0 && gpu0.name) || 'GPU';
      const badgeTxt = cl.link_badge || cl.interconnect || ('TP=' + (cl.world_size || cl.nodes.length));
      $('gpuShortName').textContent = cl.nodes.length + 'x ' + baseName + ' · ' + badgeTxt;
      $('vramSummary').textContent = (usedB / (1024 ** 3)).toFixed(1) + ' / ' + (totB / (1024 ** 3)).toFixed(1) + ' GB';
      $('vramSummary').title = cl.nodes.map((n) => 'Rank ' + n.rank + ': ' + ((n.vram_used_bytes || 0) / (1024 ** 3)).toFixed(1) + '/' + ((n.vram_total_bytes || 0) / (1024 ** 3)).toFixed(1) + ' GB').join(' · ');
      $('msGpu').textContent = Math.round(avgU || 0) + '%';
      const tStr = maxT != null ? Math.round(maxT) + 'C' : '--';
      const pStr = totP > 0 ? Math.round(totP) + 'W' : '--';
      $('msThermal').textContent = tStr + ' · ' + pStr;
    } else if (gpusAll.length > 1 && (m.gpu_count || 1) > 1) {
      const activeGpus = gpusAll.slice(0, m.gpu_count || gpusAll.length);
      const usedB = activeGpus.reduce((a, g) => a + (g.vram_used_bytes || 0), 0);
      const totB = activeGpus.reduce((a, g) => a + (g.vram_total_bytes || 0), 0);
      const avgU = activeGpus.reduce((a, g) => a + (g.gpu_util_pct || 0), 0) / activeGpus.length;
      const maxT = activeGpus.reduce((m, g) => (g.temp_c != null && (m == null || g.temp_c > m) ? g.temp_c : m), null);
      const totP = activeGpus.reduce((a, g) => a + (g.power_w || 0), 0);
      $('gpuShortName').textContent = activeGpus.length + 'x ' + activeGpus[0].name;
      $('vramSummary').textContent = (usedB / (1024 ** 3)).toFixed(1) + ' / ' + (totB / (1024 ** 3)).toFixed(1) + ' GB';
      $('msGpu').textContent = Math.round(avgU || 0) + '%';
      const tStr = maxT != null ? Math.round(maxT) + 'C' : '--';
      const pStr = totP > 0 ? Math.round(totP) + 'W' : '--';
      $('msThermal').textContent = tStr + ' · ' + pStr;
    } else if (gpu0) {
      $('gpuShortName').textContent = gpu0.name;
      const usedGb = gpu0.vram_used_bytes / (1024 ** 3);
      const totGb = gpu0.vram_total_bytes / (1024 ** 3);
      $('vramSummary').textContent = usedGb.toFixed(1) + ' / ' + totGb.toFixed(1) + ' GB';
      $('msGpu').textContent = Math.round(gpu0.gpu_util_pct || 0) + '%';
      const tStr = gpu0.temp_c != null ? Math.round(gpu0.temp_c) + 'C' : '--';
      const pStr = gpu0.power_w != null ? Math.round(gpu0.power_w) + 'W' : '--';
      $('msThermal').textContent = tStr + ' · ' + pStr;
    }

    $('cntReqs').textContent = String((snap.requests || []).length);
    $('cntSlots').textContent = actN + '/' + maxSlots;
    $('cntGpus').textContent = ((hw.gpus && hw.gpus.length) || 0) + ' GPU' + (((hw.gpus && hw.gpus.length) || 0) === 1 ? '' : 's');
    $('cntLogs').textContent = String((snap.logs || []).length);

    $('sumUptime').textContent = fmtUptime(sum.uptime_secs);
    $('kvBestDec').textContent = (sum.best_decode_tps || 0).toFixed(1) + ' tok/s';
    $('kvAvgDec').textContent = sessAvgDec > 0 ? sessAvgDec.toFixed(1) + ' tok/s' : '--';
    $('kvBestPp').textContent = Math.round(sum.best_prefill_tps || 0).toLocaleString() + ' tok/s';
    $('kvSpecAvg').textContent = specAvg > 0 ? specAvg.toFixed(2) + 'x' : '--';
    $('kvReqOkErr').textContent = fmtNum(cnt.requests_ok || 0) + ' / ' + fmtNum(cnt.requests_err || 0);
    $('kvPromptTot').textContent = fmtNum(cnt.prompt_tokens_total || 0);
    $('kvGenTot').textContent = fmtNum(cnt.generated_tokens_total || 0);
    $('kvCacheSaved').textContent = fmtNum(cnt.prefix_cache_tokens_saved_total || 0) + ' tok';

    const logs = snap.logs || [];
    const lastLog = logs.length ? logs[logs.length - 1] : null;
    if (lastLog) {
      $('sbTs').textContent = fmtTime(lastLog.ts_unix);
      $('sbSub').textContent = lastLog.subsystem;
      $('sbTicker').textContent = lastLog.message;
    }
    const totReqs = (cnt.requests_ok || 0) + ((snap.image && snap.image.images_generated) || 0);
    $('sbReqs').textContent = fmtNum(totReqs) + ' requests served';
    $('sbGen').textContent = fmtNum(cnt.generated_tokens_total || 0) + ' tokens written';
    $('sbUp').textContent = fmtUptime(sum.uptime_secs);
  }

  function filterRequestsList(reqs) {
    const kindF = state.reqFilterKind || 'all';
    const q = (state.reqQuery || '').trim().toLowerCase();
    return (reqs || []).filter((r) => {
      const k = String(r.kind || '').toLowerCase();
      const isMedia = k === 'image' || k === 'video' || k === '3d' || k === 'audio';
      if (kindF === 'chat' && (isMedia || k === 'responses' || k === 'messages')) return false;
      if (kindF === 'responses' && k !== 'responses') return false;
      if (kindF === 'messages' && k !== 'messages') return false;
      if (kindF === 'media' && !isMedia) return false;
      if (q) {
        const hay = [r.id, r.kind, r.model, r.finish_reason, r.extra].filter(Boolean).join(' ').toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }

  function renderRequests(snap) {
    const allReqs = snap.requests || [];
    const reqs = filterRequestsList(allReqs);
    const tb = $('reqTbody');
    if (!reqs.length) {
      const msg = allReqs.length
        ? 'No requests match the active filter.'
        : ('No completed requests yet. Open Studio or send traffic to :' + esc(snap.api_port || 8088) + '.');
      tb.innerHTML = '<tr><td colspan="12" class="empty">' + msg + '</td></tr>';
      return;
    }
    tb.innerHTML = reqs.map((r) => {
      const isMedia = r.kind === 'image' || r.kind === 'video' || r.kind === '3d' || r.kind === 'audio';
      const isTool = !isMedia && (r.finish_reason === 'tool_calls' || r.finish_reason === 'tool_use' || !!r.extra);
      const epShort = r.kind === 'messages' ? 'msg' : r.kind === 'responses' ? 'resp' : (r.kind || 'llm');
      let typeLabel = r.kind === 'image' ? 'flux3' : epShort;
      let typeTitle = r.kind || 'llm';
      if (isTool && r.extra) {
        const parts = String(r.extra).split(', ').filter(Boolean);
        const firstTool = parts[0] || 'tool';
        const shortTool = firstTool.length > 14 ? firstTool.slice(0, 13) + '…' : firstTool;
        typeLabel = epShort + ' · ' + shortTool + (parts.length > 1 ? ' +' + (parts.length - 1) : '');
        typeTitle = 'Tool call: ' + r.extra;
      } else if (isTool) {
        typeLabel = epShort + ' · tool';
        typeTitle = 'Tool call';
      }
      const typeCls = r.status === 'error' ? 'c-rose' : (r.kind === '3d' ? 'c-mint' : (isMedia || isTool ? 'c-ochre' : 'c-slate'));
      const cachePct = r.prompt_tokens > 0 ? Math.round((r.cached_tokens * 100) / r.prompt_tokens) + '%' : '--';
      const decTitle = r.spec_avg_emit > 0 ? ('Spec emit ' + r.spec_avg_emit.toFixed(2) + 'x') : '';
      const slotTxt = typeof r.slot_id === 'number' ? ('S' + (r.slot_id + 1)) : '--';
      const itlVal = r.itl_ms > 0
        ? r.itl_ms
        : (!isMedia && r.decode_tps > 0.1 ? (1000 / r.decode_tps) : 0);
      const itlTxt = !isMedia && itlVal > 0 ? (itlVal.toFixed(1) + 'ms') : '--';
      return '<tr data-req-id="' + esc(r.id) + '" title="Click to inspect request trace">'
        + '<td class="c-dim">' + esc(fmtTime(r.ts_unix)) + '</td>'
        + '<td class="c-ink">' + esc(r.id) + '</td>'
        + '<td class="' + typeCls + '" title="' + esc(typeTitle) + '">' + esc(typeLabel) + '</td>'
        + '<td class="num c-dim">' + esc(slotTxt) + '</td>'
        + '<td class="num">' + (isMedia ? '--' : fmtNum(r.prompt_tokens)) + '</td>'
        + '<td class="num">' + (isMedia ? '--' : esc(cachePct)) + '</td>'
        + '<td class="num">' + (isMedia ? esc(r.extra || r.kind) : fmtNum(r.output_tokens)) + '</td>'
        + '<td class="num">' + esc(fmtMs(r.ttft_ms)) + '</td>'
        + '<td class="num">' + esc(itlTxt) + '</td>'
        + '<td class="num c-slate">' + (isMedia ? '--' : Math.round(r.prefill_tps || 0).toLocaleString()) + '</td>'
        + '<td class="num c-mint" title="' + esc(decTitle) + '">' + (isMedia ? '--' : (r.decode_tps || 0).toFixed(1)) + '</td>'
        + '<td class="num">' + esc(fmtMs(r.duration_ms)) + '</td>'
        + '</tr>';
    }).join('');
  }

  function renderRequestDrawer(snap) {
    const drawer = $('reqInspectorDrawer');
    if (!drawer || drawer.classList.contains('hidden')) return;
    const reqs = (snap && snap.requests) || [];
    if ($('drawerReqCount')) $('drawerReqCount').textContent = reqs.length + ' traces';
    const listEl = $('drawerReqList');
    const detailEl = $('drawerReqDetail');
    if (!reqs.length) {
      if (listEl) listEl.innerHTML = '<div class="empty">No API requests recorded yet.</div>';
      if (detailEl) detailEl.innerHTML = '<div class="empty">Send a chat or API request to populate live traces.</div>';
      return;
    }
    let active = reqs.find((r) => r.id === state.selectedReqId) || reqs[0];
    state.selectedReqId = active.id;
    if (listEl) {
      listEl.innerHTML = reqs.map((r) => {
        const isAct = r.id === active.id;
        const stCls = r.status === 'error' ? 'c-rose' : (r.status === 'cancelled' ? 'c-ochre' : 'c-mint');
        const speed = r.decode_tps > 0 ? (r.decode_tps.toFixed(1) + ' t/s') : fmtMs(r.duration_ms);
        return '<div class="dr-item' + (isAct ? ' active' : '') + '" data-req-id="' + esc(r.id) + '">'
          + '<div class="dr-item-top"><strong class="c-ink">' + esc(r.id) + '</strong><span class="' + stCls + '">' + esc(r.kind || 'llm') + '</span></div>'
          + '<div class="dr-item-sub"><span>' + esc(fmtTime(r.ts_unix)) + (typeof r.slot_id === 'number' ? (' · S' + (r.slot_id + 1)) : '') + '</span><span>' + esc(speed) + ' · ' + esc(fmtMs(r.ttft_ms)) + '</span></div>'
          + '</div>';
      }).join('');
    }
    if (detailEl && active) {
      const dur = Math.max(0.1, active.duration_ms || 0);
      const preMs = Math.min(dur, Math.max(0, active.ttft_ms || 0));
      const decMs = Math.max(0, dur - preMs);
      const prePct = Math.min(100, (preMs * 100) / dur);
      const decPct = Math.max(0, 100 - prePct);
      const cachePct = active.prompt_tokens > 0 ? ((active.cached_tokens * 100) / active.prompt_tokens).toFixed(1) + '%' : '--';
      const newTok = Math.max(0, (active.prompt_tokens || 0) - (active.cached_tokens || 0));
      const itl = active.itl_ms > 0 ? active.itl_ms : (active.decode_tps > 0.1 ? (1000 / active.decode_tps) : 0);
      const stCls = active.status === 'error' ? 'sec-pill-locked' : 'sec-pill-open';
      detailEl.innerHTML =
        '<div class="sec-head">'
        + '<span class="sec-title">' + esc(active.id) + ' · ' + esc((active.kind || 'llm').toUpperCase()) + '</span>'
        + '<div class="inline-ctrls">'
        + '<span class="sec-pill ' + stCls + '">' + esc((active.status || 'ok').toUpperCase()) + '</span>'
        + '<button type="button" class="btn-line" id="btnCopyReqJson">Copy JSON</button>'
        + '</div>'
        + '</div>'
        + '<div class="wf-wrap">'
        + '<div class="wf-bar"><div class="wf-prefill" style="width:' + prePct.toFixed(1) + '%"></div><div class="wf-decode" style="width:' + decPct.toFixed(1) + '%"></div></div>'
        + '<div class="wf-legend"><span><i class="sw sw-slate"></i> Prefill / TTFT ' + esc(fmtMs(preMs)) + ' (' + prePct.toFixed(0) + '%)</span><span><i class="sw sw-mint"></i> Decode ' + esc(fmtMs(decMs)) + ' (' + decPct.toFixed(0) + '%)</span></div>'
        + '</div>'
        + '<div class="kv-list">'
        + '<div class="kv-row"><span>Model</span><strong>' + esc(active.model || '--') + '</strong></div>'
        + '<div class="kv-row"><span>Slot / Finish</span><strong>' + (typeof active.slot_id === 'number' ? ('Slot ' + (active.slot_id + 1)) : 'N/A') + ' · ' + esc(active.finish_reason || 'stop') + '</strong></div>'
        + '<div class="kv-row"><span>Prompt / New / Cached</span><strong>' + fmtNum(active.prompt_tokens) + ' / ' + fmtNum(newTok) + ' / ' + fmtNum(active.cached_tokens) + ' (' + esc(cachePct) + ')</strong></div>'
        + '<div class="kv-row"><span>Output Tokens</span><strong class="c-mint">' + fmtNum(active.output_tokens) + '</strong></div>'
        + '<div class="kv-row"><span>Decode Speed</span><strong class="c-mint">' + (active.decode_tps > 0 ? (active.decode_tps.toFixed(2) + ' tok/s') : '--') + '</strong></div>'
        + '<div class="kv-row"><span>Prefill Speed</span><strong class="c-slate">' + (active.prefill_tps > 0 ? (Math.round(active.prefill_tps).toLocaleString() + ' tok/s') : '--') + '</strong></div>'
        + '<div class="kv-row"><span>TTFT / ITL</span><strong>' + esc(fmtMs(active.ttft_ms)) + ' / ' + (itl > 0 ? (itl.toFixed(2) + ' ms/tok') : '--') + '</strong></div>'
        + '<div class="kv-row"><span>Total Latency</span><strong>' + esc(fmtMs(active.duration_ms)) + '</strong></div>'
        + '<div class="kv-row"><span>Speculative Emit</span><strong class="c-ochre">' + (active.spec_avg_emit > 0 ? (active.spec_avg_emit.toFixed(2) + 'x tok/step') : '--') + '</strong></div>'
        + (active.extra ? ('<div class="kv-row"><span>Details / Tools</span><strong>' + esc(active.extra) + '</strong></div>') : '')
        + '</div>';
      const copyBtn = $('btnCopyReqJson');
      if (copyBtn) {
        copyBtn.onclick = () => {
          if (navigator.clipboard) {
            navigator.clipboard.writeText(JSON.stringify(active, null, 2));
            showToast('Copied trace JSON for ' + active.id);
          }
        };
      }
    }
  }

  function openRequestDrawer(reqId) {
    if (reqId) state.selectedReqId = reqId;
    if ($('reqInspectorDrawer')) {
      $('reqInspectorDrawer').classList.remove('hidden');
      if (state.snap) renderRequestDrawer(state.snap);
    }
  }

  function renderSnippetsModal() {
    const snap = state.snap || {};
    const m = snap.model || {};
    const host = window.location.hostname || '127.0.0.1';
    const port = snap.api_port || (state.bootstrap && state.bootstrap.api_port) || 8088;
    const base = 'http://' + host + ':' + port;
    const model = m.name || (state.bootstrap && state.bootstrap.model_name) || 'rad-model';
    const needKey = (snap.security && typeof snap.security.require_api_key === 'boolean')
      ? snap.security.require_api_key
      : state.authRequired;
    const keyVal = needKey ? 'YOUR_RAD_API_KEY' : 'rad-local';
    if ($('snipLiveUrl')) $('snipLiveUrl').textContent = base + '/v1';
    if ($('snipActiveModel')) $('snipActiveModel').textContent = model;
    if ($('snipAuthMode')) $('snipAuthMode').textContent = needKey ? 'API Key Required' : 'Open Local-Net (any key accepted)';

    const tab = state.snipClientTab || 'openai';
    const blocks = [];
    if (tab === 'openai') {
      blocks.push({
        title: 'Python (openai SDK)',
        code: 'from openai import OpenAI\n\nclient = OpenAI(\n    base_url="' + base + '/v1",\n    api_key="' + keyVal + '",\n)\n\nstream = client.chat.completions.create(\n    model="' + model + '",\n    messages=[{"role": "user", "content": "Explain speculative decoding in 3 bullets."}],\n    stream=True,\n)\nfor chunk in stream:\n    print(chunk.choices[0].delta.content or "", end="", flush=True)',
      });
      blocks.push({
        title: 'TypeScript / Node.js (openai SDK)',
        code: 'import OpenAI from "openai";\n\nconst client = new OpenAI({\n  baseURL: "' + base + '/v1",\n  apiKey: "' + keyVal + '",\n});\n\nconst res = await client.chat.completions.create({\n  model: "' + model + '",\n  messages: [{ role: "user", content: "Hello from RAD!" }],\n});\nconsole.log(res.choices[0].message.content);',
      });
    } else if (tab === 'anthropic') {
      blocks.push({
        title: 'Python (anthropic SDK)',
        code: 'import anthropic\n\nclient = anthropic.Anthropic(\n    base_url="' + base + '",\n    api_key="' + keyVal + '",\n)\n\nmsg = client.messages.create(\n    model="' + model + '",\n    max_tokens=1024,\n    messages=[{"role": "user", "content": "Hello via Anthropic API on RAD!"}],\n)\nprint(msg.content[0].text)',
      });
      blocks.push({
        title: 'TypeScript (@anthropic-ai/sdk)',
        code: 'import Anthropic from "@anthropic-ai/sdk";\n\nconst client = new Anthropic({\n  baseURL: "' + base + '",\n  apiKey: "' + keyVal + '",\n});\n\nconst msg = await client.messages.create({\n  model: "' + model + '",\n  max_tokens: 1024,\n  messages: [{ role: "user", content: "Summarize RAD KV prefix caching." }],\n});\nconsole.log(msg.content);',
      });
    } else if (tab === 'cybara') {
      blocks.push({
        title: 'Cybara Provider Config (OpenAI-Compatible)',
        code: JSON.stringify({
          provider: 'rad-local',
          protocol: 'openai',
          baseUrl: base + '/v1',
          apiKey: keyVal,
          defaultModel: model,
          streaming: true,
          supportsTools: true,
        }, null, 2),
      });
      blocks.push({
        title: 'Cybara Anthropic / Realtime Endpoints',
        code: JSON.stringify({
          anthropicBaseUrl: base,
          realtimeWsUrl: 'ws://' + host + ':' + port + '/v1/realtime',
          decisionsUrl: base + '/v1/systemone',
          model: model,
        }, null, 2),
      });
    } else if (tab === 'ide') {
      blocks.push({
        title: 'Claude Code CLI (Shell Environment)',
        code: 'export ANTHROPIC_BASE_URL="' + base + '"\nexport ANTHROPIC_AUTH_TOKEN="' + keyVal + '"\nexport ANTHROPIC_MODEL="' + model + '"\nclaude',
      });
      blocks.push({
        title: 'Cursor / Cline / Roo Code (OpenAI-Compatible Settings)',
        code: JSON.stringify({
          'OpenAI Base URL': base + '/v1',
          'API Key': keyVal,
          'Model ID': model,
        }, null, 2),
      });
    } else {
      blocks.push({
        title: 'cURL · /v1/chat/completions (Streaming)',
        code: 'curl ' + base + '/v1/chat/completions \\\n  -H "Content-Type: application/json" \\\n' + (needKey ? '  -H "Authorization: Bearer $RAD_API_KEY" \\\n' : '') + '  -d \'{"model":"' + model + '","messages":[{"role":"user","content":"Hello RAD"}],"stream":true}\'',
      });
      blocks.push({
        title: 'cURL · /v1/responses',
        code: 'curl ' + base + '/v1/responses \\\n  -H "Content-Type: application/json" \\\n' + (needKey ? '  -H "Authorization: Bearer $RAD_API_KEY" \\\n' : '') + '  -d \'{"model":"' + model + '","input":"List 3 benefits of prefix KV caching."}\'',
      });
      blocks.push({
        title: 'cURL · /v1/systemone (Calibrated Decisions)',
        code: 'curl ' + base + '/v1/systemone \\\n  -H "Content-Type: application/json" \\\n  -d \'{"state":{"amount":4250,"po_matched":true},"questions":{"action":{"type":"choice","criteria":{"approve":"Valid PO","review":"Manual check"}}}}\'',
      });
    }

    const body = $('snipModalBody');
    if (!body) return;
    body.innerHTML = blocks.map((b, idx) =>
      '<div class="snip">'
      + '<div class="snip-head"><span>' + esc(b.title) + '</span><button type="button" class="btn-line snip-modal-copy" data-sidx="' + idx + '">Copy</button></div>'
      + '<pre id="snipModalCode' + idx + '">' + esc(b.code) + '</pre>'
      + '</div>'
    ).join('');
  }

  function segHtml(frac, cls) {
    const lit = Math.round(Math.max(0, Math.min(1, frac)) * 10);
    let out = '<div class="seg-bar">';
    for (let i = 0; i < 10; i++) {
      out += '<i class="seg' + (i < lit ? ' ' + cls : '') + '"></i>';
    }
    return out + '</div>';
  }

  function renderSlots(snap) {
    const slots = snap.slots || [];
    const m = snap.model || {};
    const cnt = snap.counters || {};
    const sum = snap.summary || {};
    const img = snap.image || {};
    const hw = snap.hardware || {};
    const gpus = hw.gpus || [];
    const mf = snap.mflashkv || {};

    const vramUsed = gpus.reduce((a, g) => a + (g.vram_used_bytes || 0), 0);
    const vramTot = gpus.reduce((a, g) => a + (g.vram_total_bytes || 0), 0);
    const l1Used = gpus.reduce((a, g) => a + (g.l1_used_bytes || 0), 0);
    const l1Tot = gpus.reduce((a, g) => a + (g.l1_total_bytes || 0), 0);
    const vPct = vramTot > 0 ? Math.min(100, (vramUsed * 100) / vramTot) : 0;
    const l1Pct = l1Tot > 0 ? Math.min(Math.max(0, 100 - vPct), (l1Used * 100) / l1Tot * 0.25) : 0;
    const mfPct = mf.enabled && mf.ram_budget_bytes > 0
      ? Math.min(Math.max(0, 100 - vPct - l1Pct), (mf.ram_used_bytes * 100) / mf.ram_budget_bytes * 0.2)
      : 0;
    if ($('mtBarVram')) $('mtBarVram').style.width = vPct.toFixed(1) + '%';
    if ($('mtBarL1')) $('mtBarL1').style.width = l1Pct.toFixed(1) + '%';
    if ($('mtBarMflash')) $('mtBarMflash').style.width = mfPct.toFixed(1) + '%';
    if ($('mtVramVal')) $('mtVramVal').textContent = vramTot > 0 ? (fmtBytes(vramUsed) + ' / ' + fmtBytes(vramTot) + ' (' + vPct.toFixed(0) + '%)') : '--';
    if ($('mtL1Val')) $('mtL1Val').textContent = l1Tot > 0 ? ((l1Used / (1024 ** 2)).toFixed(1) + ' / ' + (l1Tot / (1024 ** 2)).toFixed(0) + ' MB') : 'N/A (GPU)';
    if ($('mtPrefixVal')) $('mtPrefixVal').textContent = fmtNum(sum.prefix_cache_tokens_held || 0) + ' tok · ' + (sum.prefix_cache_entries || 0) + ' snap';
    if ($('mtMflashVal')) $('mtMflashVal').textContent = mf.enabled ? (fmtBytes(mf.ram_used_bytes || 0) + ' RAM · ' + fmtBytes(mf.ssd_used_bytes || 0) + ' NVMe') : 'Disabled';
    if ($('mtKvBlocksVal')) $('mtKvBlocksVal').textContent = fmtNum(cnt.kv_blocks_used || 0) + ' / ' + fmtNum(cnt.kv_blocks_total || 0) + ' (' + fmtNum(cnt.kv_blocks_shared || 0) + ' shared)';
    if ($('mtHostVal')) $('mtHostVal').textContent = fmtBytes(hw.ram_used_bytes) + ' / ' + fmtBytes(hw.ram_total_bytes);
    if ($('mtSummaryBadge')) $('mtSummaryBadge').textContent = (m.kv_cache_mode || 'f16').toUpperCase() + ' KV · ' + slots.length + ' slots · ' + fmtNum(cnt.prefix_cache_tokens_saved_total || 0) + ' tok saved';

    $('slotsGrid').innerHTML = slots.map((s) => {
      const busy = s.status !== 'idle';
      const isPre = s.status === 'prefilling';
      const tps = busy ? (s.live_decode_tps || s.live_avg_tps) : s.last_decode_tps;
      const itlMs = tps > 0.1 ? (1000 / tps) : 0;
      const ctxFrac = s.ctx_limit > 0 ? s.ctx_used / s.ctx_limit : 0;
      const cachePct = s.prompt_tokens > 0 ? Math.round((s.cached_tokens * 100) / s.prompt_tokens) : 0;
      const specAvg = s.spec_rounds > 0 ? (s.spec_accepted / s.spec_rounds) : 0;
      const specFrac = Math.min(1, specAvg / 4.0);
      const epTag = s.endpoint ? ' · ' + esc(s.endpoint) : '';
      const rowCls = isPre ? ' slot-prefill' : (busy ? ' slot-busy' : '');
      return '<div class="slot-row' + rowCls + '">'
        + '<div class="slot-head">'
        + '<span class="slot-title">Slot ' + (s.id + 1) + '</span>'
        + '<span class="c-dim">·</span>'
        + '<span class="slot-state ' + (busy ? 'busy' : '') + '">' + esc(s.status) + '</span>'
        + '<span class="c-dim">' + epTag + ' · ' + esc((m.kv_cache_mode || 'f16').toUpperCase()) + (itlMs > 0 ? (' · ' + itlMs.toFixed(1) + 'ms ITL') : '') + '</span>'
        + '</div>'
        + '<div class="slot-cols">'
        + '<div class="scol">'
        + '<span class="scol-k">' + (busy ? 'CURRENT REQUEST' : 'LAST REQUEST') + '</span>'
        + '<span class="scol-big ' + (busy ? 'c-mint' : '') + '">' + (tps || 0).toFixed(1) + ' tok/s</span>'
        + '<div class="scol-kv"><span>' + (busy ? 'Req avg' : 'Output') + '</span><b>' + (busy ? (s.live_avg_tps || 0).toFixed(1) + ' tok/s' : fmtNum(s.generated_tokens) + ' tok') + '</b></div>'
        + '<div class="scol-kv"><span>' + (busy ? 'Output' : 'Prompt') + '</span><b>' + fmtNum(busy ? s.generated_tokens : s.prompt_tokens) + ' tok</b></div>'
        + '</div>'
        + '<div class="scol">'
        + '<span class="scol-k">CONTEXT</span>'
        + '<span class="scol-big">' + fmtNum(s.ctx_used) + ' <span class="c-dim">/ ' + fmtNum(s.ctx_limit) + ' · ' + (ctxFrac * 100).toFixed(1) + '%</span></span>'
        + '<div class="hair-bar"><div class="hair-fill slate" style="width:' + Math.min(100, Math.max(ctxFrac * 100, s.ctx_used > 0 ? 1 : 0)).toFixed(2) + '%"></div></div>'
        + '<div class="scol-kv"><span>Cache hit</span><b>' + cachePct + '%</b></div>'
        + '<div class="scol-kv"><span>Cached prefix</span><b>' + fmtNum(s.cached_tokens) + '</b></div>'
        + '</div>'
        + '<div class="scol">'
        + '<span class="scol-k">SPECULATION</span>'
        + '<span class="scol-big">' + (specAvg > 0 ? specAvg.toFixed(2) + 'x emit' : 'standby') + '</span>'
        + segHtml(specFrac, 'on-mint')
        + '<div class="scol-kv"><span>Mode</span><b>' + esc((s.spec_mode || 'none').toUpperCase()) + '</b></div>'
        + '<div class="scol-kv"><span>Accepted</span><b>' + fmtNum(s.spec_accepted) + ' / ' + fmtNum(s.spec_rounds) + 'r</b></div>'
        + '</div>'
        + '<div class="scol">'
        + '<span class="scol-k">PREFILL</span>'
        + '<span class="scol-big">' + Math.round(s.last_prefill_tps || 0).toLocaleString() + ' tok/s</span>'
        + segHtml(cachePct / 100, 'on-slate')
        + '<div class="scol-kv"><span>Chunk size</span><b>' + (m.prefill_chunk_size || 512) + '</b></div>'
        + '<div class="scol-kv"><span>KV mode</span><b>' + esc((m.kv_cache_mode || 'f16').toUpperCase()) + '</b></div>'
        + '</div>'
        + '</div>'
        + '</div>';
    }).join('');

    $('kvFmtVal').textContent = (m.kv_cache_mode || 'f16').toUpperCase();
    $('pcEntries').textContent = String(sum.prefix_cache_entries || 0);
    $('pcHeld').textContent = fmtNum(sum.prefix_cache_tokens_held || 0) + ' tok';
    $('pcHits').textContent = fmtNum(cnt.prefix_cache_hits_total || 0);
    $('pcSaved').textContent = fmtNum(cnt.prefix_cache_tokens_saved_total || 0) + ' tok';
    $('pfChunk').textContent = String(m.prefill_chunk_size || 512);
    if ($('mfBackend')) {
      $('mfBackend').textContent = mf.enabled ? ((mf.backend || 'ram-4k').toUpperCase() + ' · ' + (mf.entries || 0) + ' snap') : 'Disabled';
      $('mfPool').textContent = mf.enabled
        ? (fmtBytes(mf.ram_used_bytes || 0) + ' / ' + fmtBytes(mf.ram_budget_bytes || 0)
            + (mf.ssd_budget_bytes > 0 ? (' · SSD ' + fmtBytes(mf.ssd_used_bytes || 0)) : ''))
        : '--';
      $('mfHits').textContent = fmtNum(mf.hits || 0) + ' / ' + fmtNum(mf.lookahead_hits || 0);
      $('mfBlocks').textContent = fmtNum(mf.blocks_read || 0) + ' / ' + fmtNum(mf.blocks_written || 0);
    }

    $('imgPipeStatus').textContent = img.loaded
      ? (img.status === 'generating' ? 'Generating' : img.status === 'loading' ? 'Loading...' : img.status === 'standby' ? 'Standby' : 'Ready')
      : 'Disabled';
    $('fpModel').textContent = img.loaded ? img.model_id : 'Not loaded';
    $('fpCount').textContent = String(img.images_generated || 0);
    $('fpSize').textContent = img.images_generated > 0 ? img.width + 'x' + img.height + ' · ' + img.steps + 'st' : '--';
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
    $('hwCpuUtil').textContent = (hw.cpu_cores || 0) + ' threads · ' + (hw.cpu_util_pct || 0).toFixed(1) + '%';
    $('hwRam').textContent = fmtBytes(hw.ram_used_bytes) + ' / ' + fmtBytes(hw.ram_total_bytes);
    $('hwOs').textContent = hw.os_arch || '--';
    $('hwArchName').textContent = arch.arch_name || m.name || '--';

    const cl = hw.cluster;
    const clSec = $('clusterSection');
    if (clSec) {
      if (cl && cl.enabled && cl.nodes && cl.nodes.length > 0) {
        clSec.classList.remove('hidden');
        if ($('clusterTopology')) {
          const cUsed = cl.combined_vram_used_bytes || cl.nodes.reduce((a, n) => a + (n.vram_used_bytes || 0), 0);
          const cTot = cl.combined_vram_total_bytes || cl.nodes.reduce((a, n) => a + (n.vram_total_bytes || 0), 0);
          const memSum = cTot > 0 ? (' · Combined ' + (cUsed / (1024 ** 3)).toFixed(1) + ' / ' + (cTot / (1024 ** 3)).toFixed(1) + ' GB') : '';
          const l1Sum = cl.combined_l1_total_bytes > 0
            ? (' · L1 ' + ((cl.combined_l1_used_bytes || 0) / (1024 ** 2)).toFixed(0) + '/' + (cl.combined_l1_total_bytes / (1024 ** 2)).toFixed(0) + ' MB')
            : '';
          const badge = cl.link_badge || cl.interconnect || '';
          const chInfo = cl.active_channels > 0 ? (' (' + cl.active_channels + 'ch' + (cl.retrains > 0 ? (', ' + cl.retrains + ' retrains') : '') + ')') : '';
          $('clusterTopology').textContent = (cl.topology || ('TP=' + cl.nodes.length)) + memSum + l1Sum + (badge ? (' · ' + badge + chInfo) : '');
        }
        $('clusterGrid').innerHTML = cl.nodes.map((n) => {
          const pct = n.vram_total_bytes > 0 ? (n.vram_used_bytes * 100) / n.vram_total_bytes : 0;
          const memTxt = n.vram_total_bytes > 0
            ? (fmtBytes(n.vram_used_bytes) + ' / ' + fmtBytes(n.vram_total_bytes) + ' (' + pct.toFixed(1) + '%)')
            : (n.ram_total_bytes > 0 ? (fmtBytes(n.ram_used_bytes) + ' / ' + fmtBytes(n.ram_total_bytes)) : 'Remote peer');
          const l1Row = n.l1_total_bytes > 0
            ? '<div class="scol-kv"><span>L1 SRAM</span><b>' + ((n.l1_used_bytes || 0) / (1024 ** 2)).toFixed(1) + ' / ' + (n.l1_total_bytes / (1024 ** 2)).toFixed(0) + ' MB</b></div>'
            : '';
          const linkTxt = (n.link_badge || n.link_speed || n.interconnect || '--')
            + (n.eth_active_channels > 0 ? (' · ' + n.eth_active_channels + 'ch') : '')
            + (n.eth_retrains > 0 ? (' · ' + n.eth_retrains + ' retr') : '');
          const clkCell = n.sclk_mhz != null
            ? '<div class="gstat"><span>AICLK</span><strong>' + n.sclk_mhz + ' MHz</strong></div>'
            : '<div class="gstat"><span>Utilization</span><strong>' + Math.round(n.gpu_util_pct || 0) + '%</strong></div>';
          return '<div class="gpu-item">'
            + '<div class="gpu-top">'
            + '<span class="gpu-name">Rank ' + esc(n.rank) + ' · ' + esc(n.gpu_name || 'RAD Node') + '</span>'
            + '<span class="cluster-role">' + esc((n.role || 'node').toUpperCase()) + ' · ' + esc(n.status || 'online') + '</span>'
            + '</div>'
            + '<div class="scol-kv"><span>Host / Link</span><b class="cluster-link">' + esc(n.host || 'local') + ' · ' + esc(linkTxt) + '</b></div>'
            + '<div class="scol-kv"><span>GDDR6 / VRAM</span><b>' + esc(memTxt) + '</b></div>'
            + l1Row
            + '<div class="hair-bar"><div class="hair-fill" style="width:' + Math.min(100, pct).toFixed(1) + '%"></div></div>'
            + '<div class="gpu-grid">'
            + clkCell
            + '<div class="gstat"><span>Temp</span><strong>' + (n.temp_c != null ? Number(n.temp_c).toFixed(1) + ' C' : '--') + '</strong></div>'
            + '<div class="gstat"><span>Power</span><strong>' + (n.power_w != null ? Number(n.power_w).toFixed(1) + ' W' : '--') + '</strong></div>'
            + '<div class="gstat"><span>Link</span><strong>' + esc(n.link_speed || n.interconnect || '--') + '</strong></div>'
            + '</div>'
            + '</div>';
        }).join('');
        if ($('cntGpus')) {
          $('cntGpus').textContent = cl.nodes.length + ' NODES';
        }
      } else {
        clSec.classList.add('hidden');
      }
    }

    const gpus = hw.gpus || [];
    $('gpuGrid').innerHTML = gpus.length ? gpus.map((g) => {
      const pct = g.vram_total_bytes > 0 ? (g.vram_used_bytes * 100) / g.vram_total_bytes : 0;
      const isTt = (g.vendor || '').toLowerCase() === 'tenstorrent';
      const l1Row = g.l1_total_bytes > 0
        ? '<div class="scol-kv"><span>L1 SRAM</span><b>' + ((g.l1_used_bytes || 0) / (1024 ** 2)).toFixed(1) + ' / ' + (g.l1_total_bytes / (1024 ** 2)).toFixed(0) + ' MB</b></div>'
        : '';
      const ethStat = isTt
        ? '<div class="gstat"><span>800G Fabric</span><strong>' + (g.eth_active_channels > 0 ? (g.eth_active_channels + 'ch UP' + (g.eth_retrains > 0 ? (' · ' + g.eth_retrains + 'r') : '')) : 'Unlinked') + '</strong></div>'
        : '<div class="gstat"><span>Mem clock</span><strong>' + (g.mclk_mhz != null ? g.mclk_mhz + ' MHz' : '--') + '</strong></div>';
      return '<div class="gpu-item">'
        + '<div class="gpu-top">'
        + '<span class="gpu-name">' + esc(g.name) + '</span>'
        + '<span class="sec-sub">' + esc(g.card) + ' · ' + esc(g.vendor) + '</span>'
        + '</div>'
        + '<div class="scol-kv"><span>' + (isTt ? 'GDDR6' : 'VRAM') + '</span><b>' + fmtBytes(g.vram_used_bytes) + ' / ' + fmtBytes(g.vram_total_bytes) + ' (' + pct.toFixed(1) + '%)</b></div>'
        + l1Row
        + '<div class="hair-bar"><div class="hair-fill" style="width:' + Math.min(100, pct).toFixed(1) + '%"></div></div>'
        + '<div class="gpu-grid">'
        + '<div class="gstat"><span>Utilization</span><strong>' + Math.round(g.gpu_util_pct || 0) + '%</strong></div>'
        + '<div class="gstat"><span>Edge temp</span><strong>' + (g.temp_c != null ? g.temp_c.toFixed(1) + ' C' : '--') + '</strong></div>'
        + '<div class="gstat"><span>Junction</span><strong>' + (g.junction_temp_c != null ? g.junction_temp_c.toFixed(1) + ' C' : '--') + '</strong></div>'
        + '<div class="gstat"><span>Power</span><strong>' + (g.power_w != null ? g.power_w.toFixed(1) + ' W' : '--') + '</strong></div>'
        + '<div class="gstat"><span>' + (isTt ? 'AICLK' : 'Core clock') + '</span><strong>' + (g.sclk_mhz != null ? g.sclk_mhz + ' MHz' : '--') + '</strong></div>'
        + ethStat
        + '</div>'
        + '</div>';
    }).join('') : '<div class="empty">No GPU telemetry detected on this host.</div>';

    const caps = [
      ['Backend', hw.backend || 'Native'],
      ['KV Cache', (m.kv_cache_mode || 'f16').toUpperCase()],
      ['Max Context', fmtNum(m.max_ctx || 0)],
      ['Speculative', (m.spec_mode || 'none').toUpperCase()],
    ];
    if (arch.n_linear_layers) caps.push(['GDN Layers', String(arch.n_linear_layers)]);
    if (arch.n_attn_layers) caps.push(['QSA Layers', String(arch.n_attn_layers)]);
    if (arch.n_expert) caps.push(['MoE', arch.n_expert + 'x' + arch.n_expert_used]);
    if (arch.hc_mult > 1) caps.push(['Hyper-Conn', arch.hc_mult + '-stream']);
    if (arch.n_ple_layers) caps.push(['PLE', arch.n_ple_layers + 'L']);
    if (arch.n_mtp_layers) caps.push(['MTP Heads', String(arch.n_mtp_layers)]);
    if (snap.mflashkv && snap.mflashkv.enabled) caps.push(['MFlashKV', (snap.mflashkv.backend || 'ram-4k').toUpperCase()]);
    if (m.image_model) caps.push(['Image', m.image_model]);
    if (m.audio_model) caps.push(['Audio', m.audio_model]);
    if (m.video_model) caps.push(['Video', m.video_model]);
    if (m.mesh3d_model) caps.push(['3D', m.mesh3d_model]);
    $('featureChips').innerHTML = caps.map(([k, v]) =>
      '<span class="cap-item"><span class="c-dim">' + esc(k) + '</span><span class="c-ink">' + esc(v) + '</span></span>'
    ).join('');
  }

  function syncUnloadPresetPills(enabled, secs) {
    const pills = document.querySelectorAll('#unloadPresets .f-btn');
    pills.forEach((p) => {
      const v = parseInt(p.dataset.secs || '0', 10);
      const isMatch = (!enabled && v === 0) || (enabled && v > 0 && v === secs);
      p.classList.toggle('active', isMatch);
    });
  }

  function renderSettings(snap) {
    const s = snap.settings;
    if (s && !state.settingsDirty) {
      $('setOverrideSampling').checked = !!s.override_sampling;
      if ($('setForceOverride')) $('setForceOverride').checked = !!s.force_override_all;
      $('setTemp').value = Number(s.default_temperature).toFixed(2);
      $('setTopP').value = Number(s.default_top_p).toFixed(2);
      $('setTopK').value = s.default_top_k;
      if ($('setMinP')) $('setMinP').value = Number(s.default_min_p || 0).toFixed(2);
      if ($('setRepPen')) $('setRepPen').value = Number(s.default_repetition_penalty || 1.0).toFixed(2);
      $('setMaxTok').value = s.default_max_tokens;
      $('setThinking').checked = !!s.default_thinking;
      if ($('setSysPrompt')) $('setSysPrompt').value = s.default_system_prompt || '';
      $('setSpec').checked = !!s.spec_enabled;
      $('setPrefixCache').checked = !!s.prefix_cache_enabled;
      $('setSmartUnload').checked = !!s.smart_unload_enabled;
      $('setIdleUnloadSecs').value = s.idle_unload_secs || 1800;
      $('setMtpDepth').value = s.mtp_depth;
      $('setFluxSteps').value = s.flux_default_steps;
      $('setFluxW').value = s.flux_default_width;
      $('setFluxH').value = s.flux_default_height;
      syncUnloadPresetPills(!!s.smart_unload_enabled, s.idle_unload_secs || 1800);
    }

    const host = window.location.hostname || '127.0.0.1';
    const port = snap.api_port || 8088;
    const base = 'http://' + host + ':' + port;
    const m = snap.model || {};
    const sum = snap.summary || {};
    const mf = snap.mflashkv || {};
    const model = m.name || 'qwen4-35b-a3b';
    const authLine = '  -H "Authorization: Bearer $RAD_API_KEY" \\\n';
    $('snippetPort').textContent = base;

    if ($('cfgBaseUrl')) $('cfgBaseUrl').textContent = base + '/v1';
    if ($('cfgModelId')) $('cfgModelId').textContent = model;
    if ($('cfgCtxKv')) {
      $('cfgCtxKv').textContent = fmtNum(m.max_ctx || 0) + ' ctx · ' + (m.kv_cache_mode || 'f16').toUpperCase() + ' KV · ' + (m.spec_mode || 'none').toUpperCase();
    }
    if ($('cfgParallel')) {
      $('cfgParallel').textContent = (m.max_seqs || 1) + ' slot' + ((m.max_seqs || 1) === 1 ? '' : 's') + ' · ' + (m.parallel_mode || 'single') + ' (' + (m.gpu_count || 1) + ' GPU)';
    }
    if ($('cfgMflash')) {
      $('cfgMflash').textContent = mf.enabled
        ? ((mf.backend || 'ram-4k') + ' · ' + fmtBytes(mf.ram_used_bytes || 0) + ' RAM / ' + fmtBytes(mf.ssd_used_bytes || 0) + ' NVMe')
        : 'disabled';
    }
    if ($('cfgUnloadStatus')) {
      if (!s || !s.smart_unload_enabled) {
        $('cfgUnloadStatus').textContent = 'Disabled (always resident)';
      } else if (typeof sum.unload_in_secs === 'number') {
        $('cfgUnloadStatus').textContent = 'Enabled (' + fmtShortDur(s.idle_unload_secs) + ') · unloading in ' + fmtShortDur(sum.unload_in_secs);
      } else if (!hasResidentModel(snap)) {
        $('cfgUnloadStatus').textContent = 'Enabled (' + fmtShortDur(s.idle_unload_secs) + ') · currently in standby';
      } else {
        $('cfgUnloadStatus').textContent = 'Enabled (' + fmtShortDur(s.idle_unload_secs) + ') · active';
      }
    }

    const needKey = (snap.security && typeof snap.security.require_api_key === 'boolean')
      ? snap.security.require_api_key
      : state.authRequired;

    $('snipChat').textContent = 'curl ' + base + '/v1/chat/completions \\\n'
      + '  -H "Content-Type: application/json" \\\n'
      + (needKey ? authLine : '')
      + '  -d \'{"model":"' + model + '","messages":[{"role":"user","content":"Explain GDN vs QSA."}],"stream":true}\'';

    $('snipAnthropic').textContent = 'curl ' + base + '/v1/messages \\\n'
      + '  -H "Content-Type: application/json" \\\n'
      + (needKey ? '  -H "x-api-key: $RAD_API_KEY" \\\n' : '')
      + '  -d \'{"model":"' + model + '","max_tokens":1024,"messages":[{"role":"user","content":"Hello RAD"}]}\'';

    $('snipFlux').textContent = 'curl ' + base + '/v1/images/generations \\\n'
      + '  -H "Content-Type: application/json" \\\n'
      + (needKey ? authLine : '')
      + '  -d \'{"prompt":"Brutalist concrete observatory at twilight","size":"1024x1024","steps":16}\'';

    if ($('snipAudio')) {
      $('snipAudio').textContent = 'curl ' + base + '/v1/audio/generations \\\n'
        + '  -H "Content-Type: application/json" \\\n'
        + (needKey ? authLine : '')
        + '  -d \'{"prompt":"Dark cinematic synth bass pulse, 120 BPM","seconds_total":10,"steps":32}\' -o out.wav';
    }
  }

  function renderSecurity(sec) {
    if (!sec) return;
    state.security = sec;
    state.uiPasswordSet = !!sec.ui_password_set;
    state.authRequired = !!sec.ui_auth_required;

    if ($('btnLockTop')) $('btnLockTop').classList.toggle('hidden', !state.uiPasswordSet);
    if ($('btnAuthKey')) $('btnAuthKey').classList.toggle('hidden', !state.authRequired || state.uiPasswordSet);
    if ($('secRequireKey')) $('secRequireKey').checked = !!sec.require_api_key;

    const epBadge = $('secEndpointBadge');
    if (epBadge) {
      epBadge.textContent = sec.require_api_key ? 'API KEY REQUIRED' : 'OPEN LOCAL-NET';
      epBadge.className = 'sec-pill ' + (sec.require_api_key ? 'sec-pill-locked' : 'sec-pill-open');
    }

    const pwdBadge = $('secPwdBadge');
    if (pwdBadge) {
      pwdBadge.textContent = sec.ui_password_set ? 'PASSWORD PROTECTED' : 'NO PASSWORD';
      pwdBadge.className = 'sec-pill ' + (sec.ui_password_set ? 'sec-pill-locked' : 'sec-pill-open');
    }

    if ($('secStorePath')) $('secStorePath').textContent = sec.store_path || 'in-memory';
    if ($('secSessionCount')) $('secSessionCount').textContent = String(sec.active_sessions || 0);
    if (sec.pqc) {
      if ($('secPqcKem')) $('secPqcKem').textContent = sec.pqc.kem || 'ML-KEM-1024 (FIPS 203)';
      if ($('secPqcFp')) $('secPqcFp').textContent = sec.pqc.fingerprint || '--';
      if ($('secPqcKdf')) $('secPqcKdf').textContent = (sec.pqc.kdf || 'PBKDF2-HMAC-SHA3-512 (100k)') + ' · ' + (sec.pqc.key_bits || 256) + '-bit';
    }
    if ($('secCurPwdWrap')) $('secCurPwdWrap').classList.toggle('hidden', !sec.ui_password_set);
    if ($('btnClearPwd')) $('btnClearPwd').classList.toggle('hidden', !sec.ui_password_set);
    if ($('btnLockUi')) $('btnLockUi').classList.toggle('hidden', !sec.ui_password_set);
    if ($('btnSetPwd')) $('btnSetPwd').textContent = sec.ui_password_set ? 'Change password' : 'Set UI password';

    const tb = $('secKeysTbody');
    if (!tb) return;
    const keys = sec.keys || [];
    if (!keys.length) {
      tb.innerHTML = '<tr><td colspan="4" class="empty">No API keys configured.</td></tr>';
      return;
    }
    tb.innerHTML = keys.map((k) => {
      const shown = state.revealedKeys.has(k.id);
      const disp = shown ? k.key : k.masked;
      const stCls = k.enabled ? 'c-mint' : 'c-dim';
      const stTxt = k.enabled ? 'active' : 'disabled';
      return '<tr>'
        + '<td><span class="c-ink">' + esc(k.label) + '</span> <span class="c-dim">(' + esc(k.source || 'ui') + ')</span></td>'
        + '<td><code class="sec-key-code">' + esc(disp) + '</code></td>'
        + '<td class="' + stCls + '">' + stTxt + '</td>'
        + '<td class="num"><span class="sec-actions">'
        + '<button type="button" class="btn-line sec-key-act" data-act="reveal" data-id="' + esc(k.id) + '">' + (shown ? 'Hide' : 'Reveal') + '</button>'
        + '<button type="button" class="btn-line sec-key-act" data-act="copy" data-id="' + esc(k.id) + '">Copy</button>'
        + '<button type="button" class="btn-line sec-key-act" data-act="toggle" data-id="' + esc(k.id) + '" data-en="' + (k.enabled ? '0' : '1') + '">' + (k.enabled ? 'Disable' : 'Enable') + '</button>'
        + '<button type="button" class="btn-line btn-stop sec-key-act" data-act="revoke" data-id="' + esc(k.id) + '">Revoke</button>'
        + '</span></td>'
        + '</tr>';
    }).join('');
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
      el.innerHTML = '<div class="empty">No events match the current filter.</div>';
      return;
    }
    el.innerHTML = filtered.map((l) => {
      const cls = l.level === 'error' ? 'log-error' : l.level === 'warn' ? 'log-warn' : 'log-info';
      return '<div class="log-row">'
        + '<span class="log-ts">' + esc(fmtTime(l.ts_unix)) + '</span>'
        + '<span class="' + cls + '">' + esc(l.level) + '</span>'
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

  function renderLoadedPipelines(data) {
    if (!data) return;
    const loaded = [];
    const sum = (state.snap && state.snap.summary) || {};
    if (data.loaded && data.loaded.llm) {
      const l = data.loaded.llm;
      const isRes = sum.llm_resident !== undefined ? !!sum.llm_resident : (l.resident !== false);
      const isLd = sum.llm_loading !== undefined ? !!sum.llm_loading : !!l.loading;
      const stTxt = isLd ? 'llm loading...' : (isRes ? 'llm resident' : 'llm standby');
      const stCls = isLd ? 'c-ochre' : (isRes ? 'c-mint' : 'c-dim');
      const btnAct = isRes ? 'unload' : 'load';
      const btnLbl = isLd ? 'Loading...' : (isRes ? 'Unload' : 'Load');
      loaded.push('<div class="active-item">'
        + '<div class="active-top"><span class="c-ink">' + esc(l.name) + '</span>'
        + '<span class="inline-ctrls"><span class="' + stCls + '">' + stTxt + '</span>'
        + '<button class="btn-line model-ctl" data-target="llm" data-act="' + btnAct + '"' + (isLd ? ' disabled' : '') + '>' + btnLbl + '</button></span></div>'
        + '<div class="active-path">' + esc(l.path) + '</div>'
        + '<div class="sec-sub">' + esc(l.arch || 'native') + ' · ' + fmtNum(l.max_ctx) + ' ctx · ' + esc((l.kv_cache || 'f16').toUpperCase()) + ' · ' + esc((l.spec_mode || 'none').toUpperCase()) + '</div>'
        + '</div>');
    }
    if (data.loaded && data.loaded.image) {
      const im = data.loaded.image;
      const isRes = sum.image_resident !== undefined ? !!sum.image_resident : (im.resident !== false);
      const isLd = sum.image_loading !== undefined ? !!sum.image_loading : !!im.loading;
      const stTxt = isLd ? 'image loading...' : (isRes ? 'image resident' : 'image standby');
      const stCls = isLd ? 'c-ochre' : (isRes ? 'c-slate' : 'c-dim');
      const btnAct = isRes ? 'unload' : 'load';
      const btnLbl = isLd ? 'Loading...' : (isRes ? 'Unload' : 'Load');
      loaded.push('<div class="active-item">'
        + '<div class="active-top"><span class="c-ink">' + esc(im.name) + '</span>'
        + '<span class="inline-ctrls"><span class="' + stCls + '">' + stTxt + '</span>'
        + '<button class="btn-line model-ctl" data-target="image" data-act="' + btnAct + '"' + (isLd ? ' disabled' : '') + '>' + btnLbl + '</button></span></div>'
        + '<div class="active-path">' + esc(im.path || '') + '</div>'
        + '<div class="sec-sub">OpenAI /v1/images/generations · fal.ai · ComfyUI</div>'
        + '</div>');
    }
    if (data.loaded && data.loaded.audio) {
      const au = data.loaded.audio;
      const isRes = sum.audio_resident !== undefined ? !!sum.audio_resident : (au.resident !== false);
      const isLd = sum.audio_loading !== undefined ? !!sum.audio_loading : !!au.loading;
      const stTxt = isLd ? 'audio loading...' : (isRes ? 'audio resident' : 'audio standby');
      const stCls = isLd ? 'c-ochre' : (isRes ? 'c-slate' : 'c-dim');
      const btnAct = isRes ? 'unload' : 'load';
      const btnLbl = isLd ? 'Loading...' : (isRes ? 'Unload' : 'Load');
      loaded.push('<div class="active-item">'
        + '<div class="active-top"><span class="c-ink">' + esc(au.name) + '</span>'
        + '<span class="inline-ctrls"><span class="' + stCls + '">' + stTxt + '</span>'
        + '<button class="btn-line model-ctl" data-target="audio" data-act="' + btnAct + '"' + (isLd ? ' disabled' : '') + '>' + btnLbl + '</button></span></div>'
        + '<div class="active-path">' + esc(au.path || '') + '</div>'
        + '<div class="sec-sub">/v1/audio/speech · /v1/audio/generations · ' + fmtNum(au.sample_rate || 48000) + ' Hz</div>'
        + '</div>');
    }
    if (data.loaded && data.loaded.video) {
      const vd = data.loaded.video;
      const isRes = sum.video_resident !== undefined ? !!sum.video_resident : (vd.resident !== false);
      const isLd = sum.video_loading !== undefined ? !!sum.video_loading : !!vd.loading;
      const stTxt = isLd ? 'video loading...' : (isRes ? 'video resident' : 'video standby');
      const stCls = isLd ? 'c-ochre' : (isRes ? 'c-ochre' : 'c-dim');
      const btnAct = isRes ? 'unload' : 'load';
      const btnLbl = isLd ? 'Loading...' : (isRes ? 'Unload' : 'Load');
      loaded.push('<div class="active-item">'
        + '<div class="active-top"><span class="c-ink">' + esc(vd.name) + '</span>'
        + '<span class="inline-ctrls"><span class="' + stCls + '">' + stTxt + '</span>'
        + '<button class="btn-line model-ctl" data-target="video" data-act="' + btnAct + '"' + (isLd ? ' disabled' : '') + '>' + btnLbl + '</button></span></div>'
        + '<div class="active-path">' + esc(vd.path || '') + '</div>'
        + '<div class="sec-sub">/v1/videos/generations · T2V &amp; I2V</div>'
        + '</div>');
    }
    if (data.loaded && data.loaded.mesh3d) {
      const m3 = data.loaded.mesh3d;
      const isRes = sum.mesh3d_resident !== undefined ? !!sum.mesh3d_resident : (m3.resident !== false);
      const isLd = sum.mesh3d_loading !== undefined ? !!sum.mesh3d_loading : !!m3.loading;
      const stTxt = isLd ? '3d loading...' : (isRes ? '3d resident' : '3d standby');
      const stCls = isLd ? 'c-ochre' : (isRes ? 'c-mint' : 'c-dim');
      const btnAct = isRes ? 'unload' : 'load';
      const btnLbl = isLd ? 'Loading...' : (isRes ? 'Unload' : 'Load');
      loaded.push('<div class="active-item">'
        + '<div class="active-top"><span class="c-ink">' + esc(m3.name) + '</span>'
        + '<span class="inline-ctrls"><span class="' + stCls + '">' + stTxt + '</span>'
        + '<button class="btn-line model-ctl" data-target="mesh3d" data-act="' + btnAct + '"' + (isLd ? ' disabled' : '') + '>' + btnLbl + '</button></span></div>'
        + '<div class="active-path">' + esc(m3.path || '') + '</div>'
        + '<div class="sec-sub">/v1/3d/generations · TRELLIS.2 / Direct3D-V3 · GLB/OBJ</div>'
        + '</div>');
    }
    $('loadedModelsGrid').innerHTML = loaded.join('') || '<div class="empty">No active pipelines.</div>';
  }

  function renderModelsStorage(data) {
    const st = (data && data.storage) || {};
    const local = (data && data.local) || [];
    const modelsBytes = typeof st.models_total_bytes === 'number'
      ? st.models_total_bytes
      : local.reduce((acc, m) => acc + (m.size_bytes || 0), 0);
    const localCount = typeof st.local_count === 'number' ? st.local_count : local.length;
    const diskTot = Number(st.disk_total_bytes || 0);
    const diskFree = Number(st.disk_free_bytes || 0);
    const diskUsed = Number(st.disk_used_bytes || Math.max(0, diskTot - diskFree));
    if ($('msModelsUsed')) {
      $('msModelsUsed').textContent = fmtBytes(modelsBytes) + ' (' + localCount + ' ' + (localCount === 1 ? 'model' : 'models') + ')';
    }
    if ($('msDiskFree')) {
      $('msDiskFree').textContent = diskTot > 0 ? fmtBytes(diskFree) : '--';
    }
    if ($('msDiskTotal')) {
      $('msDiskTotal').textContent = diskTot > 0 ? (fmtBytes(diskUsed) + ' / ' + fmtBytes(diskTot)) : '--';
    }
    if (diskTot > 0) {
      const mPct = Math.min(100, (modelsBytes * 100) / diskTot);
      const otherBytes = Math.max(0, diskUsed - modelsBytes);
      const oPct = Math.min(100 - mPct, (otherBytes * 100) / diskTot);
      const usedPct = Math.min(100, (diskUsed * 100) / diskTot);
      if ($('msBarModels')) $('msBarModels').style.width = mPct.toFixed(2) + '%';
      if ($('msBarOther')) $('msBarOther').style.width = oPct.toFixed(2) + '%';
      if ($('msDiskPct')) $('msDiskPct').textContent = usedPct.toFixed(1) + '% used · ' + (100 - usedPct).toFixed(1) + '% free';
    } else {
      if ($('msBarModels')) $('msBarModels').style.width = '0%';
      if ($('msBarOther')) $('msBarOther').style.width = '0%';
      if ($('msDiskPct')) $('msDiskPct').textContent = '--';
    }
    const curDir = (data && data.models_dir) || st.models_dir || '';
    const hfCache = (data && data.hf_cache_dir) || st.hf_cache_dir || '';
    if ($('modelsDirInput') && document.activeElement !== $('modelsDirInput') && curDir) {
      $('modelsDirInput').value = curDir;
    }
    if ($('msHfCacheHint')) {
      $('msHfCacheHint').textContent = hfCache
        ? ('Standard HF cache: ' + hfCache + (curDir && curDir === hfCache ? ' (active)' : ''))
        : 'Standard HF cache: ~/.cache/huggingface/hub';
    }
    if ($('hfDestSummary') && curDir) {
      $('hfDestSummary').textContent = 'Target: ' + curDir;
    }
  }

  function findHfJobForRepo(repo, aliasName, primaryFile) {
    const jobs = (state.hf && state.hf.jobs) || [];
    const rLow = String(repo || '').toLowerCase();
    const aLow = String(aliasName || '').toLowerCase();
    const pfLow = String(primaryFile || '').toLowerCase();
    return jobs.find((j) => {
      if (j.status !== 'downloading' && j.status !== 'queued') return false;
      const jr = String(j.repo_id || '').toLowerCase();
      const jd = String(j.dest_dir || '').toLowerCase();
      const jf = Array.isArray(j.files) ? j.files.map((x) => String(x || '').toLowerCase()) : [];
      if (pfLow && rLow && jr === rLow) {
        return jf.some((x) => x.includes(pfLow));
      }
      return (rLow && jr === rLow) || (aLow && (jd.endsWith('/' + aLow) || jd.endsWith('\\' + aLow)));
    }) || null;
  }

  function isCatalogInstalled(c, local) {
    const allLocal = local || (state.modelsData && state.modelsData.local) || [];
    const list = (c && c.modality === 'drafter')
      ? allLocal.filter((m) => m.modality === 'drafter')
      : allLocal;
    const aliasLow = String((c && c.name) || '').toLowerCase();
    const aliases = Array.isArray(c && c.aliases) ? c.aliases.map((a) => String(a || '').toLowerCase()).filter(Boolean) : [];
    const pfLow = String((c && c.primary_file) || '').toLowerCase();
    const repoPart = String((c && c.repo) || '').split('/').pop().toLowerCase();
    return list.some((m) => {
      const mn = String(m.name || '').toLowerCase();
      const mp = String(m.path || '').toLowerCase();
      if (pfLow) {
        return mn.includes(pfLow) || mp.includes(pfLow) || (aliasLow && (mn === aliasLow || mn.includes(aliasLow)));
      }
      if (aliases.some((a) => mn === a || mn.includes(a) || mp.includes(a))) return true;
      return (aliasLow && (mn === aliasLow || mn.includes(aliasLow) || mp.includes(aliasLow)))
        || (repoPart && (mn === repoPart || mn.includes(repoPart) || mp.includes(repoPart)));
    });
  }

  async function quickPullModel(repo, subdir, btnEl, files) {
    if (!repo) return;
    const prevTxt = btnEl ? btnEl.textContent : '';
    if (btnEl) {
      btnEl.disabled = true;
      btnEl.textContent = 'Starting...';
    }
    try {
      const res = await apiFetch('/api/ui/hf/download', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          repo_id: repo,
          files: Array.isArray(files) ? files : [],
          dest_subdir: subdir || null,
          revision: 'main',
        }),
      });
      const data = await res.json();
      if (!res.ok || !data.ok) throw new Error(data.error || ('HTTP ' + res.status));
      if (data.hf) renderHf(data.hf);
      showToast('Downloading ' + repo + ' into models directory');
    } catch (err) {
      showToast('Download failed: ' + err.message, 'err');
      if (btnEl) {
        btnEl.disabled = false;
        btnEl.textContent = prevTxt || 'Pull';
      }
    }
  }

  function recommendedDraftersForLlm(llmName) {
    const low = String(llmName || '').toLowerCase();
    if (low.includes('qwen4') || low.includes('luce')) return ['qwen4-35b-a3b-drafter'];
    if (low.includes('muse') || low.includes('glimmer')) return ['muse-glimmer-1.5-30b-drafter'];
    if (low.includes('inkling')) return ['inkling-2-mini-drafter'];
    if (low.includes('glm-5.3') || low.includes('glm5.3')) return ['glm-5.3-flash-drafter'];
    if (low.includes('qwen3-4b')) return ['dstreamer-qwen3-4b-k4', 'dstreamer-qwen3-4b-gru-k16', 'qwen3-4b-drafter'];
    if (low.includes('ling-3') || low.includes('ling3')) {
      return low.includes('tiny') ? ['ling-3.0-tiny-ubtree'] : ['ling-3.0-flash-ubtree'];
    }
    return ['qwen4-35b-a3b-drafter', 'muse-glimmer-1.5-30b-drafter'];
  }

  function renderDrafterQuickPull(data) {
    const row = $('llmDrafterPullRow');
    if (!row) return;
    const local = (data && data.local) || (state.modelsData && state.modelsData.local) || [];
    const catalog = (data && data.catalog) || (state.modelsData && state.modelsData.catalog) || [];
    const llmSel = $('llmModelSelect');
    const selOpt = llmSel && llmSel.selectedIndex >= 0 ? llmSel.options[llmSel.selectedIndex] : null;
    const activeLlmName = (selOpt && ((selOpt.dataset && selOpt.dataset.name) || selOpt.textContent))
      || (data && data.loaded && data.loaded.llm && data.loaded.llm.name)
      || '';
    const featuredNames = recommendedDraftersForLlm(activeLlmName);
    const items = [];
    featuredNames.forEach((fn) => {
      const entry = catalog.find((c) => c.name === fn);
      if (entry) items.push(entry);
    });
    const missingOrPulling = items.filter((c) => {
      const job = findHfJobForRepo(c.repo, c.name, c.primary_file);
      return !!job || !isCatalogInstalled(c, local);
    });
    if (!missingOrPulling.length) {
      row.classList.add('hidden');
      row.innerHTML = '';
      row.dataset.lastHtml = '';
      return;
    }
    row.classList.remove('hidden');
    const html = '<span class="rt-pull-lbl">Pull Drafter:</span>' + missingOrPulling.map((c) => {
      const job = findHfJobForRepo(c.repo, c.name, c.primary_file);
      const tag = c.name.startsWith('dstreamer-') ? 'Apple dStreamer' : 'dStreamer + DFlash-2';
      if (job) {
        const pct = Math.min(100, Math.max(0, Number(job.progress_pct || 0))).toFixed(0);
        const mbps = (Number(job.speed_bytes_per_sec || 0) / (1024 * 1024)).toFixed(1);
        return '<span class="rt-pull-chip">'
          + '<span class="c-ink">' + esc(c.name) + '</span>'
          + '<span class="c-mint">' + pct + '% · ' + mbps + ' MB/s</span>'
          + '</span>';
      }
      const filesAttr = esc(JSON.stringify(c.files || []));
      return '<span class="rt-pull-chip">'
        + '<span>' + esc(c.name) + ' <span class="c-dim">(' + esc(tag) + ')</span></span>'
        + '<button type="button" class="btn-solid rt-pull-btn" data-repo="' + esc(c.repo) + '" data-subdir="' + esc(c.dest_subdir || c.name) + '" data-files="' + filesAttr + '">Pull</button>'
        + '</span>';
    }).join('');
    if (row.dataset.lastHtml !== html) {
      row.innerHTML = html;
      row.dataset.lastHtml = html;
    }
  }

  function renderVoiceQuickPull(data) {
    const row = $('rtQuickPullRow');
    if (!row) return;
    const local = (data && data.local) || (state.modelsData && state.modelsData.local) || [];
    const catalog = (data && data.catalog) || (state.modelsData && state.modelsData.catalog) || [];
    const featuredNames = ['haru-4b', 'sophon-realtime-v2-29b', 'voxcpm2', 'qwen3-tts-base'];
    const items = [];
    featuredNames.forEach((fn) => {
      const entry = catalog.find((c) => c.name === fn);
      if (entry) items.push(entry);
    });
    const missingOrPulling = items.filter((c) => {
      const job = findHfJobForRepo(c.repo, c.name);
      return !!job || !isCatalogInstalled(c, local);
    });
    if (!missingOrPulling.length) {
      row.classList.add('hidden');
      row.innerHTML = '';
      return;
    }
    row.classList.remove('hidden');
    const html = '<span class="rt-pull-lbl">One-Click Pull:</span>' + missingOrPulling.map((c) => {
      const job = findHfJobForRepo(c.repo, c.name);
      const roleTag = c.audio_role === 'duplex' ? 'Full-Duplex' : 'TTS';
      if (job) {
        const pct = Math.min(100, Math.max(0, Number(job.progress_pct || 0))).toFixed(0);
        const mbps = (Number(job.speed_bytes_per_sec || 0) / (1024 * 1024)).toFixed(1);
        return '<span class="rt-pull-chip">'
          + '<span class="c-ink">' + esc(c.name) + '</span>'
          + '<span class="c-mint">' + pct + '% · ' + mbps + ' MB/s</span>'
          + '</span>';
      }
      return '<span class="rt-pull-chip">'
        + '<span>' + esc(c.name) + ' <span class="c-dim">(' + esc(roleTag) + ')</span></span>'
        + '<button type="button" class="btn-solid rt-pull-btn" data-repo="' + esc(c.repo) + '" data-subdir="' + esc(c.name) + '">Pull</button>'
        + '</span>';
    }).join('');
    if (row.dataset.lastHtml !== html) {
      row.innerHTML = html;
      row.dataset.lastHtml = html;
    }
  }

  function isUncensoredEntry(m) {
    if (!m) return false;
    const aliases = Array.isArray(m.aliases) ? m.aliases.join(' ') : '';
    const hay = [m.name, m.repo, m.description, m.path, aliases].filter(Boolean).join(' ').toLowerCase();
    return hay.includes('uncensored')
      || hay.includes('abliterat')
      || hay.includes('heretic')
      || hay.includes('dealignai');
  }

  function renderLocalModelsTable(local) {
    const q = state.localModelQuery.trim().toLowerCase();
    const mod = state.localModFilter;
    const allLocal = local || [];
    const totalBytes = allLocal.reduce((acc, m) => acc + (m.size_bytes || 0), 0);
    const list = allLocal.filter((m) => {
      if (mod !== 'all') {
        if (mod === 'llm') {
          if (m.modality !== 'llm') return false;
        } else if (mod === 'uncensored') {
          if (!isUncensoredEntry(m)) return false;
        } else if (mod === 'voice') {
          if (!isVoiceCapableModel(m)) return false;
        } else if (mod === 'music') {
          if (m.modality !== 'audio' || isVoiceCapableModel(m)) return false;
        } else if (m.modality !== mod) {
          return false;
        }
      }
      if (q && !(m.name.toLowerCase().includes(q) || (m.kind || '').toLowerCase().includes(q) || (m.modality || '').toLowerCase().includes(q) || (m.audio_role || '').toLowerCase().includes(q))) {
        return false;
      }
      return true;
    });
    $('localModelsTbody').innerHTML = list.length ? list.map((m) => {
      const cls = m.modality === 'image' ? 'c-slate' : m.modality === '3d' ? 'c-mint' : (m.modality === 'drafter' || m.modality === 'video') ? 'c-ochre' : m.audio_role === 'duplex' ? 'c-mint' : 'c-ink';
      const modLbl = m.modality === 'audio' && m.audio_role
        ? (m.audio_role === 'duplex' ? 'voice · duplex' : m.audio_role === 'tts' ? 'voice · tts' : m.audio_role)
        : m.modality;
      const cmd = m.modality === 'image'
        ? 'rad serve --image-model "' + m.path + '" --ui'
        : m.modality === '3d'
          ? 'rad serve --mesh3d-model "' + m.path + '" --ui'
          : m.modality === 'video'
            ? 'rad serve --video-model "' + m.path + '" --ui'
            : m.modality === 'audio'
              ? 'rad serve --audio-model "' + m.path + '" --ui'
              : m.modality === 'drafter'
                ? 'rad serve -m "<model>" --dstreamer "' + m.path + '" --ui'
                : 'rad serve -m "' + m.path + '" --ui';
      const canHotSwitch = m.modality === 'llm' || m.modality === 'image' || m.modality === 'audio' || m.modality === 'video' || m.modality === '3d';
      const swTarget = m.modality === '3d' ? 'mesh3d' : m.modality;
      const loadBtn = canHotSwitch
        ? '<button class="btn-line switch-model-btn" data-target="' + esc(swTarget) + '" data-path="' + esc(m.path) + '" data-name="' + esc(m.name) + '">' + (m.active ? 'Reload' : 'Load') + '</button>'
        : '';
      const delBtn = '<button class="btn-line btn-danger-line delete-model-btn" data-path="' + esc(m.path) + '" data-name="' + esc(m.name) + '" data-size="' + String(m.size_bytes || 0) + '"' + (m.active ? ' disabled title="Unload model before deleting"' : ' title="Delete local model weights from disk"') + '>Delete</button>';
      const sharePct = totalBytes > 0 ? Math.min(100, ((m.size_bytes || 0) * 100) / totalBytes) : 0;
      return '<tr>'
        + '<td class="c-ink" title="' + esc(m.path) + '">' + esc(m.name) + '</td>'
        + '<td class="' + cls + '">' + esc(modLbl) + '</td>'
        + '<td>' + esc(m.kind) + '</td>'
        + '<td class="num"><span class="ms-size-cell"><span>' + esc(fmtBytes(m.size_bytes)) + ' <span class="c-dim">(' + sharePct.toFixed(0) + '%)</span></span><span class="ms-share-bar"><span class="ms-share-fill" style="width:' + sharePct.toFixed(1) + '%"></span></span></span></td>'
        + '<td class="' + (m.active ? 'c-mint' : 'c-dim') + '">' + (m.active ? 'loaded' : 'on disk') + '</td>'
        + '<td class="num"><span class="act-btns">' + loadBtn + '<button class="btn-line copy-cmd" data-cmd="' + esc(cmd) + '">CLI</button>' + delBtn + '</span></td>'
        + '</tr>';
    }).join('') : '<tr><td colspan="6" class="empty">No local models match the current filter.</td></tr>';
  }

  function isTtsAudioName(name, role) {
    if (role === 'tts' || role === 'duplex') return true;
    if (role === 'music' || role === 'sfx') return false;
    const low = String(name || '').toLowerCase();
    return low.includes('kokoro') || low.includes('chatterbox') || low.includes('omnivoice') || low.includes('vibevoice') || low.includes('drama') || low.includes('voxcpm') || low.includes('qwen3-tts') || low.includes('libra') || low.includes('tts') || low.includes('haru') || low.includes('sophon');
  }

  function isVoiceCapableModel(m) {
    if (!m || m.modality !== 'audio') return false;
    if (m.audio_role) return m.audio_role === 'duplex' || m.audio_role === 'tts';
    return isTtsAudioName(m.name);
  }

  function syncAudioModeForModel(name, role) {
    const sel = $('audioMode');
    if (!sel || !name) return;
    const want = isTtsAudioName(name, role) ? 'speech' : 'generate';
    if (sel.value !== want) {
      sel.value = want;
      sel.dispatchEvent(new Event('change'));
    }
  }

  function updateVoiceSpeakerSelect(voices, currentVal, defaultVoice) {
    const wrap = $('rtVoiceWrap');
    const sel = $('rtVoiceSelect');
    if (!wrap || !sel) return;
    const list = Array.isArray(voices) ? voices.filter(Boolean) : [];
    if (!list.length) {
      wrap.classList.add('hidden');
      sel.innerHTML = '<option value="default">Default</option>';
      sel.value = 'default';
      return;
    }
    wrap.classList.remove('hidden');
    sel.innerHTML = list.map((v) => {
      const lbl = v.replace(/_/g, ' ').replace(/\b\w/g, (ch) => ch.toUpperCase());
      return '<option value="' + esc(v) + '">' + esc(lbl) + '</option>';
    }).join('');
    if (currentVal && list.includes(currentVal)) {
      sel.value = currentVal;
    } else if (defaultVoice && list.includes(defaultVoice)) {
      sel.value = defaultVoice;
    } else {
      sel.value = list[0];
    }
  }

  function updateVoicePipelineChips(llmName, audioObj) {
    const llmChip = $('rtLlmChip');
    const ttsChip = $('rtTtsChip');
    const isDuplex = !!(audioObj && audioObj.audio_role === 'duplex');
    const isSpeech = !!(audioObj && (audioObj.audio_role === 'tts' || audioObj.audio_role === 'duplex'));
    if (llmChip) {
      if (llmName) {
        llmChip.textContent = 'LLM: ' + llmName;
        llmChip.classList.add('active');
      } else if (isDuplex) {
        llmChip.textContent = 'Mode: Standalone Duplex';
        llmChip.classList.add('active');
      } else {
        llmChip.textContent = 'LLM: Not loaded';
        llmChip.classList.remove('active');
      }
    }
    if (ttsChip) {
      if (isDuplex) {
        ttsChip.textContent = 'Voice Engine: ' + audioObj.name + (audioObj.resident ? ' [loaded]' : ' [standby]');
        ttsChip.classList.add('active');
      } else if (isSpeech) {
        ttsChip.textContent = 'Voice Engine: ' + audioObj.name + (audioObj.resident ? ' [loaded]' : ' [standby]');
        ttsChip.classList.add('active');
      } else {
        ttsChip.textContent = 'Voice Engine: Browser Speech (load Sophon / VoxCPM2 for neural voice)';
        ttsChip.classList.remove('active');
      }
    }
    const prevSel = $('rtVoiceSelect') ? $('rtVoiceSelect').value : '';
    updateVoiceSpeakerSelect(isSpeech && audioObj ? audioObj.voices : [], prevSel, isSpeech && audioObj ? audioObj.default_voice : '');
  }

  function populateModelSelectors(data) {
    const local = (data && data.local) || [];
    const catalog = (data && data.catalog) || [];
    const loaded = (data && data.loaded) || {};
    const specs = [
      { mod: 'llm', loadedKey: 'llm', selId: 'llmModelSelect', btnId: 'btnLlmSwitch', label: 'LLM' },
      { mod: 'image', loadedKey: 'image', selId: 'imgModelSelect', btnId: 'btnImgSwitch', label: 'image' },
      { mod: 'audio', loadedKey: 'audio', selId: 'audioModelSelect', btnId: 'btnAudioSwitch', label: 'audio' },
      { mod: 'video', loadedKey: 'video', selId: 'videoModelSelect', btnId: 'btnVideoSwitch', label: 'video' },
      { mod: '3d', loadedKey: 'mesh3d', selId: 'mesh3dModelSelect', btnId: 'btn3dSwitch', label: '3D' },
    ];
    const normP = (p) => String(p || '').replace(/[\\/]+$/, '');
    specs.forEach((sp) => {
      const sel = $(sp.selId);
      if (!sel) return;
      const items = local.filter((m) => m.modality === sp.mod);
      const prevVal = sel.value;
      const activeObj = loaded[sp.loadedKey] || null;
      const activePath = (activeObj && activeObj.path) || '';
      if (!items.length && !activeObj) {
        sel.innerHTML = '<option value="">No local ' + sp.label + ' models found in models dir</option>';
        sel.disabled = true;
        if ($(sp.btnId)) $(sp.btnId).disabled = true;
        return;
      }
      const opts = items.map((m) => {
        const isAct = !!m.active || (activePath && (normP(activePath) === normP(m.path) || normP(activePath).startsWith(normP(m.path) + '/') || normP(activePath).startsWith(normP(m.path) + '\\')));
        const roleTag = m.audio_role ? ' · ' + m.audio_role.toUpperCase() : '';
        const suffix = roleTag + (m.size_bytes ? ' · ' + fmtBytes(m.size_bytes) : '') + (isAct ? ' [loaded]' : '');
        return { value: m.path, label: m.name + suffix, name: m.name, role: m.audio_role || '', active: isAct };
      });
      if (activeObj && activePath && !opts.some((o) => o.active)) {
        opts.unshift({ value: activePath, label: (activeObj.name || activePath) + ' [loaded]', name: activeObj.name || activePath, role: activeObj.audio_role || '', active: true });
      }
      sel.innerHTML = opts.map((o) => '<option value="' + esc(o.value) + '" data-name="' + esc(o.name) + '" data-role="' + esc(o.role) + '">' + esc(o.label) + '</option>').join('');
      sel.disabled = false;
      if ($(sp.btnId)) $(sp.btnId).disabled = false;
      if (prevVal && opts.some((o) => o.value === prevVal)) {
        sel.value = prevVal;
      } else {
        const actOpt = opts.find((o) => o.active) || opts[0];
        if (actOpt) sel.value = actOpt.value;
      }
    });
    const rtSel = $('rtModelSelect');
    if (rtSel) {
      const prevRt = rtSel.value;
      const activeAudio = loaded.audio || null;
      const activeAudioPath = (activeAudio && activeAudio.path) || '';
      const activeAudioIsVoice = !!(activeAudio && (activeAudio.audio_role === 'duplex' || activeAudio.audio_role === 'tts' || isTtsAudioName(activeAudio.name)));
      const localVoice = local.filter(isVoiceCapableModel).sort((a, b) => {
        const ra = a.audio_role === 'duplex' ? 0 : 1;
        const rb = b.audio_role === 'duplex' ? 0 : 1;
        return ra - rb || a.name.localeCompare(b.name);
      });
      const rtOpts = localVoice.map((m) => {
        const isAct = activeAudioIsVoice && (!!m.active || (activeAudioPath && (normP(activeAudioPath) === normP(m.path) || normP(activeAudioPath).startsWith(normP(m.path) + '/') || normP(activeAudioPath).startsWith(normP(m.path) + '\\'))));
        const tag = m.audio_role === 'duplex' ? 'Full-Duplex' : 'Neural TTS';
        const suffix = ' · ' + tag + (m.size_bytes ? ' · ' + fmtBytes(m.size_bytes) : '') + (isAct ? ' [loaded]' : '');
        return { value: m.path, label: m.name + suffix, name: m.name, role: m.audio_role || 'tts', active: isAct };
      });
      if (activeAudioIsVoice && activeAudioPath && !rtOpts.some((o) => o.active)) {
        const tag = activeAudio.audio_role === 'duplex' ? 'Full-Duplex' : 'Neural TTS';
        rtOpts.unshift({ value: activeAudioPath, label: (activeAudio.name || activeAudioPath) + ' · ' + tag + ' [loaded]', name: activeAudio.name || activeAudioPath, role: activeAudio.audio_role || 'tts', active: true });
      }
      const catalogVoice = catalog.filter((c) => c.modality === 'audio' && (c.audio_role === 'duplex' || c.audio_role === 'tts') && !localVoice.some((l) => l.name.toLowerCase().includes(c.name.toLowerCase())));
      let html = '';
      if (rtOpts.length) {
        html += '<optgroup label="Installed Voice Models">' + rtOpts.map((o) => '<option value="' + esc(o.value) + '" data-name="' + esc(o.name) + '" data-role="' + esc(o.role) + '">' + esc(o.label) + '</option>').join('') + '</optgroup>';
      } else {
        html += '<option value="">No neural voice/TTS model installed (using Browser Speech)</option>';
      }
      if (catalogVoice.length) {
        html += '<optgroup label="Downloadable in Models Tab">' + catalogVoice.map((c) => {
          const tag = c.audio_role === 'duplex' ? 'Full-Duplex' : 'Neural TTS';
          return '<option value="" disabled>' + esc(c.name + ' · ' + tag + ' (pull in Models tab)') + '</option>';
        }).join('') + '</optgroup>';
      }
      rtSel.innerHTML = html;
      rtSel.disabled = !rtOpts.length;
      if ($('btnRtSwitch')) $('btnRtSwitch').disabled = !rtOpts.length;
      if (prevRt && rtOpts.some((o) => o.value === prevRt)) {
        rtSel.value = prevRt;
      } else {
        const actOpt = rtOpts.find((o) => o.active) || rtOpts[0];
        if (actOpt) rtSel.value = actOpt.value;
      }
      updateVoicePipelineChips(loaded.llm ? loaded.llm.name : '', activeAudio);
    }
    const dSel = $('llmDrafterSelect');
    const mSel = $('llmSpecModeSelect');
    if (dSel) {
      const prevD = dSel.value;
      const drafters = local.filter((m) => {
        if (m.modality !== 'drafter') return false;
        const low = (String(m.name || '') + ' ' + String(m.path || '')).toLowerCase();
        return !low.includes('dinov') && !low.includes('upscaler') && !low.includes('lora');
      });
      const activeLlm = loaded.llm || null;
      const activeDrPath = normP((activeLlm && activeLlm.drafter_path) || '').replace(/^dstreamer:/, '');
      const activeIsDs = !!(activeLlm && activeLlm.spec_mode === 'dstreamer');
      const baseOpts = [
        { value: 'auto', label: 'Auto-detect', kind: 'auto', active: false },
        { value: 'none', label: 'None (off)', kind: 'none', active: false },
      ];
      const installedOpts = drafters.map((d) => {
        const dLow = (String(d.name || '') + ' ' + String(d.path || '')).toLowerCase();
        const sz = d.size_bytes ? ' · ' + fmtBytes(d.size_bytes) : '';
        const dpNorm = normP(d.path);
        const pathMatch = !!d.active || (activeDrPath && (activeDrPath === dpNorm || activeDrPath.startsWith(dpNorm + '/') || activeDrPath.startsWith(dpNorm + '\\')));
        const kind = (dLow.includes('dstreamer') || d.kind === 'pt')
          ? 'native-dstreamer'
          : (dLow.includes('dflash') ? 'dflash2' : (dLow.includes('dspark') ? 'dspark' : (dLow.includes('ubtree') ? 'ubtree' : 'other')));
        const activeTag = pathMatch ? (' [loaded · ' + (activeIsDs ? 'dStreamer' : 'DFlash-2') + ']') : '';
        return {
          value: d.path,
          label: d.name + sz + activeTag,
          kind,
          active: pathMatch,
        };
      });
      const allVals = baseOpts.concat(installedOpts);
      let dHtml = baseOpts.map((o) => '<option value="' + esc(o.value) + '" data-kind="' + esc(o.kind) + '">' + esc(o.label) + '</option>').join('');
      if (installedOpts.length) {
        dHtml += '<optgroup label="Installed Drafters">'
          + installedOpts.map((o) => '<option value="' + esc(o.value) + '" data-kind="' + esc(o.kind) + '">' + esc(o.label) + '</option>').join('')
          + '</optgroup>';
      }
      dSel.innerHTML = dHtml;
      if (prevD && allVals.some((o) => o.value === prevD)) {
        dSel.value = prevD;
      } else {
        const actDr = installedOpts.find((o) => o.active);
        dSel.value = actDr ? actDr.value : 'auto';
        if (mSel && activeLlm && activeLlm.spec_mode) {
          mSel.value = activeIsDs ? 'dstreamer' : 'dflash2';
        }
      }
      syncSpecModeSelect();
    }
    if ($('llmAliasInput') && document.activeElement !== $('llmAliasInput') && loaded.llm && loaded.llm.name) {
      $('llmAliasInput').value = loaded.llm.name;
    }
  }

  function syncSpecModeSelect() {
    const dSel = $('llmDrafterSelect');
    const mSel = $('llmSpecModeSelect');
    if (!dSel || !mSel) return;
    const opt = dSel.selectedIndex >= 0 ? dSel.options[dSel.selectedIndex] : null;
    const kind = (opt && opt.dataset && opt.dataset.kind) || 'auto';
    const optDs = mSel.querySelector('option[value="dstreamer"]');
    const optDf = mSel.querySelector('option[value="dflash2"]');
    if (kind === 'none') {
      mSel.disabled = true;
      return;
    }
    mSel.disabled = false;
    if (kind === 'native-dstreamer') {
      if (optDs) optDs.disabled = false;
      if (optDf) optDf.disabled = true;
      mSel.value = 'dstreamer';
    } else if (kind === 'dspark' || kind === 'ubtree' || kind === 'other') {
      if (optDs) optDs.disabled = true;
      if (optDf) optDf.disabled = false;
      mSel.value = 'dflash2';
    } else {
      if (optDs) optDs.disabled = false;
      if (optDf) optDf.disabled = false;
    }
  }

  function autoMatchDrafterForSelectedModel() {
    const mSel = $('llmModelSelect');
    const dSel = $('llmDrafterSelect');
    if (!mSel || !dSel || dSel.value === 'none') return;
    const opt = mSel.selectedIndex >= 0 ? mSel.options[mSel.selectedIndex] : null;
    const low = ((opt && opt.dataset && opt.dataset.name) || mSel.value || '').toLowerCase();
    const matchers = [];
    if (low.includes('qwen4') || low.includes('luce')) matchers.push(['qwen4']);
    else if (low.includes('muse') || low.includes('glimmer')) matchers.push(['muse', 'glimmer']);
    else if (low.includes('inkling')) matchers.push(['inkling']);
    else if (low.includes('glm-5.3') || low.includes('glm5.3')) matchers.push(['glm-5.3', 'glm5.3']);
    else if (low.includes('qwen3-4b') || (low.includes('qwen3') && low.includes('4b'))) matchers.push(['qwen3-4b', 'qwen3_4b']);
    else if (low.includes('deepseek')) matchers.push(['dspark', 'deepseek']);
    const opts = Array.from(dSel.options).filter((o) => o.value && o.value !== 'auto' && o.value !== 'none');
    let picked = null;
    for (const keys of matchers) {
      picked = opts.find((o) => {
        const t = (o.textContent + ' ' + o.value).toLowerCase();
        return keys.some((k) => t.includes(k));
      });
      if (picked) break;
    }
    dSel.value = picked ? picked.value : 'auto';
    syncSpecModeSelect();
  }

  function resolveSelectedDrafterSpec() {
    const dSel = $('llmDrafterSelect');
    const mSel = $('llmSpecModeSelect');
    const raw = (dSel && dSel.value) || 'auto';
    const mode = (mSel && mSel.value) || 'dstreamer';
    if (raw === 'none') return 'none';
    if (raw === 'auto') return mode === 'dflash2' ? 'auto:dflash2' : 'auto';
    const opt = dSel && dSel.selectedIndex >= 0 ? dSel.options[dSel.selectedIndex] : null;
    const kind = (opt && opt.dataset && opt.dataset.kind) || 'other';
    if (kind === 'native-dstreamer' || (kind === 'dflash2' && mode === 'dstreamer')) {
      return 'dstreamer:' + raw;
    }
    return raw;
  }

  async function switchActiveModel(target, path, opts) {
    const o = opts || {};
    if (!path) throw new Error('Select a local model first');
    if (state.switchingTarget) throw new Error('Model switch already in progress (' + state.switchingTarget + ')');
    const unloadOthers = o.unloadOthers !== false;
    const statusEl = o.statusEl || null;
    const btn = o.triggerBtn || null;
    const selEl = o.selectEl || null;
    const prevBtnTxt = btn ? btn.textContent : '';
    state.switchingTarget = target;
    if (btn) {
      btn.disabled = true;
      btn.textContent = 'Switching...';
    }
    if (selEl) selEl.disabled = true;
    const shortName = o.name || path.split(/[\\/]/).filter(Boolean).pop() || target;
    if (statusEl) {
      statusEl.classList.remove('hidden');
      statusEl.textContent = (unloadOthers ? 'Unloading other models & loading ' : 'Loading ') + shortName + ' into VRAM...';
    }
    try {
      const payload = { target, path, unload_others: unloadOthers };
      if (target === 'llm') {
        if (o.modelName) payload.model_name = o.modelName;
        if (o.drafterPath) payload.drafter_path = o.drafterPath;
        if (o.maxCtx) payload.max_ctx = o.maxCtx;
      }
      const res = await apiFetch('/api/ui/models/switch', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok || !data.ok) {
        throw new Error(data.error || ('Model switch failed (HTTP ' + res.status + ')'));
      }
      if (statusEl) {
        statusEl.textContent = 'Loaded ' + (data.model_id || shortName) + ' in VRAM · ready';
      }
      showToast('Switched ' + target + ' to ' + (data.model_id || shortName));
      await loadModels();
      try {
        const sres = await apiFetch('/api/ui/snapshot');
        if (sres.ok) applySnapshot(await sres.json());
      } catch (_) {}
      return data;
    } catch (err) {
      if (statusEl) {
        statusEl.classList.remove('hidden');
        statusEl.textContent = 'Switch failed: ' + err.message;
      }
      showToast(err.message, 'err');
      throw err;
    } finally {
      state.switchingTarget = null;
      if (btn) {
        btn.disabled = false;
        btn.textContent = prevBtnTxt || 'Switch & Load';
      }
      if (selEl) selEl.disabled = false;
    }
  }

  async function ensureSelectedModelLoaded(target, selectId, autoUnloadId, statusEl) {
    const sel = $(selectId);
    if (!sel || !sel.value) return;
    const chosenPath = sel.value;
    const loadedKey = target === '3d' ? 'mesh3d' : target;
    const curObj = state.modelsData && state.modelsData.loaded && state.modelsData.loaded[loadedKey];
    const snapModel = state.snap && state.snap.model;
    const snapPathKey = loadedKey === 'llm' ? 'path' : (loadedKey + '_model_path');
    const snapNameKey = loadedKey === 'llm' ? 'llm_loaded' : (loadedKey + '_model');
    const curPath = (curObj && curObj.path) || (snapModel && snapModel[snapPathKey]) || '';
    const hasWorker = !!(curObj || (snapModel && snapModel[snapNameKey]));
    const norm = (p) => String(p || '').replace(/[\\/]+$/, '');
    const samePath = curPath && (norm(curPath) === norm(chosenPath) || norm(curPath).startsWith(norm(chosenPath) + '/') || norm(curPath).startsWith(norm(chosenPath) + '\\'));
    if (!hasWorker || (curPath && !samePath)) {
      const opt = sel.options[sel.selectedIndex];
      const name = (opt && opt.dataset && opt.dataset.name) || '';
      const unloadOthers = $(autoUnloadId) ? !!$(autoUnloadId).checked : true;
      const extra = {};
      if (loadedKey === 'llm') {
        extra.drafterPath = resolveSelectedDrafterSpec();
        const ctxV = $('llmCtxSelect') && parseInt($('llmCtxSelect').value, 10);
        if (ctxV) extra.maxCtx = ctxV;
      }
      await switchActiveModel(loadedKey, chosenPath, Object.assign({ unloadOthers, statusEl, name }, extra));
    }
  }

  function renderModels(data) {
    if (!data) return;
    const local = data.local || [];
    const catalog = data.catalog || [];
    $('cntModels').textContent = String(local.length);
    if ($('modelsDirPath')) $('modelsDirPath').textContent = data.models_dir || '--';
    renderModelsStorage(data);
    renderLoadedPipelines(data);
    renderLocalModelsTable(local);
    populateModelSelectors(data);
    renderDrafterQuickPull(data);
    renderVoiceQuickPull(data);
    renderCatalogTable(catalog);
  }

  function renderCatalogTable(catalog) {
    const q = state.catalogQuery.trim().toLowerCase();
    const cmod = state.catalogModFilter || 'all';
    const drNote = $('catalogDrafterNote');
    if (drNote) drNote.classList.toggle('hidden', cmod !== 'drafter');
    const uncNote = $('catalogUncensoredNote');
    if (uncNote) uncNote.classList.toggle('hidden', cmod !== 'uncensored');
    const local = (state.modelsData && state.modelsData.local) || [];
    const list = (catalog || []).filter((c) => {
      if (cmod !== 'all') {
        if (cmod === 'uncensored') {
          if (!isUncensoredEntry(c)) return false;
        } else if (cmod === 'voice') {
          if (c.modality !== 'audio' || (c.audio_role !== 'duplex' && c.audio_role !== 'tts')) return false;
        } else if (cmod === 'music') {
          if (c.modality !== 'audio' || c.audio_role === 'duplex' || c.audio_role === 'tts') return false;
        } else if (c.modality !== cmod) {
          return false;
        }
      }
      if (!q) return true;
      const aliasStr = Array.isArray(c.aliases) ? c.aliases.join(' ').toLowerCase() : '';
      return c.name.toLowerCase().includes(q)
        || c.repo.toLowerCase().includes(q)
        || c.description.toLowerCase().includes(q)
        || aliasStr.includes(q)
        || (c.audio_role || '').toLowerCase().includes(q);
    });
    $('catalogTbody').innerHTML = list.length ? list.map((c) => {
      const unc = isUncensoredEntry(c);
      const roleLbl = c.modality === 'audio' && c.audio_role
        ? (c.audio_role === 'duplex' ? 'voice · duplex' : c.audio_role === 'tts' ? 'voice · tts' : c.audio_role)
        : (unc ? (c.modality + ' · uncensored') : c.modality);
      const typeCls = unc ? 'c-ochre' : c.modality === 'image' ? 'c-slate' : c.modality === 'drafter' ? 'c-ochre' : c.audio_role === 'duplex' ? 'c-mint' : 'c-dim';
      const activeJob = findHfJobForRepo(c.repo, c.name, c.primary_file);
      const installed = isCatalogInstalled(c, local);
      let pullCell = '';
      if (activeJob) {
        const pct = Math.min(100, Math.max(0, Number(activeJob.progress_pct || 0))).toFixed(0);
        pullCell = '<button class="btn-line" disabled>' + pct + '%</button>';
      } else if (installed) {
        pullCell = '<span class="pill-installed">Installed</span>';
      } else {
        const filesAttr = esc(JSON.stringify(c.files || []));
        pullCell = '<button class="btn-solid catalog-pull-btn" data-repo="' + esc(c.repo) + '" data-subdir="' + esc(c.dest_subdir || c.name) + '" data-files="' + filesAttr + '">Pull</button>';
      }
      return '<tr>'
        + '<td class="c-ink">' + esc(c.name) + '</td>'
        + '<td class="' + typeCls + '">' + esc(roleLbl) + '</td>'
        + '<td>' + esc(c.repo) + '</td>'
        + '<td style="white-space:normal;max-width:440px">' + esc(c.description) + '</td>'
        + '<td class="num"><span class="act-btns">' + pullCell + '<button class="btn-line copy-cmd" data-cmd="rad pull ' + esc(c.name) + '" title="Copy rad pull CLI command">CLI</button></span></td>'
        + '</tr>';
    }).join('') : '<tr><td colspan="5" class="empty">No catalog models match the current filter.</td></tr>';
  }

  function renderDojoJobs(jobs) {
    const tb = $('dojoJobsTbody');
    if (!tb) return;
    const list = jobs || [];
    if (!list.length) {
      tb.innerHTML = '<tr><td colspan="7" class="empty">No WeightDojo jobs run in this session yet.</td></tr>';
      return;
    }
    tb.innerHTML = list.map((j) => {
      const stCls = j.status === 'done' ? 'c-mint' : j.status === 'error' ? 'c-rose' : 'c-ochre';
      let met = '--';
      if (j.error) {
        met = j.error;
      } else if (j.result) {
        const r = j.result;
        if (j.kind === 'verify') {
          met = 'checked=' + (r.matrices_checked || 0)
            + ' · cos=' + Number(r.mean_cosine || 0).toFixed(6)
            + ' (min ' + Number(r.min_cosine || 0).toFixed(6) + ')'
            + ' · SNR=' + Number(r.mean_snr_db || 0).toFixed(2) + ' dB';
        } else {
          met = 'q=' + (r.tensors_quantized || 0)
            + ' · avg=' + Number(r.avg_bpw || 0).toFixed(4) + ' bpw'
            + ' · cos=' + Number(r.mean_cosine || 0).toFixed(5)
            + ' · ' + fmtBytes(r.total_input_bytes || 0) + ' -> ' + fmtBytes(r.total_output_bytes || 0);
        }
      } else if (j.status === 'running') {
        met = 'running...';
      }
      const fmtDisp = j.codebook && j.codebook !== '-' ? (j.format + ' (' + j.codebook + ')') : j.format;
      return '<tr>'
        + '<td class="c-ink">' + esc(j.id) + '</td>'
        + '<td>' + esc(j.kind) + '</td>'
        + '<td class="c-slate">' + esc(fmtDisp) + '</td>'
        + '<td class="' + stCls + '">' + esc(j.status) + '</td>'
        + '<td style="white-space:normal;max-width:260px">' + esc(j.input) + ' -> ' + esc(j.output) + '</td>'
        + '<td style="white-space:normal;max-width:320px">' + esc(met) + '</td>'
        + '<td class="num">' + (j.elapsed_secs > 0 ? j.elapsed_secs.toFixed(2) + 's' : '--') + '</td>'
        + '</tr>';
    }).join('');
  }

  function renderTrainJobs(jobs, loras) {
    const tb = $('trainJobsTbody');
    if (tb) {
      const list = jobs || [];
      if (!list.length) {
        tb.innerHTML = '<tr><td colspan="7" class="empty">No training or distillation jobs run in this session yet.</td></tr>';
      } else {
        tb.innerHTML = list.map((j) => {
          const stCls = j.status === 'done' ? 'c-mint' : j.status === 'error' ? 'c-rose' : 'c-ochre';
          const cfgTxt = j.kind === 'lora'
            ? ('r=' + j.rank + ' · a=' + j.alpha + ' · ep=' + j.epochs + ' · lr=' + j.lr)
            : esc(j.dataset || 'distill');
          let met = '--';
          if (j.error) {
            met = j.error;
          } else if (j.result) {
            const r = j.result;
            if (j.kind === 'lora') {
              met = 'loss ' + Number(r.initial_loss || 0).toFixed(4) + ' -> ' + Number(r.final_loss || 0).toFixed(4)
                + ' · ppl ' + Number(r.initial_ppl || 0).toFixed(2) + ' -> ' + Number(r.final_ppl || 0).toFixed(2)
                + ' · ' + Math.round(r.train_tok_s || 0) + ' tok/s';
            } else {
              met = (r.succeeded || 0) + '/' + (r.total_prompts || 0) + ' ok · ' + fmtNum(r.total_chars || 0) + ' chars';
            }
          } else if (j.status === 'running') {
            met = 'running...';
          }
          return '<tr>'
            + '<td class="c-ink">' + esc(j.id) + '</td>'
            + '<td class="c-slate">' + esc(j.kind) + '</td>'
            + '<td class="' + stCls + '">' + esc(j.status) + '</td>'
            + '<td style="white-space:normal;max-width:260px">' + esc(j.model) + ' -> ' + esc(j.output) + '</td>'
            + '<td>' + cfgTxt + '</td>'
            + '<td style="white-space:normal;max-width:300px">' + esc(met) + '</td>'
            + '<td class="num">' + (j.elapsed_secs > 0 ? j.elapsed_secs.toFixed(2) + 's' : '--') + '</td>'
            + '</tr>';
        }).join('');
      }
    }
    const ltb = $('loraAdaptersTbody');
    if (ltb && loras) {
      ltb.innerHTML = loras.length ? loras.map((l) =>
        '<tr>'
        + '<td class="c-ink">' + esc(l.name) + '</td>'
        + '<td class="c-mint">' + esc(l.kind) + '</td>'
        + '<td style="white-space:normal;max-width:280px">' + esc(l.path) + '</td>'
        + '<td class="num">' + esc(fmtBytes(l.size_bytes)) + '</td>'
        + '</tr>'
      ).join('') : '<tr><td colspan="4" class="empty">No .radlora or LoRA adapter files detected yet.</td></tr>';
    }
  }

  async function refreshDojoJobs() {
    try {
      const res = await fetch('/api/ui/weightdojo/jobs', { headers: authHeaders() });
      if (!res.ok) return;
      const d = await res.json();
      renderDojoJobs(d.jobs || []);
    } catch (_) {}
  }

  async function refreshTrainJobs() {
    try {
      const res = await fetch('/api/ui/train/jobs', { headers: authHeaders() });
      if (!res.ok) return;
      const d = await res.json();
      renderTrainJobs(d.jobs || [], d.loras || []);
    } catch (_) {}
  }

  function renderFleet(fl) {
    if (!fl) return;
    state.fleet = fl;
    const tot = fl.totals || {};
    const onlineN = tot.online_nodes || 1;
    const totalN = tot.nodes || 1;
    if ($('cntFleet')) $('cntFleet').textContent = String(onlineN);
    if ($('flNodes')) $('flNodes').textContent = onlineN + ' / ' + totalN + ' online';
    if ($('flGpus')) $('flGpus').textContent = (tot.total_gpus || 1) + ' GPU' + ((tot.total_gpus || 1) === 1 ? '' : 's');
    if ($('flVram')) {
      const u = (tot.vram_used_bytes || 0) / (1024 ** 3);
      const t = (tot.vram_total_bytes || 0) / (1024 ** 3);
      $('flVram').textContent = u.toFixed(1) + ' / ' + t.toFixed(1) + ' GB';
    }
    if ($('flModels')) $('flModels').textContent = String(tot.total_models || 0);
    if ($('flRouted')) $('flRouted').textContent = fmtNum(fl.routed_requests_total || 0);

    if ($('flDiscovery')) $('flDiscovery').checked = !!fl.discovery_enabled;
    if ($('flRouting')) $('flRouting').checked = !!fl.routing_enabled;
    if ($('flPrivateOnly')) $('flPrivateOnly').checked = fl.allow_private_lan_only !== false;
    if ($('flRequireSecret')) $('flRequireSecret').checked = !!fl.require_fleet_secret;
    if ($('flRoutingStrategy') && fl.routing_strategy && document.activeElement !== $('flRoutingStrategy')) {
      $('flRoutingStrategy').value = fl.routing_strategy;
    }
    const locForLink = fl.local || {};
    if ($('flLocalLinkInfo')) {
      $('flLocalLinkInfo').value = locForLink.link_label || (locForLink.link_speed_mbps ? (locForLink.link_speed_mbps + ' Mbps') : 'LAN');
    }
    if ($('flSecretStatus')) {
      $('flSecretStatus').textContent = fl.fleet_secret_set
        ? ('Configured (' + (fl.fleet_secret_preview || '256-bit') + ')')
        : 'Not set (open LAN beacons)';
    }
    const mb = $('flModeBadge');
    if (mb) {
      if (fl.discovery_enabled && fl.routing_enabled) {
        mb.textContent = 'DISCOVERY + ROUTING';
        mb.className = 'sec-pill sec-pill-open';
      } else if (fl.discovery_enabled) {
        mb.textContent = 'DISCOVERY ACTIVE';
        mb.className = 'sec-pill sec-pill-open';
      } else if (fl.routing_enabled) {
        mb.textContent = 'MANUAL ROUTING';
        mb.className = 'sec-pill sec-pill-locked';
      } else {
        mb.textContent = 'LOCAL ONLY';
        mb.className = 'sec-pill sec-pill-locked';
      }
    }
    if ($('flPeerSummary')) {
      $('flPeerSummary').textContent = onlineN + ' online · ' + (tot.total_gpus || 1) + ' total GPUs';
    }
    const grid = $('fleetNodesGrid');
    if (!grid) return;
    const loc = fl.local || {};
    const cards = [];
    const locPct = loc.vram_total_bytes > 0 ? (loc.vram_used_bytes * 100) / loc.vram_total_bytes : 0;
    const locVerShort = loc.version ? ('v' + loc.version) : '';
    const locVerTitle = loc.version ? ('v' + loc.version + (loc.git_commit ? (' · ' + loc.git_commit) : '')) : '';
    const locHw = (loc.gpu_summary || '--') + ' · ' + (loc.backend || 'RAD');
    const locLink = loc.link_label || (loc.link_speed_mbps > 0 ? (loc.link_speed_mbps + ' Mbps') : 'LAN');
    cards.push(
      '<div class="fleet-card">'
      + '<div class="gpu-top">'
      + '<span class="gpu-name" title="' + esc(loc.name || 'This Node') + '">' + esc(loc.name || 'This Node') + ' <span class="c-dim">(local)</span></span>'
      + (locVerShort ? '<span class="fleet-ver-pill" title="' + esc(locVerTitle) + '">' + esc(locVerShort) + '</span>' : '')
      + '<span class="cluster-role">ONLINE · PQC</span>'
      + '</div>'
      + '<div class="scol-kv"><span>Hardware</span><b title="' + esc(locHw) + '">' + esc(locHw) + '</b></div>'
      + '<div class="scol-kv"><span>VRAM</span><b>' + fmtBytes(loc.vram_used_bytes) + ' / ' + fmtBytes(loc.vram_total_bytes) + ' (' + locPct.toFixed(1) + '%)</b></div>'
      + '<div class="scol-kv"><span>Link Speed</span><b title="' + esc(locLink) + '">' + esc(locLink) + '</b></div>'
      + '<div class="hair-bar"><div class="hair-fill" style="width:' + Math.min(100, locPct).toFixed(1) + '%"></div></div>'
      + '<div class="gpu-grid">'
      + '<div class="gstat"><span>Endpoint</span><strong title="' + esc((loc.host || 'local') + ':' + (loc.api_port || 8088)) + '">' + esc((loc.host || 'local') + ':' + (loc.api_port || 8088)) + '</strong></div>'
      + '<div class="gstat"><span>Decode</span><strong>' + Number(loc.decode_tps || 0).toFixed(1) + ' tok/s</strong></div>'
      + '<div class="gstat"><span>PQ Identity</span><strong title="' + esc(loc.pqc_fingerprint || '--') + '">' + esc(loc.pqc_fingerprint || '--') + '</strong></div>'
      + '</div>'
      + '<div class="fleet-models">' + (loc.models || []).map((m) => '<span class="fleet-tag" title="' + esc(m) + '">' + esc(m) + '</span>').join('') + '</div>'
      + '</div>'
    );
    (fl.peers || []).forEach((p) => {
      const pct = p.vram_total_bytes > 0 ? (p.vram_used_bytes * 100) / p.vram_total_bytes : 0;
      const isOn = p.status === 'online';
      const roleTxt = (isOn ? 'ONLINE' : 'OFFLINE') + (p.pqc_verified ? ' · ML-KEM VERIFIED' : (' · ' + (p.source || 'lan').toUpperCase()));
      const pVerShort = p.version ? ('v' + p.version) : '';
      const pVerTitle = p.version ? ('v' + p.version + (p.git_commit ? (' · ' + p.git_commit) : '')) : '';
      const pHw = (p.gpu_summary || '--') + ' · ' + (p.backend || 'RAD');
      const pRouteOn = p.routing_enabled !== false;
      const pPrio = Number(p.priority || 50);
      const nicLbl = p.link_label || (p.link_speed_mbps > 0 ? (p.link_speed_mbps + ' Mbps') : 'LAN');
      const measStr = p.measured_mbps > 0 ? (' · ' + (p.measured_mbps >= 1000 ? ((p.measured_mbps / 1000).toFixed(2) + ' Gbps') : (p.measured_mbps.toFixed(0) + ' Mbps')) + ' live') : '';
      const rttStr = p.latency_ms > 0 ? (' · ' + p.latency_ms.toFixed(1) + 'ms') : '';
      const linkLine = nicLbl + measStr + rttStr;
      cards.push(
        '<div class="fleet-card">'
        + '<div class="gpu-top">'
        + '<span class="gpu-name" title="' + esc(p.name || p.host) + '">' + esc(p.name || p.host) + '</span>'
        + (pVerShort ? '<span class="fleet-ver-pill" title="' + esc(pVerTitle) + '">' + esc(pVerShort) + '</span>' : '')
        + '<span class="cluster-role" style="' + (isOn ? '' : 'color:var(--rose);border-color:rgba(224,108,117,0.4)') + '">' + esc(roleTxt) + '</span>'
        + '</div>'
        + '<div class="scol-kv"><span>Hardware</span><b title="' + esc(pHw) + '">' + esc(pHw) + '</b></div>'
        + '<div class="scol-kv"><span>VRAM</span><b>' + fmtBytes(p.vram_used_bytes) + ' / ' + fmtBytes(p.vram_total_bytes) + ' (' + pct.toFixed(1) + '%)</b></div>'
        + '<div class="scol-kv"><span>Link Speed</span><b title="' + esc(linkLine) + '">' + esc(linkLine) + '</b></div>'
        + '<div class="hair-bar"><div class="hair-fill" style="width:' + Math.min(100, pct).toFixed(1) + '%"></div></div>'
        + '<div class="gpu-grid">'
        + '<div class="gstat"><span>API</span><strong title="' + esc(p.api_url || '--') + '">' + esc((p.host || '--') + ':' + (p.api_port || '')) + '</strong></div>'
        + '<div class="gstat"><span>Priority / Speed</span><strong>P' + pPrio + ' · ' + Number(p.decode_tps || 0).toFixed(1) + ' t/s</strong></div>'
        + '<div class="gstat"><span>PQ Fingerprint</span><strong title="' + esc(p.pqc_fingerprint || '--') + '">' + esc(p.pqc_fingerprint || '--') + '</strong></div>'
        + '</div>'
        + '<div class="fleet-models">' + ((p.models && p.models.length) ? p.models.map((m) => '<span class="fleet-tag" title="' + esc(m) + '">' + esc(m) + '</span>').join('') : '<span class="c-dim">No models advertised</span>') + '</div>'
        + '<div class="fleet-actions">'
        + '<button type="button" class="fleet-route-pill fl-toggle-route' + (pRouteOn ? '' : ' paused') + '" data-id="' + esc(p.id) + '" data-next="' + (pRouteOn ? '0' : '1') + '" title="Toggle OpenAI routing to this node">' + (pRouteOn ? 'Route ON' : 'Route PAUSED') + '</button>'
        + '<button type="button" class="btn-line fl-manage-peer" data-id="' + esc(p.id) + '">Manage</button>'
        + (p.ui_url && isOn ? '<button type="button" class="btn-line fl-linktest" data-id="' + esc(p.id) + '" data-name="' + esc(p.name || p.host) + '">Link Test</button>' : '')
        + (p.ui_url ? '<a class="btn-line" href="' + esc(p.ui_url) + '" target="_blank" rel="noopener">UI</a>' : '')
        + '<button type="button" class="btn-line btn-stop fl-rm-peer" data-id="' + esc(p.id) + '">Remove</button>'
        + '</div>'
        + '</div>'
      );
    });
    const html = cards.join('');
    if (grid.dataset.lastHtml !== html) {
      grid.innerHTML = html;
      grid.dataset.lastHtml = html;
    }
  }

  function renderHf(hf) {
    if (!hf) return;
    const prevActive = state.hf ? (state.hf.active_downloads || 0) : 0;
    state.hf = hf;
    if ($('hfDestSummary') && hf.models_dir) {
      $('hfDestSummary').textContent = 'Target: ' + hf.models_dir;
    }
    if ($('hfTokenStatus')) {
      $('hfTokenStatus').textContent = hf.token_set
        ? ('Configured (' + (hf.token_preview || 'hf_••••') + ')')
        : 'Not configured (public repos only)';
    }
    if ($('btnHfClearToken')) {
      $('btnHfClearToken').classList.toggle('hidden', !hf.token_set);
    }
    const jobs = hf.jobs || [];
    const activeN = hf.active_downloads || 0;
    if ($('hfJobsSummary')) {
      $('hfJobsSummary').textContent = activeN + ' active · ' + jobs.length + ' total';
    }
    const wrap = $('hfJobsList');
    if (wrap) {
      if (!jobs.length) {
        const emptyHtml = '<div class="empty">No HuggingFace downloads in this session yet.</div>';
        if (wrap.dataset.lastHtml !== emptyHtml) {
          wrap.innerHTML = emptyHtml;
          wrap.dataset.lastHtml = emptyHtml;
        }
      } else {
        const html = jobs.map((j) => {
          const pct = Math.min(100, Math.max(0, Number(j.progress_pct || 0)));
          const mbps = (Number(j.speed_bytes_per_sec || 0) / (1024 * 1024)).toFixed(1);
          const eta = typeof j.eta_secs === 'number' ? ('ETA ' + fmtShortDur(j.eta_secs)) : '';
          const stCls = j.status === 'completed' ? 'c-mint' : (j.status === 'error' ? 'c-rose' : '');
          return '<div class="hf-job-card">'
            + '<div class="hf-job-top">'
            + '<strong>' + esc(j.repo_id) + ' <span class="c-dim">→ ' + esc(j.dest_dir) + '</span></strong>'
            + '<div class="inline-ctrls">'
            + '<span class="' + stCls + '">' + esc((j.status || '').toUpperCase()) + ' · ' + pct.toFixed(1) + '%</span>'
            + (j.status === 'downloading' ? '<button type="button" class="btn-line btn-stop hf-cancel-btn" data-id="' + esc(j.id) + '">Cancel</button>' : '')
            + '</div>'
            + '</div>'
            + '<div class="hair-bar"><div class="hair-fill" style="width:' + pct.toFixed(1) + '%"></div></div>'
            + '<div class="hf-job-meta">'
            + '<span>File: ' + esc(j.current_file || '--') + ' (' + (j.files_done || 0) + '/' + (j.files_total || 0) + ')</span>'
            + '<span>' + fmtBytes(j.downloaded_bytes || 0) + ' / ' + fmtBytes(j.total_bytes || 0) + '</span>'
            + (j.status === 'downloading' ? ('<span>' + mbps + ' MB/s</span>' + (eta ? ('<span>' + eta + '</span>') : '')) : '')
            + (j.error ? ('<span class="c-rose">' + esc(j.error) + '</span>') : '')
            + '</div>'
            + '</div>';
        }).join('');
        if (wrap.dataset.lastHtml !== html) {
          wrap.innerHTML = html;
          wrap.dataset.lastHtml = html;
        }
      }
    }
    if (state.modelsData) {
      renderDrafterQuickPull(state.modelsData);
      renderVoiceQuickPull(state.modelsData);
      renderCatalogTable(state.modelsData.catalog || []);
    }
    if (prevActive > 0 && activeN === 0) {
      loadModels();
    }
  }

  function renderUpdate(upd) {
    if (!upd) return;
    state.update = upd;
    const info = upd.info || {};
    const job = upd.job || {};
    if ($('updRepo')) $('updRepo').textContent = (info.repo || 'metaspartan/RAD') + ' (' + (info.branch || 'main') + ')';
    if ($('updCurrent')) {
      const c = 'v' + (info.current_version || '0.90.0') + (info.current_commit ? (' · ' + info.current_commit) : '') + (info.git_dirty ? ' (dirty)' : '');
      $('updCurrent').textContent = c;
    }
    if ($('updLatest')) {
      if (info.latest_commit) {
        const behind = typeof info.commits_behind === 'number' ? (info.commits_behind === 0 ? ' (up to date)' : (' (' + info.commits_behind + ' behind)')) : '';
        $('updLatest').textContent = info.latest_commit + behind;
      } else {
        $('updLatest').textContent = info.check_error ? ('Error: ' + info.check_error) : 'Not checked yet';
      }
    }
    if ($('updRelease')) {
      $('updRelease').textContent = info.latest_release_tag || '--';
    }
    if ($('updCommitMsg')) {
      $('updCommitMsg').textContent = info.latest_commit_message || '--';
    }
    if ($('updRepoDir')) {
      $('updRepoDir').textContent = info.repo_dir || 'Not detected (set RAD_REPO_DIR)';
    }
    const badge = $('updStatusBadge');
    const topBtn = $('btnTopUpdate');
    if (badge) {
      if (upd.running || job.status === 'pulling' || job.status === 'building') {
        badge.textContent = (job.status || 'BUILDING').toUpperCase();
        badge.className = 'sec-pill sec-pill-locked';
      } else if (job.status === 'ready_to_restart') {
        badge.textContent = 'RESTART REQUIRED';
        badge.className = 'sec-pill sec-pill-locked';
      } else if (job.status === 'error') {
        badge.textContent = 'BUILD FAILED';
        badge.className = 'sec-pill sec-pill-locked';
      } else if (info.update_available) {
        badge.textContent = 'UPDATE AVAILABLE';
        badge.className = 'sec-pill sec-pill-locked';
      } else if (info.checked_at_unix > 0) {
        badge.textContent = 'UP TO DATE';
        badge.className = 'sec-pill sec-pill-open';
      } else {
        badge.textContent = 'READY';
        badge.className = 'sec-pill sec-pill-open';
      }
    }
    if (topBtn) {
      if (info.update_available || job.status === 'ready_to_restart') {
        topBtn.classList.remove('hidden');
        topBtn.textContent = job.status === 'ready_to_restart' ? 'Restart to apply' : 'Update available';
      } else {
        topBtn.classList.add('hidden');
      }
    }
    if ($('updPhaseText')) {
      $('updPhaseText').textContent = (job.status === 'error' && job.error) ? ('Error: ' + job.error) : (job.phase || 'Ready');
    }
    if ($('updProgressBar')) {
      $('updProgressBar').style.width = Math.min(100, Math.max(0, Number(job.progress_pct || 0))) + '%';
    }
    if ($('btnApplyUpdate')) {
      $('btnApplyUpdate').disabled = !!upd.running || !info.repo_dir;
    }
    if ($('btnRestartUpdate')) {
      $('btnRestartUpdate').classList.toggle('hidden', job.status !== 'ready_to_restart' && job.status !== 'done');
      if (job.status === 'ready_to_restart' || job.status === 'done') $('btnRestartUpdate').disabled = false;
    }
    if ($('updLogOut') && Array.isArray(job.logs)) {
      if (job.logs.length > 0) {
        const txt = job.logs.join('\n');
        if ($('updLogOut').textContent !== txt) {
          $('updLogOut').textContent = txt;
          $('updLogOut').scrollTop = $('updLogOut').scrollHeight;
        }
      }
    }
    if (upd.running || job.status === 'pulling' || job.status === 'building') {
      ensureUpdatePoll(false);
    } else if (job.status === 'restarting') {
      ensureUpdatePoll(true);
    } else {
      stopUpdatePoll();
    }
  }

  let updatePollTimer = null;
  let updatePollWaitRestart = false;
  let updateRestartSeenDown = false;
  function stopUpdatePoll() {
    if (updatePollTimer) {
      clearInterval(updatePollTimer);
      updatePollTimer = null;
    }
    updatePollWaitRestart = false;
    updateRestartSeenDown = false;
  }
  function ensureUpdatePoll(waitingRestart) {
    updatePollWaitRestart = !!waitingRestart;
    if (updatePollTimer) return;
    updatePollTimer = setInterval(async () => {
      try {
        const res = await apiFetch('/api/ui/update/status');
        if (!res.ok) return;
        const data = await res.json();
        if (updatePollWaitRestart && updateRestartSeenDown) {
          stopUpdatePoll();
          showToast('RAD restarted on updated build');
          window.location.reload();
          return;
        }
        if (data.update) renderUpdate(data.update);
      } catch (_) {
        if (updatePollWaitRestart) updateRestartSeenDown = true;
      }
    }, 1500);
  }

  function applySnapshot(snap) {
    state.snap = snap;
    renderTopAndHero(snap);
    renderHudAndBadges(snap);
    renderRequests(snap);
    renderRequestDrawer(snap);
    renderSlots(snap);
    renderHardware(snap);
    renderSettings(snap);
    renderChatRail(snap);
    if (snap.security) renderSecurity(snap.security);
    if (snap.fleet) renderFleet(snap.fleet);
    if (snap.update) renderUpdate(snap.update);
    if (snap.hf) renderHf(snap.hf);
    renderLogs(snap);
    if (snap.dojo_jobs) renderDojoJobs(snap.dojo_jobs);
    if (snap.train_jobs) renderTrainJobs(snap.train_jobs, null);
    if (state.modelsData) renderLoadedPipelines(state.modelsData);
    drawAllCharts(snap);
    ensureMatrixLoop(snap);
  }

  function ensureMatrixLoop(snap) {
    const working = isGpuWorking(snap);
    if (!working) {
      if (state.rafId) {
        cancelAnimationFrame(state.rafId);
        state.rafId = 0;
      }
      state.matrixPhase = 0;
      return;
    }
    if (!state.rafId) {
      let lastTs = performance.now();
      const step = (now) => {
        if (!isGpuWorking(state.snap)) {
          state.rafId = 0;
          state.matrixPhase = 0;
          if (state.snap) drawTopology(state.snap);
          return;
        }
        const dt = Math.min(100, Math.max(4, now - lastTs));
        lastTs = now;
        state.matrixPhase += dt / 16.67;
        if (state.snap) drawTopology(state.snap);
        state.rafId = requestAnimationFrame(step);
      };
      state.rafId = requestAnimationFrame(step);
    }
  }

  function connectSse() {
    if (state.es) {
      state.es.close();
      state.es = null;
    }
    const es = new EventSource(withKey('/api/ui/events'));
    state.es = es;
    $('sbConn').textContent = 'live';
    $('sbConn').style.color = 'var(--mint)';
    es.addEventListener('telemetry', (ev) => {
      try {
        applySnapshot(JSON.parse(ev.data));
      } catch (_) {}
    });
    es.onerror = () => {
      $('sbConn').textContent = 'reconnecting';
      $('sbConn').style.color = 'var(--ochre)';
    };
  }

  function renderChatMarkdown(raw) {
    const s = String(raw || '');
    const blocks = s.split('```');
    let html = '';
    for (let i = 0; i < blocks.length; i++) {
      if (i % 2 === 1) {
        const lines = blocks[i].split('\n');
        const first = (lines[0] || '').trim();
        const code = /^[a-zA-Z0-9_+#.-]{1,20}$/.test(first) ? lines.slice(1).join('\n') : blocks[i];
        html += '<pre class="md-pre"><code>' + esc(code.replace(/^\n+|\n+$/g, '')) + '</code></pre>';
      } else {
        let part = esc(blocks[i]);
        part = part.replace(/`([^`\n]+)`/g, '<code class="md-code">$1</code>');
        part = part.replace(/\*\*([^*\n]+)\*\*/g, '<strong>$1</strong>');
        part = part.replace(/(^|[^*])\*([^*\n]+)\*/g, '$1<em>$2</em>');
        part = part.replace(/\n/g, '<br>');
        html += part;
      }
    }
    return html;
  }

  async function loadBuiltinTools() {
    if (Array.isArray(state.builtinTools) && state.builtinTools.length) return state.builtinTools;
    try {
      const res = await apiFetch('/api/ui/tools');
      if (res.ok) {
        const d = await res.json();
        if (Array.isArray(d.tools)) {
          state.builtinTools = d.tools;
          return state.builtinTools;
        }
      }
    } catch (_) {}
    return [];
  }

  function summarizeToolResult(name, result) {
    if (!result || typeof result !== 'object') return String(result || '');
    if (result.error) return 'error: ' + result.error;
    if (name === 'get_current_time') {
      return [result.time_12h || result.time_24h, result.date, result.tz_abbr || result.timezone].filter(Boolean).join(' · ');
    }
    if (name === 'get_weather') {
      if (result.summary) return result.summary;
      const parts = [result.location, result.temp_f ? (result.temp_f + '°F (' + result.temp_c + '°C)') : '', result.condition, result.humidity_pct ? ('humidity ' + result.humidity_pct + '%') : ''];
      return parts.filter(Boolean).join(' · ');
    }
    if (name === 'calculate') {
      return (result.expression ? (result.expression + ' = ') : '') + (result.formatted !== undefined ? result.formatted : result.result);
    }
    if (name === 'get_system_status') {
      const g = Array.isArray(result.gpus) && result.gpus[0];
      const gTxt = g ? (g.name + ' ' + g.vram_used_gb + '/' + g.vram_total_gb + 'GB') : result.backend;
      return [gTxt, 'fleet ' + (result.fleet_online || 1) + '/' + (result.fleet_total || 1), (result.loaded_models || []).join(', ')].filter(Boolean).join(' · ');
    }
    if (name === 'web_search') {
      if (result.summary) return result.summary.slice(0, 180);
      const first = Array.isArray(result.results) && result.results[0];
      return first ? (first.snippet || first.title || '').slice(0, 180) : 'no results';
    }
    const raw = JSON.stringify(result);
    return raw.length > 180 ? (raw.slice(0, 177) + '...') : raw;
  }

  function createToolPillEl(name, argsObj, status, resultObj) {
    const pill = document.createElement('div');
    pill.className = 'tool-pill' + (status === 'running' ? ' running' : '');
    const head = document.createElement('div');
    head.className = 'tool-pill-head';
    const badge = document.createElement('span');
    badge.className = 'tool-pill-badge';
    badge.textContent = status === 'running' ? 'TOOL RUNNING' : 'TOOL';
    const nm = document.createElement('span');
    nm.className = 'tool-pill-name';
    nm.textContent = name || 'tool';
    const ar = document.createElement('span');
    ar.className = 'tool-pill-args';
    let argStr = '';
    if (argsObj && typeof argsObj === 'object' && Object.keys(argsObj).length) {
      argStr = '(' + Object.entries(argsObj).map(([k, v]) => k + '=' + JSON.stringify(v)).join(', ') + ')';
    } else if (typeof argsObj === 'string' && argsObj.trim() && argsObj.trim() !== '{}') {
      argStr = argsObj.trim();
    }
    ar.textContent = argStr;
    head.appendChild(badge);
    head.appendChild(nm);
    if (argStr) head.appendChild(ar);
    const resEl = document.createElement('div');
    resEl.className = 'tool-pill-res';
    resEl.textContent = status === 'running' ? 'executing...' : summarizeToolResult(name, resultObj);
    pill.appendChild(head);
    pill.appendChild(resEl);
    return pill;
  }

  async function sendChat() {
    if (state.chatBusy) return;
    const inp = $('chatInput');
    const text = inp.value.trim();
    if (!text) return;
    inp.value = '';
    state.chatBusy = true;
    state.chatAbort = new AbortController();
    $('btnSendChat').disabled = true;
    if ($('btnStopChat')) $('btnStopChat').classList.remove('hidden');

    const feed = $('chatFeed');
    const empty = feed.querySelector('.empty');
    if (empty) empty.remove();

    state.chatHistory.push({ role: 'user', content: text });
    const uDiv = document.createElement('div');
    uDiv.className = 'msg msg-user';
    uDiv.textContent = text;
    feed.appendChild(uDiv);

    const aDiv = document.createElement('div');
    aDiv.className = 'msg msg-assistant';
    const toolsWrap = document.createElement('div');
    toolsWrap.className = 'msg-tools';
    const thinkDetails = document.createElement('details');
    thinkDetails.className = 'msg-think-details hidden';
    const thinkSummary = document.createElement('summary');
    thinkSummary.className = 'msg-think-summary';
    thinkSummary.textContent = 'Reasoning · streaming...';
    const thinkEl = document.createElement('div');
    thinkEl.className = 'msg-think';
    thinkDetails.appendChild(thinkSummary);
    thinkDetails.appendChild(thinkEl);
    const bodyEl = document.createElement('div');
    const metaEl = document.createElement('div');
    metaEl.className = 'msg-meta';
    metaEl.innerHTML = '<span class="msg-perf-pill p-slate">prefilling...</span>';
    aDiv.appendChild(toolsWrap);
    aDiv.appendChild(thinkDetails);
    aDiv.appendChild(bodyEl);
    aDiv.appendChild(metaEl);
    feed.appendChild(aDiv);
    feed.scrollTop = feed.scrollHeight;

    state.chatTurnSpark = [];
    const t0 = performance.now();
    let firstTokAt = 0;
    let tokCount = 0;
    let fullText = '';
    let fullThink = '';
    let lastUsage = null;
    if (state.snap) renderChatRail(state.snap);

    try {
      await ensureSelectedModelLoaded('llm', 'llmModelSelect', 'llmAutoUnload', $('llmSwitchStatus'));
      const model = (state.snap && state.snap.model && state.snap.model.name) || 'rad';
      const useTools = $('chatTools') ? !!$('chatTools').checked : false;
      const toolsDefs = useTools ? await loadBuiltinTools() : [];
      const rawSys = ($('chatSysPrompt') && $('chatSysPrompt').value.trim()) || '';
      const sysTxt = useTools && toolsDefs.length
        ? (rawSys ? (rawSys + ' You have access to live tools (time, weather, calculator, system status, web search). Use them when helpful.') : 'You are RAD Assistant with live built-in tools (current time, live weather, calculator, RAD system/fleet status, web search). Use these tools whenever the user asks for live information, calculations, or node status.')
        : rawSys;
      const turnMessages = sysTxt ? [{ role: 'system', content: sysTxt }].concat(state.chatHistory) : state.chatHistory.slice();

      for (let round = 0; round < 4; round++) {
        const reqBody = {
          model,
          messages: turnMessages,
          stream: true,
          stream_options: { include_usage: true },
          temperature: parseFloat($('chatTemp').value) || 0.0,
          max_tokens: parseInt($('chatMaxTok').value, 10) || 512,
          chat_template_kwargs: { enable_thinking: $('chatThink').checked },
        };
        if (useTools && toolsDefs.length) {
          reqBody.tools = toolsDefs;
        }
        const res = await apiFetch('/v1/chat/completions', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          signal: state.chatAbort ? state.chatAbort.signal : undefined,
          body: JSON.stringify(reqBody),
        });
        if (!res.ok) {
          throw new Error((await res.text()) || ('HTTP ' + res.status));
        }
        const reader = res.body.getReader();
        const dec = new TextDecoder();
        let buf = '';
        let roundText = '';
        const tcMap = {};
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
              if (obj.usage) lastUsage = obj.usage;
              const d = obj.choices && obj.choices[0] && obj.choices[0].delta;
              if (d) {
                if (d.reasoning_content) {
                  if (!firstTokAt) firstTokAt = performance.now();
                  tokCount += 1;
                  fullThink += d.reasoning_content;
                  thinkDetails.classList.remove('hidden');
                  thinkSummary.textContent = 'Reasoning · ' + fmtNum(fullThink.length) + ' chars (streaming)';
                  thinkEl.textContent = fullThink;
                }
                if (d.content) {
                  if (!firstTokAt) firstTokAt = performance.now();
                  tokCount += 1;
                  roundText += d.content;
                  fullText += d.content;
                  bodyEl.innerHTML = renderChatMarkdown(fullText);
                }
                if (Array.isArray(d.tool_calls)) {
                  for (const tc of d.tool_calls) {
                    const idx = typeof tc.index === 'number' ? tc.index : 0;
                    if (!tcMap[idx]) {
                      tcMap[idx] = { id: tc.id || ('call_' + round + '_' + idx), type: 'function', function: { name: '', arguments: '' } };
                    }
                    if (tc.id) tcMap[idx].id = tc.id;
                    if (tc.function) {
                      if (tc.function.name) tcMap[idx].function.name += tc.function.name;
                      if (tc.function.arguments) tcMap[idx].function.arguments += tc.function.arguments;
                    }
                  }
                }
                const s = Math.max(0.01, (performance.now() - (firstTokAt || t0)) / 1000);
                const liveTps = state.snap && state.snap.summary && state.snap.summary.phase === 'generating'
                  ? (state.snap.summary.live_decode_tps || state.snap.summary.live_avg_decode_tps || 0)
                  : 0;
                const effTps = liveTps > 0 ? liveTps : (tokCount / s);
                state.chatTurnSpark.push(effTps);
                if (state.chatTurnSpark.length > 64) state.chatTurnSpark.shift();
                state.lastChatMetrics = {
                  decodeTps: effTps,
                  ttftMs: firstTokAt ? (firstTokAt - t0) : 0,
                  itlMs: effTps > 0.1 ? (1000 / effTps) : 0,
                  outTok: tokCount,
                  promptTok: (lastUsage && lastUsage.prompt_tokens) || 0,
                  cachedTok: (lastUsage && lastUsage.prompt_tokens_details && lastUsage.prompt_tokens_details.cached_tokens) || null,
                };
                if (state.snap) {
                  renderChatRail(state.snap);
                  drawAllCharts(state.snap);
                }
                metaEl.innerHTML = '<span class="msg-perf-pill p-mint">' + effTps.toFixed(1) + ' tok/s</span>'
                  + (firstTokAt ? ('<span class="msg-perf-pill p-slate">' + Math.round(firstTokAt - t0) + ' ms TTFT</span>') : '')
                  + '<span class="msg-perf-pill">' + tokCount + ' chunks</span>';
                feed.scrollTop = feed.scrollHeight;
              }
            } catch (_) {}
          }
        }
        const toolCalls = Object.keys(tcMap).sort((a, b) => Number(a) - Number(b)).map((k) => tcMap[k]).filter((tc) => tc.function && tc.function.name);
        if (toolCalls.length > 0 && round < 3) {
          turnMessages.push({
            role: 'assistant',
            content: roundText || null,
            tool_calls: toolCalls,
          });
          for (const tc of toolCalls) {
            const tName = tc.function.name;
            let tArgs = {};
            try { tArgs = JSON.parse(tc.function.arguments || '{}'); } catch (_) { tArgs = {}; }
            const pill = createToolPillEl(tName, tArgs, 'running', null);
            toolsWrap.appendChild(pill);
            metaEl.textContent = 'running tool ' + tName + '...';
            feed.scrollTop = feed.scrollHeight;
            let toolRes = { error: 'tool execution failed' };
            try {
              const tres = await apiFetch('/api/ui/tools/exec', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                signal: state.chatAbort ? state.chatAbort.signal : undefined,
                body: JSON.stringify({ name: tName, arguments: tArgs }),
              });
              const td = await tres.json();
              toolRes = td && td.result !== undefined ? td.result : td;
            } catch (err) {
              toolRes = { error: err.message };
            }
            const donePill = createToolPillEl(tName, tArgs, 'completed', toolRes);
            pill.replaceWith(donePill);
            turnMessages.push({
              role: 'tool',
              tool_call_id: tc.id,
              name: tName,
              content: JSON.stringify(toolRes),
            });
          }
          metaEl.textContent = 'generating answer...';
          feed.scrollTop = feed.scrollHeight;
          continue;
        }
        break;
      }

      const totalMs = performance.now() - t0;
      const ttft = firstTokAt ? firstTokAt - t0 : totalMs;
      const outTok = (lastUsage && lastUsage.completion_tokens) || tokCount;
      const promptTok = (lastUsage && lastUsage.prompt_tokens) || (state.snap && state.snap.summary && state.snap.summary.last_prompt_tokens) || 0;
      const cachedTok = (lastUsage && lastUsage.prompt_tokens_details && typeof lastUsage.prompt_tokens_details.cached_tokens === 'number')
        ? lastUsage.prompt_tokens_details.cached_tokens
        : (state.snap && state.snap.summary && state.snap.summary.last_cached_tokens) || 0;
      const genS = Math.max(0.005, (performance.now() - (firstTokAt || t0)) / 1000);
      const decTps = outTok / genS;
      const itlMs = outTok > 1 ? ((genS * 1000) / (outTok - 1)) : 0;
      const cachePct = promptTok > 0 ? Math.round((cachedTok * 100) / promptTok) : 0;
      const specEmit = (state.snap && state.snap.counters && state.snap.counters.spec_avg_emit) || 0;
      if (fullThink) {
        thinkSummary.textContent = 'Reasoning · ' + fmtNum(fullThink.length) + ' chars';
      }
      state.lastChatMetrics = {
        decodeTps: decTps,
        ttftMs: ttft,
        itlMs,
        outTok,
        promptTok,
        cachedTok,
      };
      metaEl.innerHTML =
        '<span class="msg-perf-pill p-mint">' + decTps.toFixed(1) + ' tok/s</span>'
        + '<span class="msg-perf-pill p-slate">' + Math.round(ttft) + ' ms TTFT</span>'
        + (itlMs > 0 ? ('<span class="msg-perf-pill">' + itlMs.toFixed(1) + ' ms ITL</span>') : '')
        + (cachePct > 0 ? ('<span class="msg-perf-pill p-ochre">cached ' + cachePct + '%</span>') : '')
        + (specEmit > 1.05 ? ('<span class="msg-perf-pill p-ochre">spec ' + specEmit.toFixed(2) + 'x</span>') : '')
        + '<span class="msg-perf-pill">' + fmtNum(outTok) + ' tok</span>';
      if (state.snap) {
        renderChatRail(state.snap);
        drawAllCharts(state.snap);
      }
      state.chatHistory.push({ role: 'assistant', content: fullText });
    } catch (e) {
      if (e && e.name === 'AbortError') {
        metaEl.textContent = 'stopped · ' + tokCount + ' chunks';
        metaEl.style.color = 'var(--ochre)';
        if (fullText) state.chatHistory.push({ role: 'assistant', content: fullText });
      } else {
        bodyEl.textContent = 'Error: ' + e.message;
        metaEl.textContent = 'failed';
        metaEl.style.color = 'var(--rose)';
      }
    } finally {
      state.chatBusy = false;
      state.chatAbort = null;
      $('btnSendChat').disabled = false;
      if ($('btnStopChat')) $('btnStopChat').classList.add('hidden');
    }
  }

  async function generateFlux() {
    if (state.fluxBusy) return;
    const prompt = $('fluxPrompt').value.trim();
    if (!prompt) return;
    state.fluxBusy = true;
    $('btnGenFlux').disabled = true;
    $('fluxStudioMeta').textContent = 'preparing...';
    $('fluxTimingLine').textContent = 'Checking active image model...';
    try {
      await ensureSelectedModelLoaded('image', 'imgModelSelect', 'imgAutoUnload', $('fluxTimingLine'));
      $('fluxStudioMeta').textContent = 'generating...';
      $('fluxTimingLine').textContent = 'Running image generation pipeline...';
      const seedRaw = $('fluxSeed').value.trim();
      const stepsRaw = $('fluxSteps').value.trim();
      const cfgRaw = $('fluxGuidance') ? $('fluxGuidance').value.trim() : '';
      let sizeVal = $('fluxSize').value;
      if (sizeVal === 'custom' && $('fluxCustomW') && $('fluxCustomH')) {
        const cw = Math.max(256, Math.min(4096, parseInt($('fluxCustomW').value, 10) || 1536));
        const ch = Math.max(256, Math.min(4096, parseInt($('fluxCustomH').value, 10) || 1024));
        sizeVal = cw + 'x' + ch;
      }
      const body = {
        prompt,
        size: sizeVal,
        response_format: 'url',
      };
      if (stepsRaw !== '') {
        const sv = parseInt(stepsRaw, 10);
        if (sv > 0) body.steps = sv;
      }
      if (cfgRaw !== '') {
        const gv = parseFloat(cfgRaw);
        if (!Number.isNaN(gv) && gv >= 0) body.guidance_scale = gv;
      }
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
      $('fluxTimingLine').textContent = ((tm.total_ms || 0) / 1000).toFixed(2) + 's total · TE ' + Math.round(tm.text_ms || 0) + 'ms · DiT ' + Math.round(tm.denoise_ms || 0) + 'ms · VAE ' + Math.round(tm.vae_ms || 0) + 'ms';
    } catch (e) {
      $('fluxStudioMeta').textContent = 'error';
      $('fluxTimingLine').textContent = e.message;
    } finally {
      state.fluxBusy = false;
      $('btnGenFlux').disabled = false;
    }
  }

  function wireControls() {
    const flushFn = async () => {
      try {
        const r = await apiFetch('/api/ui/cache/clear', { method: 'POST' });
        if (r.ok) showToast('Prefix cache flushed');
      } catch (_) {
        showToast('Failed to flush cache', 'err');
      }
    };
    $('btnFlushCache').addEventListener('click', flushFn);
    $('btnFlushCache2').addEventListener('click', flushFn);
    $('btnSettingsFlush').addEventListener('click', flushFn);
    if ($('btnModelsFlush')) $('btnModelsFlush').addEventListener('click', flushFn);

    const unloadAllFn = async () => {
      try {
        const r = await apiFetch('/api/ui/models/unload_all', { method: 'POST' });
        if (r.ok) {
          showToast('Unloading all pipelines to free VRAM...', 'warn');
          setTimeout(loadModels, 500);
        }
      } catch (_) {
        showToast('Unload all failed', 'err');
      }
    };
    if ($('btnTopUnloadAll')) $('btnTopUnloadAll').addEventListener('click', unloadAllFn);
    if ($('btnUnloadAllModels')) $('btnUnloadAllModels').addEventListener('click', unloadAllFn);

    if ($('btnTopLlmCtl')) {
      $('btnTopLlmCtl').addEventListener('click', async () => {
        const btn = $('btnTopLlmCtl');
        const act = btn.dataset.act || 'unload';
        btn.disabled = true;
        try {
          const r = await apiFetch('/api/ui/models/' + act, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ target: 'llm' }),
          });
          if (r.ok) {
            showToast(act === 'unload' ? 'Unloading LLM to standby' : 'Loading LLM into VRAM', act === 'unload' ? 'warn' : 'ok');
            setTimeout(loadModels, 500);
          }
        } catch (_) {
          btn.disabled = false;
          showToast('LLM ' + act + ' failed', 'err');
        }
      });
    }

    $('btnResetStats').addEventListener('click', async () => {
      try {
        const r = await apiFetch('/api/ui/stats/reset', { method: 'POST' });
        if (r.ok) showToast('Session statistics reset');
      } catch (_) {}
    });

    $('btnAuthKey').addEventListener('click', () => openAuthModal());

    const doLockUi = async () => {
      try {
        await fetch('/api/ui/auth/logout', { method: 'POST', headers: authHeaders() });
      } catch (_) {}
      state.sessionToken = '';
      sessionStorage.removeItem(SESSION_STORAGE);
      if (state.es) {
        state.es.close();
        state.es = null;
      }
      openAuthModal();
      showToast('Web UI locked');
    };
    if ($('btnLockTop')) $('btnLockTop').addEventListener('click', doLockUi);
    if ($('btnLockUi')) $('btnLockUi').addEventListener('click', doLockUi);

    $('authForm').addEventListener('submit', async (e) => {
      e.preventDefault();
      const secret = $('authKeyInput').value.trim();
      if (!secret) return;
      try {
        const lres = await fetch('/api/ui/auth/login', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ secret }),
        });
        const ldata = await lres.json().catch(() => ({}));
        if (!lres.ok || !ldata.ok) {
          openAuthModal(ldata.error || 'Invalid credentials.');
          return;
        }
        state.sessionToken = ldata.token || '';
        if (state.sessionToken) sessionStorage.setItem(SESSION_STORAGE, state.sessionToken);
        if (!state.uiPasswordSet) {
          state.apiKey = secret;
          localStorage.setItem(KEY_STORAGE, secret);
        }
        $('authKeyInput').value = '';
        if (ldata.security) renderSecurity(ldata.security);
        const sres = await fetch('/api/ui/snapshot', { headers: authHeaders() });
        if (!sres.ok) {
          openAuthModal('Authentication failed.');
          return;
        }
        closeAuthModal();
        applySnapshot(await sres.json());
        loadModels();
        refreshDojoJobs();
        refreshTrainJobs();
        connectSse();
        showToast('Console unlocked');
      } catch (_) {
        openAuthModal('Connection error.');
      }
    });

    if ($('secRequireKey')) {
      $('secRequireKey').addEventListener('change', async () => {
        const want = $('secRequireKey').checked;
        try {
          const res = await apiFetch('/api/ui/security/policy', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ require_api_key: want }),
          });
          const data = await res.json();
          if (!res.ok || !data.ok) throw new Error(data.error || ('HTTP ' + res.status));
          if (data.security) {
            if (state.snap) state.snap.security = data.security;
            renderSecurity(data.security);
            if (state.snap) renderSettings(state.snap);
          }
          showToast(want ? 'API key auth enabled for endpoints' : 'Open local-net mode enabled');
        } catch (err) {
          $('secRequireKey').checked = !want;
          showToast('Policy update failed: ' + err.message, 'err');
        }
      });
    }

    if ($('secCreateKeyForm')) {
      $('secCreateKeyForm').addEventListener('submit', async (ev) => {
        ev.preventDefault();
        const label = ($('secKeyLabel').value || '').trim();
        const custom = ($('secCustomKey').value || '').trim();
        try {
          const body = { label };
          if (custom) body.custom_key = custom;
          const res = await apiFetch('/api/ui/security/keys', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body),
          });
          const data = await res.json();
          if (!res.ok || !data.ok) throw new Error(data.error || ('HTTP ' + res.status));
          $('secKeyLabel').value = '';
          $('secCustomKey').value = '';
          if (data.key && data.key.key) {
            if ($('secNewKeyVal')) $('secNewKeyVal').textContent = data.key.key;
            if ($('secNewKeyBanner')) $('secNewKeyBanner').classList.remove('hidden');
            state.revealedKeys.add(data.key.id);
          }
          if (data.security) {
            if (state.snap) state.snap.security = data.security;
            renderSecurity(data.security);
          }
          showToast('API key created');
        } catch (err) {
          showToast('Create key failed: ' + err.message, 'err');
        }
      });
    }

    if ($('btnCopyNewKey')) {
      $('btnCopyNewKey').addEventListener('click', () => {
        const v = ($('secNewKeyVal') && $('secNewKeyVal').textContent) || '';
        if (v && navigator.clipboard) {
          navigator.clipboard.writeText(v);
          showToast('Copied new API key');
        }
      });
    }

    if ($('secKeysTbody')) {
      $('secKeysTbody').addEventListener('click', async (ev) => {
        const btn = ev.target.closest('.sec-key-act');
        if (!btn) return;
        const act = btn.dataset.act;
        const id = btn.dataset.id;
        const keys = (state.security && state.security.keys) || [];
        const item = keys.find((k) => k.id === id);
        if (act === 'reveal') {
          if (state.revealedKeys.has(id)) state.revealedKeys.delete(id);
          else state.revealedKeys.add(id);
          renderSecurity(state.security);
          return;
        }
        if (act === 'copy') {
          if (item && navigator.clipboard) {
            navigator.clipboard.writeText(item.key);
            showToast('Copied API key');
          }
          return;
        }
        if (act === 'toggle') {
          const enabled = btn.dataset.en === '1';
          try {
            const res = await apiFetch('/api/ui/security/keys/toggle', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ id, enabled }),
            });
            const data = await res.json();
            if (!res.ok || !data.ok) throw new Error(data.error || ('HTTP ' + res.status));
            if (data.security) {
              if (state.snap) state.snap.security = data.security;
              renderSecurity(data.security);
            }
            showToast(enabled ? 'API key enabled' : 'API key disabled');
          } catch (err) {
            showToast('Toggle failed: ' + err.message, 'err');
          }
          return;
        }
        if (act === 'revoke') {
          try {
            const res = await apiFetch('/api/ui/security/keys/revoke', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ id }),
            });
            const data = await res.json();
            if (!res.ok || !data.ok) throw new Error(data.error || ('HTTP ' + res.status));
            state.revealedKeys.delete(id);
            if (data.security) {
              if (state.snap) state.snap.security = data.security;
              renderSecurity(data.security);
            }
            showToast('API key revoked', 'warn');
          } catch (err) {
            showToast('Revoke failed: ' + err.message, 'err');
          }
        }
      });
    }

    if ($('secPwdForm')) {
      $('secPwdForm').addEventListener('submit', async (ev) => {
        ev.preventDefault();
        const cur = ($('secCurPwd').value || '').trim();
        const np = ($('secNewPwd').value || '').trim();
        const cp = ($('secConfirmPwd').value || '').trim();
        if (np.length < 4) {
          showToast('Password must be at least 4 characters', 'warn');
          return;
        }
        if (np !== cp) {
          showToast('Passwords do not match', 'warn');
          return;
        }
        try {
          const body = { new_password: np };
          if (state.uiPasswordSet) body.current_password = cur;
          const res = await apiFetch('/api/ui/security/password', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body),
          });
          const data = await res.json();
          if (!res.ok || !data.ok) throw new Error(data.error || ('HTTP ' + res.status));
          if (data.token) {
            state.sessionToken = data.token;
            sessionStorage.setItem(SESSION_STORAGE, data.token);
          }
          $('secCurPwd').value = '';
          $('secNewPwd').value = '';
          $('secConfirmPwd').value = '';
          if (data.security) {
            if (state.snap) state.snap.security = data.security;
            renderSecurity(data.security);
          }
          connectSse();
          showToast('Web UI password updated');
        } catch (err) {
          showToast('Password update failed: ' + err.message, 'err');
        }
      });
    }

    if ($('btnClearPwd')) {
      $('btnClearPwd').addEventListener('click', async () => {
        const cur = ($('secCurPwd').value || '').trim();
        if (!cur) {
          showToast('Enter current password to remove protection', 'warn');
          $('secCurPwd').focus();
          return;
        }
        try {
          const res = await apiFetch('/api/ui/security/password/clear', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ current_password: cur }),
          });
          const data = await res.json();
          if (!res.ok || !data.ok) throw new Error(data.error || ('HTTP ' + res.status));
          state.sessionToken = '';
          sessionStorage.removeItem(SESSION_STORAGE);
          $('secCurPwd').value = '';
          $('secNewPwd').value = '';
          $('secConfirmPwd').value = '';
          if (data.security) {
            if (state.snap) state.snap.security = data.security;
            renderSecurity(data.security);
          }
          connectSse();
          showToast('Web UI password removed', 'warn');
        } catch (err) {
          showToast('Remove password failed: ' + err.message, 'err');
        }
      });
    }

    if ($('btnTestPqc')) {
      $('btnTestPqc').addEventListener('click', async () => {
        const btn = $('btnTestPqc');
        btn.disabled = true;
        try {
          const res = await apiFetch('/api/ui/security/pqc/selftest', { method: 'POST' });
          const data = await res.json();
          if (!res.ok || !data.ok) throw new Error(data.error || ('HTTP ' + res.status));
          showToast('ML-KEM-1024 verified in ' + Number(data.elapsed_ms || 0).toFixed(2) + 'ms (ct=' + data.ct_bytes + 'B · 256-bit PQ)');
        } catch (err) {
          showToast('PQC self-test failed: ' + err.message, 'err');
        } finally {
          btn.disabled = false;
        }
      });
    }
    if ($('btnCopyPqcFp')) {
      $('btnCopyPqcFp').addEventListener('click', () => {
        const v = ($('secPqcFp') && $('secPqcFp').textContent) || '';
        if (v && v !== '--' && navigator.clipboard) {
          navigator.clipboard.writeText(v);
          showToast('Copied PQ fingerprint');
        }
      });
    }

    const pushFleetConfig = async (payload, okMsg) => {
      try {
        const res = await apiFetch('/api/ui/fleet/config', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload),
        });
        const data = await res.json();
        if (!res.ok || !data.ok) throw new Error(data.error || ('HTTP ' + res.status));
        if (data.fleet) {
          if (state.snap) state.snap.fleet = data.fleet;
          renderFleet(data.fleet);
        }
        if (okMsg) showToast(okMsg);
      } catch (err) {
        showToast('Fleet update failed: ' + err.message, 'err');
      }
    };
    if ($('flDiscovery')) {
      $('flDiscovery').addEventListener('change', () => {
        pushFleetConfig({ discovery_enabled: $('flDiscovery').checked }, $('flDiscovery').checked ? 'LAN discovery enabled' : 'LAN discovery paused');
      });
    }
    if ($('flRouting')) {
      $('flRouting').addEventListener('change', () => {
        pushFleetConfig({ routing_enabled: $('flRouting').checked }, $('flRouting').checked ? 'LAN smart routing enabled' : 'LAN smart routing disabled');
      });
    }
    if ($('flPrivateOnly')) {
      $('flPrivateOnly').addEventListener('change', () => {
        pushFleetConfig({ allow_private_lan_only: $('flPrivateOnly').checked }, 'Updated private LAN IP guard');
      });
    }
    if ($('flRequireSecret')) {
      $('flRequireSecret').addEventListener('change', () => {
        pushFleetConfig({ require_fleet_secret: $('flRequireSecret').checked }, 'Updated Fleet Secret policy');
      });
    }
    if ($('flSecretForm')) {
      $('flSecretForm').addEventListener('submit', (ev) => {
        ev.preventDefault();
        pushFleetConfig({ fleet_secret: $('flSecretInput').value }, 'Fleet secret saved');
        $('flSecretInput').value = '';
      });
    }
    if ($('btnGenFleetSecret')) {
      $('btnGenFleetSecret').addEventListener('click', () => {
        pushFleetConfig({ generate_secret: true, require_fleet_secret: true }, 'Generated 256-bit Post-Quantum Fleet Secret');
      });
    }
    if ($('btnProbeFleet')) {
      $('btnProbeFleet').addEventListener('click', async () => {
        const btn = $('btnProbeFleet');
        btn.disabled = true;
        try {
          const res = await apiFetch('/api/ui/fleet/probe', { method: 'POST' });
          const data = await res.json();
          if (data.fleet) {
            if (state.snap) state.snap.fleet = data.fleet;
            renderFleet(data.fleet);
          }
          showToast('Probed and PQC-verified LAN peers');
        } catch (err) {
          showToast('Fleet probe failed: ' + err.message, 'err');
        } finally {
          btn.disabled = false;
        }
      });
    }
    if ($('flAddPeerForm')) {
      $('flAddPeerForm').addEventListener('submit', async (ev) => {
        ev.preventDefault();
        const api_url = ($('flPeerApiUrl').value || '').trim();
        if (!api_url) {
          showToast('Peer API URL is required', 'warn');
          return;
        }
        const btn = $('btnAddPeer');
        btn.disabled = true;
        try {
          const body = {
            name: ($('flPeerName').value || '').trim(),
            api_url,
          };
          const ui_url = ($('flPeerUiUrl').value || '').trim();
          const api_key = ($('flPeerApiKey').value || '').trim();
          if (ui_url) body.ui_url = ui_url;
          if (api_key) body.api_key = api_key;
          const res = await apiFetch('/api/ui/fleet/peers/add', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body),
          });
          const data = await res.json();
          if (!res.ok || !data.ok) throw new Error(data.error || ('HTTP ' + res.status));
          $('flPeerName').value = '';
          $('flPeerApiUrl').value = '';
          $('flPeerUiUrl').value = '';
          $('flPeerApiKey').value = '';
          if (data.fleet) {
            if (state.snap) state.snap.fleet = data.fleet;
            renderFleet(data.fleet);
          }
          showToast('LAN peer added & verified');
        } catch (err) {
          showToast('Add peer failed: ' + err.message, 'err');
        } finally {
          btn.disabled = false;
        }
      });
    }
    if ($('flRoutingStrategy')) {
      $('flRoutingStrategy').addEventListener('change', () => {
        pushFleetConfig({ routing_strategy: $('flRoutingStrategy').value }, 'Routing strategy set to ' + $('flRoutingStrategy').value);
      });
    }
    if ($('btnUpdateFleetAll')) {
      $('btnUpdateFleetAll').addEventListener('click', async () => {
        const btn = $('btnUpdateFleetAll');
        btn.disabled = true;
        try {
          const res = await apiFetch('/api/ui/fleet/update_all', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ auto_restart: true, force_reset: false }),
          });
          const data = await res.json();
          if (!res.ok || !data.ok) throw new Error(data.error || ('HTTP ' + res.status));
          showToast('Triggered GitHub update on ' + (data.triggered || 0) + ' online peers');
        } catch (err) {
          showToast('Fleet update failed: ' + err.message, 'err');
        } finally {
          btn.disabled = false;
        }
      });
    }
    let managedPeerId = null;
    const openPeerModal = (peerId) => {
      const peers = (state.fleet && state.fleet.peers) || [];
      const p = peers.find((x) => x.id === peerId);
      if (!p) return;
      managedPeerId = p.id;
      if ($('pmTitle')) $('pmTitle').textContent = 'MANAGE NODE · ' + (p.name || p.host);
      if ($('pmEndpoint')) $('pmEndpoint').textContent = (p.api_url || '--') + (p.ui_url ? (' · UI ' + p.ui_url) : '');
      if ($('pmHardware')) $('pmHardware').textContent = (p.gpu_summary || '--') + ' · ' + fmtBytes(p.vram_used_bytes) + ' / ' + fmtBytes(p.vram_total_bytes);
      const meas = p.measured_mbps > 0 ? (p.measured_mbps.toFixed(1) + ' Mbps measured') : 'not tested yet';
      if ($('pmLink')) $('pmLink').textContent = (p.link_label || 'LAN') + ' · ' + meas + (p.latency_ms > 0 ? (' · ' + p.latency_ms.toFixed(1) + 'ms RTT') : '');
      if ($('pmVerPqc')) $('pmVerPqc').textContent = 'v' + (p.version || '--') + (p.git_commit ? (' · ' + p.git_commit) : '') + ' · ' + (p.pqc_verified ? 'ML-KEM-1024 VERIFIED' : 'Unverified');
      if ($('pmRouteEnabled')) $('pmRouteEnabled').checked = p.routing_enabled !== false;
      if ($('pmName')) $('pmName').value = p.name || '';
      if ($('pmPriority')) $('pmPriority').value = String(p.priority || 50);
      if ($('pmTags')) $('pmTags').value = p.tags || '';
      if ($('pmRemRequireKey')) $('pmRemRequireKey').checked = !p.open_endpoint;
      if ($('peerManageModal')) $('peerManageModal').classList.remove('hidden');
    };
    if ($('btnClosePeerModal')) {
      $('btnClosePeerModal').addEventListener('click', () => {
        if ($('peerManageModal')) $('peerManageModal').classList.add('hidden');
      });
    }
    if ($('pmPolicyForm')) {
      $('pmPolicyForm').addEventListener('submit', async (ev) => {
        ev.preventDefault();
        if (!managedPeerId) return;
        try {
          const res = await apiFetch('/api/ui/fleet/peers/policy', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              id: managedPeerId,
              routing_enabled: $('pmRouteEnabled').checked,
              priority: Number($('pmPriority').value || 50),
              tags: $('pmTags').value || '',
              name: $('pmName').value || '',
            }),
          });
          const data = await res.json();
          if (!res.ok || !data.ok) throw new Error(data.error || ('HTTP ' + res.status));
          if (data.fleet) {
            if (state.snap) state.snap.fleet = data.fleet;
            renderFleet(data.fleet);
          }
          showToast('Saved peer routing policy');
        } catch (err) {
          showToast('Policy save failed: ' + err.message, 'err');
        }
      });
    }
    const runLinkTest = async (peerId, label, btnEl) => {
      if (btnEl) btnEl.disabled = true;
      try {
        const res = await apiFetch('/api/ui/fleet/peers/linktest', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ id: peerId, mb: 4 }),
        });
        const data = await res.json();
        if (!res.ok || !data.ok) throw new Error(data.error || ('HTTP ' + res.status));
        if (data.fleet) {
          if (state.snap) state.snap.fleet = data.fleet;
          renderFleet(data.fleet);
        }
        if (managedPeerId === peerId) openPeerModal(peerId);
        showToast((label || 'Peer') + ' link: ' + Number(data.measured_mbps || 0).toFixed(1) + ' Mbps (' + Number(data.rtt_ms || 0).toFixed(1) + 'ms RTT)');
      } catch (err) {
        showToast('Link test failed: ' + err.message, 'err');
      } finally {
        if (btnEl) btnEl.disabled = false;
      }
    };
    if ($('btnPmLinkTest')) {
      $('btnPmLinkTest').addEventListener('click', () => {
        if (managedPeerId) runLinkTest(managedPeerId, $('pmName') ? $('pmName').value : 'Peer', $('btnPmLinkTest'));
      });
    }
    if ($('pmRemoteForm')) {
      $('pmRemoteForm').addEventListener('submit', async (ev) => {
        ev.preventDefault();
        if (!managedPeerId) return;
        const btn = $('btnPmApplyRemote');
        btn.disabled = true;
        try {
          const payload = {
            id: managedPeerId,
            discovery_enabled: $('pmRemDiscovery').checked,
            routing_enabled: $('pmRemRouting').checked,
            require_api_key: $('pmRemRequireKey').checked,
          };
          const idleRaw = ($('pmRemIdleUnload').value || '').trim();
          if (idleRaw !== '') payload.idle_unload_secs = Number(idleRaw);
          const res = await apiFetch('/api/ui/fleet/peers/remote_config', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload),
          });
          const data = await res.json();
          if (!res.ok || !data.ok) throw new Error(data.error || ('HTTP ' + res.status));
          if (data.fleet) {
            if (state.snap) state.snap.fleet = data.fleet;
            renderFleet(data.fleet);
          }
          showToast('Pushed settings to remote node');
        } catch (err) {
          showToast('Remote settings failed: ' + err.message, 'err');
        } finally {
          btn.disabled = false;
        }
      });
    }
    document.querySelectorAll('[data-pm-act]').forEach((btn) => {
      btn.addEventListener('click', async () => {
        if (!managedPeerId) return;
        const action = btn.dataset.pmAct;
        btn.disabled = true;
        try {
          const res = await apiFetch('/api/ui/fleet/peers/remote_action', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ id: managedPeerId, action }),
          });
          const data = await res.json();
          if (!res.ok || !data.ok) throw new Error(data.error || ('HTTP ' + res.status));
          showToast('Executed ' + action + ' on ' + (data.peer || 'peer'));
        } catch (err) {
          showToast('Action failed: ' + err.message, 'err');
        } finally {
          btn.disabled = false;
        }
      });
    });

    if ($('fleetNodesGrid')) {
      $('fleetNodesGrid').addEventListener('click', async (ev) => {
        const togBtn = ev.target.closest('.fl-toggle-route');
        if (togBtn) {
          const id = togBtn.dataset.id;
          const next = togBtn.dataset.next === '1';
          togBtn.disabled = true;
          try {
            const res = await apiFetch('/api/ui/fleet/peers/policy', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ id, routing_enabled: next }),
            });
            const data = await res.json();
            if (!res.ok || !data.ok) throw new Error(data.error || ('HTTP ' + res.status));
            if (data.fleet) {
              if (state.snap) state.snap.fleet = data.fleet;
              renderFleet(data.fleet);
            }
            showToast(next ? 'Enabled routing to peer' : 'Paused routing to peer', next ? 'ok' : 'warn');
          } catch (err) {
            showToast('Toggle routing failed: ' + err.message, 'err');
          } finally {
            togBtn.disabled = false;
          }
          return;
        }
        const manBtn = ev.target.closest('.fl-manage-peer');
        if (manBtn) {
          openPeerModal(manBtn.dataset.id);
          return;
        }
        const ltBtn = ev.target.closest('.fl-linktest');
        if (ltBtn) {
          runLinkTest(ltBtn.dataset.id, ltBtn.dataset.name, ltBtn);
          return;
        }
        const btn = ev.target.closest('.fl-rm-peer');
        if (!btn) return;
        const id = btn.dataset.id;
        try {
          const res = await apiFetch('/api/ui/fleet/peers/remove', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ id }),
          });
          const data = await res.json();
          if (!res.ok || !data.ok) throw new Error(data.error || ('HTTP ' + res.status));
          if (data.fleet) {
            if (state.snap) state.snap.fleet = data.fleet;
            renderFleet(data.fleet);
          }
          showToast('Removed LAN peer', 'warn');
        } catch (err) {
          showToast('Remove peer failed: ' + err.message, 'err');
        }
      });
    }

    let inspectedHfRepo = '';
    const inspectHfRepo = async (repoRaw) => {
      const repo = (repoRaw || '').trim();
      if (!repo) {
        showToast('Enter a HuggingFace repository ID or URL', 'warn');
        return;
      }
      if ($('hfRepoInput')) $('hfRepoInput').value = repo;
      const btn = $('btnHfInspect');
      if (btn) btn.disabled = true;
      try {
        const rev = ($('hfRevision') ? $('hfRevision').value : 'main').trim() || 'main';
        const res = await apiFetch('/api/ui/hf/files?repo=' + encodeURIComponent(repo) + '&rev=' + encodeURIComponent(rev));
        const data = await res.json();
        if (!res.ok || !data.ok) throw new Error(data.error || ('HTTP ' + res.status));
        inspectedHfRepo = data.repo_id;
        if ($('hfRepoInput')) $('hfRepoInput').value = data.repo_id;
        const files = data.files || [];
        const tb = $('hfFilesTbody');
        if (tb) {
          if (!files.length) {
            tb.innerHTML = '<tr><td colspan="4" class="empty">No files found in repository.</td></tr>';
          } else {
            tb.innerHTML = files.map((f) => {
              const checked = f.is_meta ? ' checked' : '';
              return '<tr>'
                + '<td><input type="checkbox" class="hf-file-cb" value="' + esc(f.path) + '"' + checked + '></td>'
                + '<td title="' + esc(f.path) + '">' + esc(f.path) + '</td>'
                + '<td>' + (f.quant ? ('<span class="fleet-tag">' + esc(f.quant) + '</span>') : '<span class="c-dim">--</span>') + '</td>'
                + '<td class="num">' + fmtBytes(f.size_bytes || 0) + '</td>'
                + '</tr>';
            }).join('');
          }
        }
        if ($('btnHfDownloadSelected')) $('btnHfDownloadSelected').disabled = files.length === 0;
        if ($('btnHfDownloadAll')) $('btnHfDownloadAll').disabled = files.length === 0;
        showToast('Loaded ' + files.length + ' files from ' + data.repo_id);
      } catch (err) {
        showToast('Inspect failed: ' + err.message, 'err');
      } finally {
        if (btn) btn.disabled = false;
      }
    };
    if ($('hfSearchForm')) {
      $('hfSearchForm').addEventListener('submit', async (ev) => {
        ev.preventDefault();
        const btn = $('btnHfSearch');
        btn.disabled = true;
        try {
          const q = ($('hfSearchInput').value || '').trim();
          const filter = $('hfFilterSel') ? $('hfFilterSel').value : 'gguf';
          const res = await apiFetch('/api/ui/hf/search?q=' + encodeURIComponent(q) + '&filter=' + encodeURIComponent(filter) + '&limit=15');
          const data = await res.json();
          if (!res.ok || !data.ok) throw new Error(data.error || ('HTTP ' + res.status));
          const models = data.models || [];
          const tb = $('hfSearchTbody');
          if (tb) {
            if (!models.length) {
              tb.innerHTML = '<tr><td colspan="4" class="empty">No models matched your search.</td></tr>';
            } else {
              tb.innerHTML = models.map((m) => (
                '<tr>'
                + '<td><strong>' + esc(m.id) + '</strong>' + (m.gated ? ' <span class="fleet-tag">GATED</span>' : '') + (m.pipeline_tag ? ('<div class="c-dim" style="font-size:10px">' + esc(m.pipeline_tag) + '</div>') : '') + '</td>'
                + '<td class="num">' + fmtNum(m.downloads || 0) + '</td>'
                + '<td class="num">' + fmtNum(m.likes || 0) + '</td>'
                + '<td class="num"><button type="button" class="btn-line hf-pick-repo" data-repo="' + esc(m.id) + '">Inspect</button></td>'
                + '</tr>'
              )).join('');
            }
          }
        } catch (err) {
          showToast('HuggingFace search failed: ' + err.message, 'err');
        } finally {
          btn.disabled = false;
        }
      });
    }
    if ($('hfSearchTbody')) {
      $('hfSearchTbody').addEventListener('click', (ev) => {
        const b = ev.target.closest('.hf-pick-repo');
        if (b) inspectHfRepo(b.dataset.repo);
      });
    }
    if ($('hfInspectForm')) {
      $('hfInspectForm').addEventListener('submit', (ev) => {
        ev.preventDefault();
        inspectHfRepo($('hfRepoInput').value);
      });
    }
    if ($('hfSelectAllFiles')) {
      $('hfSelectAllFiles').addEventListener('change', () => {
        const on = $('hfSelectAllFiles').checked;
        document.querySelectorAll('.hf-file-cb').forEach((cb) => { cb.checked = on; });
      });
    }
    const startHfDownload = async (filesList) => {
      const repo = (inspectedHfRepo || ($('hfRepoInput') ? $('hfRepoInput').value : '')).trim();
      if (!repo) {
        showToast('Inspect or enter a repository first', 'warn');
        return;
      }
      try {
        const body = {
          repo_id: repo,
          files: filesList,
          dest_subdir: ($('hfDestSubdir') ? $('hfDestSubdir').value : '').trim() || null,
          revision: ($('hfRevision') ? $('hfRevision').value : 'main').trim() || 'main',
        };
        const res = await apiFetch('/api/ui/hf/download', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
        });
        const data = await res.json();
        if (!res.ok || !data.ok) throw new Error(data.error || ('HTTP ' + res.status));
        if (data.hf) renderHf(data.hf);
        showToast('Started downloading ' + repo);
      } catch (err) {
        showToast('Download failed: ' + err.message, 'err');
      }
    };
    if ($('btnHfDownloadSelected')) {
      $('btnHfDownloadSelected').addEventListener('click', () => {
        const chosen = Array.from(document.querySelectorAll('.hf-file-cb:checked')).map((cb) => cb.value);
        if (!chosen.length) {
          showToast('Select at least one file to download', 'warn');
          return;
        }
        startHfDownload(chosen);
      });
    }
    if ($('btnHfDownloadAll')) {
      $('btnHfDownloadAll').addEventListener('click', () => startHfDownload([]));
    }
    if ($('hfJobsList')) {
      $('hfJobsList').addEventListener('click', async (ev) => {
        const b = ev.target.closest('.hf-cancel-btn');
        if (!b) return;
        try {
          const res = await apiFetch('/api/ui/hf/cancel', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ job_id: b.dataset.id }),
          });
          const data = await res.json();
          if (data.hf) renderHf(data.hf);
          showToast('Cancelled download', 'warn');
        } catch (err) {
          showToast('Cancel failed: ' + err.message, 'err');
        }
      });
    }
    if ($('hfTokenForm')) {
      $('hfTokenForm').addEventListener('submit', async (ev) => {
        ev.preventDefault();
        const tok = ($('hfTokenInput').value || '').trim();
        if (!tok) {
          showToast('Enter a HuggingFace token first', 'warn');
          return;
        }
        try {
          const res = await apiFetch('/api/ui/hf/token', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ token: tok }),
          });
          const data = await res.json();
          if (!res.ok || !data.ok) throw new Error(data.error || ('HTTP ' + res.status));
          $('hfTokenInput').value = '';
          if (data.hf) renderHf(data.hf);
          showToast('Saved HuggingFace access token');
        } catch (err) {
          showToast('Token save failed: ' + err.message, 'err');
        }
      });
    }
    if ($('btnHfClearToken')) {
      $('btnHfClearToken').addEventListener('click', async () => {
        try {
          const res = await apiFetch('/api/ui/hf/token', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ token: null }),
          });
          const data = await res.json();
          if (data.hf) renderHf(data.hf);
          showToast('Cleared HuggingFace token', 'warn');
        } catch (err) {
          showToast('Clear token failed: ' + err.message, 'err');
        }
      });
    }
    const triggerUpdateCheck = async (silent) => {
      const btn = $('btnCheckUpdate');
      if (btn) btn.disabled = true;
      try {
        const res = await apiFetch('/api/ui/update/check', { method: 'POST' });
        const data = await res.json();
        if (data.update) renderUpdate(data.update);
        if (!silent) {
          const avail = data.update && data.update.info && data.update.info.update_available;
          showToast(avail ? 'New RAD update available on GitHub!' : 'RAD is up to date with origin/main');
        }
      } catch (err) {
        if (!silent) showToast('Update check failed: ' + err.message, 'err');
      } finally {
        if (btn) btn.disabled = false;
      }
    };
    if ($('btnCheckUpdate')) {
      $('btnCheckUpdate').addEventListener('click', () => triggerUpdateCheck(false));
    }
    if ($('btnTopUpdate')) {
      $('btnTopUpdate').addEventListener('click', () => {
        const tabBtn = document.querySelector('#tabBar .tab[data-tab="settings"]');
        if (tabBtn) tabBtn.click();
        if ($('updateBlock')) $('updateBlock').scrollIntoView({ behavior: 'smooth', block: 'start' });
      });
    }
    if ($('btnApplyUpdate')) {
      $('btnApplyUpdate').addEventListener('click', async () => {
        const btn = $('btnApplyUpdate');
        btn.disabled = true;
        try {
          if ($('updLogOut')) $('updLogOut').textContent = 'Starting update job...';
          const auto_restart = $('updAutoRestart') ? $('updAutoRestart').checked : true;
          const force_reset = $('updForceReset') ? $('updForceReset').checked : false;
          const res = await apiFetch('/api/ui/update/apply', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ auto_restart, force_reset }),
          });
          const data = await res.json();
          if (!res.ok || !data.ok) throw new Error(data.error || ('HTTP ' + res.status));
          if (data.update) renderUpdate(data.update);
          ensureUpdatePoll(false);
          showToast('Started GitHub pull & release build');
        } catch (err) {
          showToast('Update failed: ' + err.message, 'err');
          btn.disabled = false;
        }
      });
    }
    if ($('btnRestartUpdate')) {
      $('btnRestartUpdate').addEventListener('click', async () => {
        const btn = $('btnRestartUpdate');
        btn.disabled = true;
        try {
          const res = await apiFetch('/api/ui/update/restart', { method: 'POST' });
          const data = await res.json();
          if (!res.ok || !data.ok) throw new Error(data.error || ('HTTP ' + res.status));
          showToast('Restarting RAD server — reconnecting shortly...', 'warn');
        } catch (err) {
          showToast('Restart failed: ' + err.message, 'err');
          btn.disabled = false;
        }
      });
    }
    setTimeout(() => triggerUpdateCheck(true), 4000);

    $('matrixCanvas').addEventListener('mousemove', (e) => {
      if (!state.snap) return;
      const arch = (state.snap.model && state.snap.model.arch) || {};
      const cols = (Array.isArray(arch.layer_kinds) && arch.layer_kinds.length) || 32;
      const rect = e.currentTarget.getBoundingClientRect();
      const rel = Math.max(0, Math.min(0.9999, (e.clientX - rect.left) / Math.max(1, rect.width)));
      const col = Math.floor(rel * cols);
      if (col !== state.hoverCol) {
        state.hoverCol = col;
        drawTopology(state.snap);
      }
    });
    $('matrixCanvas').addEventListener('mouseleave', () => {
      if (state.hoverCol !== -1) {
        state.hoverCol = -1;
        if (state.snap) drawTopology(state.snap);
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
      if (state.chatAbort) state.chatAbort.abort();
      state.chatHistory = [];
      $('chatFeed').innerHTML = '<div class="empty">Conversation cleared.</div>';
      showToast('Chat cleared');
    });
    if ($('btnStopChat')) {
      $('btnStopChat').addEventListener('click', () => {
        if (state.chatAbort) state.chatAbort.abort();
      });
    }
    if ($('btnExportChat')) {
      $('btnExportChat').addEventListener('click', () => {
        if (!state.chatHistory.length) {
          showToast('No messages to export', 'warn');
          return;
        }
        const md = state.chatHistory.map((m) => '### ' + m.role.toUpperCase() + '\n\n' + m.content).join('\n\n---\n\n');
        const blob = new Blob([md], { type: 'text/markdown' });
        const a = document.createElement('a');
        a.href = URL.createObjectURL(blob);
        a.download = 'rad-chat-' + Date.now() + '.md';
        a.click();
        showToast('Chat exported as Markdown');
      });
    }

    $('btnGenFlux').addEventListener('click', generateFlux);
    $('btnRefreshModels').addEventListener('click', () => { loadModels(); showToast('Models refreshed'); });
    if ($('localModelFilter')) {
      $('localModelFilter').addEventListener('input', (e) => {
        state.localModelQuery = e.target.value;
        if (state.modelsData) renderLocalModelsTable(state.modelsData.local);
      });
    }
    if ($('localModTabs')) {
      $('localModTabs').addEventListener('click', (e) => {
        const btn = e.target.closest('.f-btn');
        if (!btn) return;
        state.localModFilter = btn.dataset.mod || 'all';
        document.querySelectorAll('#localModTabs .f-btn').forEach((b) => b.classList.toggle('active', b === btn));
        if (state.modelsData) renderLocalModelsTable(state.modelsData.local);
      });
    }
    if ($('catalogModTabs')) {
      $('catalogModTabs').addEventListener('click', (e) => {
        const btn = e.target.closest('.f-btn');
        if (!btn) return;
        state.catalogModFilter = btn.dataset.cmod || 'all';
        document.querySelectorAll('#catalogModTabs .f-btn').forEach((b) => b.classList.toggle('active', b === btn));
        if (state.modelsData) renderCatalogTable(state.modelsData.catalog);
      });
    }
    const applyModelsDir = async (payload, btnEl) => {
      if (btnEl) btnEl.disabled = true;
      try {
        const res = await apiFetch('/api/ui/models/dir', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload),
        });
        const data = await res.json();
        if (!res.ok || !data.ok) throw new Error(data.error || ('HTTP ' + res.status));
        if (data.hf) renderHf(data.hf);
        showToast('Models directory set to ' + data.models_dir);
        await loadModels();
      } catch (err) {
        showToast('Change models dir failed: ' + err.message, 'err');
      } finally {
        if (btnEl) btnEl.disabled = false;
      }
    };
    if ($('modelsDirForm')) {
      $('modelsDirForm').addEventListener('submit', (ev) => {
        ev.preventDefault();
        const p = ($('modelsDirInput').value || '').trim();
        if (!p) {
          showToast('Enter a models directory path', 'warn');
          return;
        }
        applyModelsDir({ path: p, use_hf_cache: false }, $('btnApplyModelsDir'));
      });
    }
    if ($('btnUseHfCache')) {
      $('btnUseHfCache').addEventListener('click', () => {
        applyModelsDir({ use_hf_cache: true }, $('btnUseHfCache'));
      });
    }
    if ($('audioMode')) {
      $('audioMode').addEventListener('change', (e) => {
        const isSpeech = e.target.value === 'speech';
        if ($('audioDurWrap')) $('audioDurWrap').classList.toggle('hidden', isSpeech);
        if ($('audioStepsWrap')) $('audioStepsWrap').classList.toggle('hidden', isSpeech);
        if ($('audioCfgWrap')) $('audioCfgWrap').classList.toggle('hidden', isSpeech);
        if ($('audioVoiceWrap')) $('audioVoiceWrap').classList.toggle('hidden', !isSpeech);
        if ($('audioEndpointNote')) $('audioEndpointNote').textContent = isSpeech ? '/v1/audio/speech' : '/v1/audio/generations';
      });
    }
    if ($('btnGenAudio')) {
      $('btnGenAudio').addEventListener('click', async () => {
        if (state.audioBusy) return;
        const prompt = ($('audioPrompt').value || '').trim();
        if (!prompt) return;
        state.audioBusy = true;
        $('btnGenAudio').disabled = true;
        const t0 = performance.now();
        try {
          await ensureSelectedModelLoaded('audio', 'audioModelSelect', 'audioAutoUnload', $('audioTimingLine'));
          const mode = ($('audioMode') && $('audioMode').value) || 'generate';
          $('audioTimingLine').textContent = mode === 'speech' ? 'Synthesizing speech on GPU...' : 'Generating audio on GPU...';
          const isSpeech = mode === 'speech';
          const endpoint = isSpeech ? '/v1/audio/speech' : '/v1/audio/generations';
          const seedRaw = ($('audioSeed').value || '').trim();
          const body = isSpeech
            ? { input: prompt, voice: ($('audioVoice').value || 'default').trim() || 'default', response_format: 'wav' }
            : {
                prompt,
                seconds_total: parseFloat($('audioDuration').value) || 10,
                steps: parseInt($('audioSteps').value, 10) || 32,
                cfg_scale: parseFloat($('audioCfg').value) || 7.0,
                response_format: 'wav',
              };
          if (!isSpeech && seedRaw !== '') body.seed = parseInt(seedRaw, 10);
          const res = await apiFetch(endpoint, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body),
          });
          if (!res.ok) {
            const errTxt = await res.text();
            throw new Error(errTxt || ('HTTP ' + res.status));
          }
          const ct = res.headers.get('content-type') || '';
          let blob;
          if (ct.includes('application/json')) {
            const d = await res.json();
            const b64 = (d.data && d.data[0] && d.data[0].b64_audio) || d.audio_base64 || '';
            const bin = atob(b64);
            const arr = new Uint8Array(bin.length);
            for (let i = 0; i < bin.length; i++) arr[i] = bin.charCodeAt(i);
            blob = new Blob([arr], { type: 'audio/wav' });
          } else {
            blob = await res.blob();
          }
          const url = URL.createObjectURL(blob);
          $('audioPlaceholder').classList.add('hidden');
          $('audioPreview').src = url;
          $('audioPreview').classList.remove('hidden');
          $('audioDownload').href = url;
          $('audioDownload').classList.remove('hidden');
          const dt = ((performance.now() - t0) / 1000).toFixed(2);
          $('audioTimingLine').textContent = 'Done in ' + dt + 's · ' + fmtBytes(blob.size);
          showToast('Audio generated in ' + dt + 's');
        } catch (err) {
          $('audioTimingLine').textContent = 'Error: ' + err.message;
          showToast('Audio generation failed', 'err');
        } finally {
          state.audioBusy = false;
          $('btnGenAudio').disabled = false;
        }
      });
    }
    $('catalogFilter').addEventListener('input', (e) => {
      state.catalogQuery = e.target.value;
      if (state.modelsData) renderCatalogTable(state.modelsData.catalog);
    });

    document.querySelector('.log-tabs').addEventListener('click', (e) => {
      const btn = e.target.closest('.f-btn');
      if (!btn) return;
      state.logLevel = btn.dataset.lvl;
      document.querySelectorAll('.log-tabs .f-btn').forEach((b) => b.classList.toggle('active', b === btn));
      if (state.snap) renderLogs(state.snap);
    });
    $('logSearch').addEventListener('input', (e) => {
      state.logQuery = e.target.value;
      if (state.snap) renderLogs(state.snap);
    });

    const markSettingsDirty = () => {
      state.settingsDirty = true;
      $('settingsSavedMsg').textContent = 'unsaved';
    };
    $('settingsForm').addEventListener('input', markSettingsDirty);
    $('settingsForm').addEventListener('change', markSettingsDirty);
    if ($('unloadPresets')) {
      $('unloadPresets').addEventListener('click', (e) => {
        const btn = e.target.closest('.f-btn');
        if (!btn) return;
        const secs = parseInt(btn.dataset.secs || '0', 10);
        if (secs === 0) {
          $('setSmartUnload').checked = false;
          syncUnloadPresetPills(false, parseInt($('setIdleUnloadSecs').value, 10) || 1800);
        } else {
          $('setSmartUnload').checked = true;
          $('setIdleUnloadSecs').value = secs;
          syncUnloadPresetPills(true, secs);
        }
        markSettingsDirty();
      });
    }
    if ($('btnRestoreSettings')) {
      $('btnRestoreSettings').addEventListener('click', async () => {
        try {
          const res = await apiFetch('/api/ui/settings/reset', { method: 'POST' });
          if (res.ok) {
            const d = await res.json();
            state.settingsDirty = false;
            if (state.snap && d.settings) {
              state.snap.settings = d.settings;
              renderSettings(state.snap);
            }
            $('settingsSavedMsg').textContent = 'defaults restored';
            showToast('Runtime settings restored to defaults');
          }
        } catch (_) {
          showToast('Failed to restore defaults', 'err');
        }
      });
    }
    if ($('btnExportDiag')) {
      $('btnExportDiag').addEventListener('click', async () => {
        try {
          const res = await apiFetch('/api/ui/diagnostics');
          if (!res.ok) throw new Error('HTTP ' + res.status);
          const blob = await res.blob();
          const a = document.createElement('a');
          a.href = URL.createObjectURL(blob);
          a.download = 'rad-diagnostics.json';
          a.click();
          showToast('Diagnostics JSON exported');
        } catch (_) {
          showToast('Diagnostics export failed', 'err');
        }
      });
    }
    if ($('btnCopyBaseUrl')) {
      $('btnCopyBaseUrl').addEventListener('click', () => {
        const txt = ($('cfgBaseUrl') && $('cfgBaseUrl').textContent) || '';
        if (txt && navigator.clipboard) {
          navigator.clipboard.writeText(txt);
          showToast('Copied ' + txt);
        }
      });
    }
    $('settingsForm').addEventListener('submit', async (e) => {
      e.preventDefault();
      const body = {
        override_sampling: $('setOverrideSampling').checked,
        force_override_all: $('setForceOverride') ? $('setForceOverride').checked : false,
        default_temperature: parseFloat($('setTemp').value) || 0.0,
        default_top_p: parseFloat($('setTopP').value) || 0.95,
        default_top_k: parseInt($('setTopK').value, 10) || 0,
        default_min_p: $('setMinP') ? (parseFloat($('setMinP').value) || 0.0) : 0.0,
        default_repetition_penalty: $('setRepPen') ? (parseFloat($('setRepPen').value) || 1.0) : 1.0,
        default_max_tokens: parseInt($('setMaxTok').value, 10) || 4096,
        default_thinking: $('setThinking').checked,
        default_system_prompt: $('setSysPrompt') ? $('setSysPrompt').value : '',
        spec_enabled: $('setSpec').checked,
        mtp_depth: parseInt($('setMtpDepth').value, 10) || 0,
        prefix_cache_enabled: $('setPrefixCache').checked,
        smart_unload_enabled: $('setSmartUnload').checked,
        idle_unload_secs: parseInt($('setIdleUnloadSecs').value, 10) || 1800,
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
          const d = await res.json();
          state.settingsDirty = false;
          if (state.snap && d.settings) {
            state.snap.settings = d.settings;
            renderSettings(state.snap);
          }
          $('settingsSavedMsg').textContent = 'saved';
          showToast('Settings saved');
        }
      } catch (_) {
        $('settingsSavedMsg').textContent = 'failed';
        showToast('Failed to save settings', 'err');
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
      const mbtn = e.target.closest('.model-ctl');
      if (mbtn) {
        const target = mbtn.dataset.target;
        const act = mbtn.dataset.act;
        mbtn.disabled = true;
        apiFetch('/api/ui/models/' + act, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ target }),
        }).then(() => setTimeout(loadModels, 400)).catch(() => { mbtn.disabled = false; });
        return;
      }
      const sbtn = e.target.closest('.switch-model-btn');
      if (sbtn) {
        const target = sbtn.dataset.target;
        const path = sbtn.dataset.path;
        const name = sbtn.dataset.name || '';
        switchActiveModel(target, path, { unloadOthers: true, triggerBtn: sbtn, name }).catch(() => {});
        return;
      }
      const pbtn = e.target.closest('.catalog-pull-btn, .rt-pull-btn');
      if (pbtn) {
        let files = [];
        if (pbtn.dataset.files) {
          try {
            const parsed = JSON.parse(pbtn.dataset.files);
            if (Array.isArray(parsed)) files = parsed;
          } catch (_) {}
        }
        quickPullModel(pbtn.dataset.repo, pbtn.dataset.subdir, pbtn, files);
        return;
      }
      const dbtn = e.target.closest('.delete-model-btn');
      if (dbtn) {
        const dPath = dbtn.dataset.path;
        const dName = dbtn.dataset.name || dPath;
        const dSz = Number(dbtn.dataset.size || 0);
        if (!window.confirm('Delete "' + dName + '" (' + fmtBytes(dSz) + ') permanently from disk?')) {
          return;
        }
        dbtn.disabled = true;
        dbtn.textContent = 'Deleting...';
        apiFetch('/api/ui/models/delete', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ path: dPath }),
        })
          .then((r) => r.json().then((d) => ({ ok: r.ok, d })))
          .then(({ ok, d }) => {
            if (!ok || !d.ok) throw new Error(d.error || 'Delete failed');
            showToast('Deleted ' + dName + ' (freed ' + fmtBytes(dSz) + ')', 'warn');
            return loadModels();
          })
          .catch((err) => {
            showToast('Delete failed: ' + err.message, 'err');
            dbtn.disabled = false;
            dbtn.textContent = 'Delete';
          });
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

    let viewer3d = null;
    function ensureViewer3d() {
      if (!viewer3d && window.Rad3DViewer && $('viewer3dCanvas')) {
        viewer3d = new window.Rad3DViewer($('viewer3dCanvas'));
      }
      return viewer3d;
    }

    document.querySelectorAll('.v3d-mode').forEach((btn) => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('.v3d-mode').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        const v = ensureViewer3d();
        if (v) v.setMode(parseInt(btn.dataset.v3dMode || '0', 10));
      });
    });

    let mesh3dRefDataUrl = null;
    function loadMesh3dRefFile(f) {
      if (!f) return;
      const rdr = new FileReader();
      rdr.onload = () => {
        mesh3dRefDataUrl = rdr.result;
        $('mesh3dRefPreview').src = mesh3dRefDataUrl;
        $('mesh3dRefPreview').classList.remove('hidden');
        $('mesh3dDropHint').classList.add('hidden');
      };
      rdr.readAsDataURL(f);
    }
    if ($('mesh3dFile')) {
      $('mesh3dFile').addEventListener('change', (e) => {
        loadMesh3dRefFile(e.target.files && e.target.files[0]);
      });
    }
    if ($('drop3dZone')) {
      const dz = $('drop3dZone');
      dz.addEventListener('dragover', (e) => {
        e.preventDefault();
        dz.classList.add('dragover');
      });
      dz.addEventListener('dragleave', () => dz.classList.remove('dragover'));
      dz.addEventListener('drop', (e) => {
        e.preventDefault();
        dz.classList.remove('dragover');
        const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
        if (f) loadMesh3dRefFile(f);
      });
    }

    if ($('btnGen3d')) {
      $('btnGen3d').addEventListener('click', async () => {
        if (!mesh3dRefDataUrl) {
          $('mesh3dTimingLine').textContent = 'Select a reference image first';
          return;
        }
        const btn = $('btnGen3d');
        btn.disabled = true;
        $('mesh3dTimingLine').textContent = 'Checking active 3D model...';
        try {
          await ensureSelectedModelLoaded('mesh3d', 'mesh3dModelSelect', 'mesh3dAutoUnload', $('mesh3dTimingLine'));
          $('mesh3dTimingLine').textContent = 'Generating 3D mesh on GPU...';
          const res = await apiFetch('/v1/3d/generations', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              image: mesh3dRefDataUrl,
              resolution: parseInt($('mesh3dRes').value, 10) || 512,
              steps: parseInt($('mesh3dSteps').value, 10) || 12,
              guidance: parseFloat($('mesh3dGuidance').value) || 7.5,
              seed: parseInt($('mesh3dSeed').value, 10) || 42,
              generate_texture: $('mesh3dTex').checked,
              output_format: $('mesh3dFmt').value || 'glb',
            }),
          });
          const data = await res.json();
          if (!res.ok) throw new Error(data.error || ('HTTP ' + res.status));
          let bytes;
          if (data.url) {
            const meshRes = await apiFetch(data.url);
            if (!meshRes.ok) throw new Error('Mesh download failed: HTTP ' + meshRes.status);
            bytes = new Uint8Array(await meshRes.arrayBuffer());
          } else {
            const b64 = data.data && data.data[0] && data.data[0].b64_json;
            const binStr = atob(b64);
            bytes = new Uint8Array(binStr.length);
            for (let i = 0; i < binStr.length; i++) bytes[i] = binStr.charCodeAt(i);
          }
          const fmt = $('mesh3dFmt').value || 'glb';
          const blob = new Blob([bytes], { type: data.content_type || 'model/gltf-binary' });
          const url = URL.createObjectURL(blob);
          const dl = $('mesh3dDownload');
          dl.href = url;
          dl.download = 'rad_mesh.' + fmt;
          dl.classList.remove('hidden');
          if (fmt === 'glb') {
            const v = ensureViewer3d();
            if (v) v.loadGlb(bytes.buffer);
          }
          $('mesh3dHud').textContent = (data.arch || '3D') + ' · ' + fmtNum(data.vertices || 0) + ' verts · ' + fmtNum(data.faces || 0) + ' faces · ' + (data.elapsed_secs || 0).toFixed(2) + 's';
          $('mesh3dTimingLine').textContent = 'Done in ' + (data.elapsed_secs || 0).toFixed(2) + 's (' + fmtNum(data.faces || 0) + ' tris)';
        } catch (err) {
          $('mesh3dTimingLine').textContent = 'Error: ' + err.message;
        } finally {
          btn.disabled = false;
        }
      });
    }

    if ($('btnGenVideo')) {
      $('btnGenVideo').addEventListener('click', async () => {
        const prompt = ($('videoPrompt').value || '').trim();
        if (!prompt) return;
        const btn = $('btnGenVideo');
        btn.disabled = true;
        $('videoTimingLine').textContent = 'Checking active video model...';
        try {
          await ensureSelectedModelLoaded('video', 'videoModelSelect', 'videoAutoUnload', $('videoTimingLine'));
          $('videoTimingLine').textContent = 'Rendering video on GPU...';
          const [w, h] = ($('videoSize').value || '768x448').split('x').map((n) => parseInt(n, 10));
          const body = {
            prompt,
            width: w,
            height: h,
            num_frames: parseInt($('videoFrames').value, 10) || 49,
            steps: parseInt($('videoSteps').value, 10) || 4,
            guidance: parseFloat($('videoGuidance').value) || 1.0,
            turbo: $('videoTurbo').checked,
            output_format: 'mp4',
          };
          const seedVal = ($('videoSeed').value || '').trim();
          if (seedVal) body.seed = parseInt(seedVal, 10);
          const refFile = $('videoRefInput').files && $('videoRefInput').files[0];
          if (refFile) {
            body.image = await new Promise((resolve) => {
              const r = new FileReader();
              r.onload = () => resolve(r.result);
              r.readAsDataURL(refFile);
            });
          }
          const res = await apiFetch('/v1/videos/generations', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body),
          });
          const data = await res.json();
          if (!res.ok) throw new Error(data.error || ('HTTP ' + res.status));
          let bytes;
          if (data.url) {
            const meshRes = await apiFetch(data.url);
            if (!meshRes.ok) throw new Error('Mesh download failed: HTTP ' + meshRes.status);
            bytes = new Uint8Array(await meshRes.arrayBuffer());
          } else {
            const b64 = data.data && data.data[0] && data.data[0].b64_json;
            const binStr = atob(b64);
            bytes = new Uint8Array(binStr.length);
            for (let i = 0; i < binStr.length; i++) bytes[i] = binStr.charCodeAt(i);
          }
          const url = URL.createObjectURL(new Blob([bytes], { type: 'video/mp4' }));
          $('videoPlaceholder').classList.add('hidden');
          $('videoPreview').src = url;
          $('videoPreview').classList.remove('hidden');
          $('videoDownload').href = url;
          $('videoDownload').classList.remove('hidden');
          $('videoTimingLine').textContent = (data.variant || 'video') + ' · DiT ' + (data.dit_secs || 0).toFixed(1) + 's · VAE ' + (data.vae_secs || 0).toFixed(1) + 's · total ' + (data.elapsed_secs || 0).toFixed(1) + 's';
        } catch (err) {
          $('videoTimingLine').textContent = 'Error: ' + err.message;
        } finally {
          btn.disabled = false;
        }
      });
    }

    if ($('llmName')) {
      $('llmName').addEventListener('click', () => {
        const studioTab = document.querySelector('.tab[data-tab="studio"]');
        if (studioTab) studioTab.click();
        if (!state.modelsData) loadModels();
        setTimeout(() => {
          if ($('llmModelSelect')) $('llmModelSelect').focus();
        }, 60);
      });
    }
    if ($('btnBrowseDrafters')) {
      $('btnBrowseDrafters').addEventListener('click', () => {
        const modelsTab = document.querySelector('#tabBar .tab[data-tab="models"]');
        if (modelsTab) modelsTab.click();
        state.localModFilter = 'drafter';
        state.catalogModFilter = 'drafter';
        document.querySelectorAll('#localModTabs .f-btn').forEach((b) => b.classList.toggle('active', b.dataset.mod === 'drafter'));
        document.querySelectorAll('#catalogModTabs .f-btn').forEach((b) => b.classList.toggle('active', b.dataset.cmod === 'drafter'));
        if (state.modelsData) {
          renderLocalModelsTable(state.modelsData.local || []);
          renderCatalogTable(state.modelsData.catalog || []);
        } else {
          loadModels();
        }
      });
    }
    if ($('llmDrafterSelect')) {
      $('llmDrafterSelect').addEventListener('change', () => {
        syncSpecModeSelect();
      });
    }
    if ($('llmModelSelect')) {
      $('llmModelSelect').addEventListener('change', () => {
        autoMatchDrafterForSelectedModel();
        renderDrafterQuickPull();
      });
    }
    if ($('btnLlmSwitch')) {
      $('btnLlmSwitch').addEventListener('click', () => {
        const sel = $('llmModelSelect');
        if (!sel || !sel.value) {
          showToast('No local LLM selected', 'warn');
          return;
        }
        const opt = sel.options[sel.selectedIndex];
        const name = (opt && opt.dataset && opt.dataset.name) || '';
        const unloadOthers = $('llmAutoUnload') ? !!$('llmAutoUnload').checked : true;
        const drafterPath = resolveSelectedDrafterSpec();
        const ctxVal = $('llmCtxSelect') ? parseInt($('llmCtxSelect').value, 10) : 0;
        const aliasRaw = ($('llmAliasInput') && $('llmAliasInput').value.trim()) || '';
        const curName = (state.snap && state.snap.model && state.snap.model.name) || '';
        const curPath = (state.snap && state.snap.model && state.snap.model.path) || '';
        const normP = (p) => String(p || '').replace(/[\\/]+$/, '');
        const switchingDifferentModel = curPath && !(normP(curPath) === normP(sel.value) || normP(curPath).startsWith(normP(sel.value) + '/') || normP(curPath).startsWith(normP(sel.value) + '\\'));
        const modelName = (aliasRaw && (!switchingDifferentModel || aliasRaw !== curName)) ? aliasRaw : '';
        switchActiveModel('llm', sel.value, {
          unloadOthers,
          statusEl: $('llmSwitchStatus'),
          triggerBtn: $('btnLlmSwitch'),
          name,
          drafterPath,
          maxCtx: ctxVal || undefined,
          modelName: modelName || undefined,
        }).catch(() => {});
      });
    }
    if ($('btnLlmAlias')) {
      $('btnLlmAlias').addEventListener('click', async () => {
        const inp = $('llmAliasInput');
        const nextName = (inp && inp.value.trim()) || '';
        if (!nextName) {
          showToast('Enter a served model alias first', 'warn');
          return;
        }
        const btn = $('btnLlmAlias');
        btn.disabled = true;
        try {
          const res = await apiFetch('/api/ui/models/alias', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ model_name: nextName }),
          });
          const data = await res.json();
          if (!res.ok || !data.ok) throw new Error(data.error || ('HTTP ' + res.status));
          showToast('Served LLM alias renamed to ' + data.model_name);
          await loadModels();
          const sres = await apiFetch('/api/ui/snapshot');
          if (sres.ok) applySnapshot(await sres.json());
        } catch (err) {
          showToast(err.message, 'err');
        } finally {
          btn.disabled = false;
        }
      });
    }
    if ($('btnCopyLlmCurl')) {
      $('btnCopyLlmCurl').addEventListener('click', () => {
        const mName = (state.snap && state.snap.model && state.snap.model.name) || 'rad';
        const apiPort = (state.bootstrap && state.bootstrap.api_port) || (state.snap && state.snap.api_port) || 8088;
        const host = window.location.hostname || '127.0.0.1';
        const cmd = 'curl http://' + host + ':' + apiPort + '/v1/chat/completions -H "Content-Type: application/json" -d \'{"model":"' + mName + '","messages":[{"role":"user","content":"Hello"}]}\'';
        if (navigator.clipboard) {
          navigator.clipboard.writeText(cmd);
          showToast('Copied cURL for ' + mName);
        }
      });
    }
    if ($('audioModelSelect')) {
      $('audioModelSelect').addEventListener('change', () => {
        const sel = $('audioModelSelect');
        const opt = sel.options[sel.selectedIndex];
        if (opt && opt.dataset && opt.dataset.name) syncAudioModeForModel(opt.dataset.name, opt.dataset.role);
      });
    }
    const switchSpecs = [
      { btnId: 'btnImgSwitch', selId: 'imgModelSelect', autoId: 'imgAutoUnload', target: 'image', statusId: 'fluxTimingLine' },
      { btnId: 'btnAudioSwitch', selId: 'audioModelSelect', autoId: 'audioAutoUnload', target: 'audio', statusId: 'audioTimingLine' },
      { btnId: 'btnRtSwitch', selId: 'rtModelSelect', autoId: 'rtAutoUnload', target: 'audio', statusId: 'rtOrbSub', refreshRt: true },
      { btnId: 'btnVideoSwitch', selId: 'videoModelSelect', autoId: 'videoAutoUnload', target: 'video', statusId: 'videoTimingLine' },
      { btnId: 'btn3dSwitch', selId: 'mesh3dModelSelect', autoId: 'mesh3dAutoUnload', target: 'mesh3d', statusId: 'mesh3dTimingLine' },
    ];
    switchSpecs.forEach((sp) => {
      const btn = $(sp.btnId);
      if (!btn) return;
      btn.addEventListener('click', () => {
        const sel = $(sp.selId);
        if (!sel || !sel.value) {
          showToast('No local model selected', 'warn');
          return;
        }
        const opt = sel.options[sel.selectedIndex];
        const name = (opt && opt.dataset && opt.dataset.name) || '';
        const unloadOthers = $(sp.autoId) ? !!$(sp.autoId).checked : true;
        switchActiveModel(sp.target, sel.value, {
          unloadOthers,
          statusEl: $(sp.statusId),
          triggerBtn: btn,
          selectEl: sel,
          name,
        }).then(() => {
          if (sp.refreshRt && window._radRtRefreshSession) window._radRtRefreshSession();
        }).catch(() => {});
      });
    });

    const syncDojoFmtUi = () => {
      const fmt = $('dojoFormat') ? $('dojoFormat').value : 'exl3';
      const isExl3 = fmt === 'exl3';
      const hasBits = isExl3 || fmt === 'jangt' || fmt === 'jangh';
      const hasBeam = isExl3 || fmt === 'jangt' || fmt === 'janght3.0' || fmt === 'janght1.4';
      ['dojoCbWrap', 'dojoExpBitsWrap', 'dojoDenseBitsWrap', 'dojoHeadBitsWrap'].forEach((id) => {
        if ($(id)) $(id).classList.toggle('hidden', !isExl3);
      });
      if ($('dojoBitsWrap')) $('dojoBitsWrap').classList.toggle('hidden', !hasBits);
      if ($('dojoBeamWrap')) $('dojoBeamWrap').classList.toggle('hidden', !hasBeam);
    };
    if ($('dojoFormat')) {
      $('dojoFormat').addEventListener('change', syncDojoFmtUi);
      syncDojoFmtUi();
    }
    if ($('btnDojoUseActive')) {
      $('btnDojoUseActive').addEventListener('click', () => {
        const mp = state.snap && state.snap.model && state.snap.model.path;
        if (mp) {
          $('dojoInput').value = mp;
          if ($('dojoInspectPath') && !$('dojoInspectPath').value) $('dojoInspectPath').value = mp;
          showToast('Loaded active model path');
        } else {
          showToast('No active model path available', 'warn');
        }
      });
    }
    if ($('btnDojoInspect')) {
      $('btnDojoInspect').addEventListener('click', async () => {
        const p = ($('dojoInspectPath').value || '').trim();
        if (!p) {
          showToast('Enter a model path to inspect', 'warn');
          return;
        }
        const btn = $('btnDojoInspect');
        btn.disabled = true;
        $('dojoInspectOut').innerHTML = '<div class="empty">Inspecting tensors...</div>';
        try {
          const res = await fetch('/api/ui/weightdojo/inspect', {
            method: 'POST',
            headers: authHeaders({ 'Content-Type': 'application/json' }),
            body: JSON.stringify({ path: p }),
          });
          const data = await res.json();
          if (!res.ok || !data.ok) throw new Error(data.error || ('HTTP ' + res.status));
          const r = data.report || {};
          const cats = Object.entries(r.categories || {}).map(([k, v]) =>
            '<div class="dojo-kv"><span>' + esc(k) + '</span><b>' + esc(v[0]) + ' · ' + esc(fmtBytes(v[1])) + '</b></div>'
          ).join('');
          const dtypes = Object.entries(r.dtype_hist || {}).map(([k, v]) => esc(k) + ': ' + esc(v)).join(' · ');
          const cbs = Object.entries(r.codebooks || {}).map(([k, v]) => esc(k) + ': ' + esc(v)).join(' · ');
          const bpws = Object.entries(r.bpw_hist || {}).map(([k, v]) => esc(k) + ': ' + esc(v)).join(' · ');
          $('dojoInspectOut').innerHTML =
            '<div class="dojo-kgrid">'
            + '<div class="dojo-kv"><span>Container</span><b>' + esc(r.container || '--') + '</b></div>'
            + '<div class="dojo-kv"><span>Arch</span><b>' + esc(r.architecture || '--') + '</b></div>'
            + '<div class="dojo-kv"><span>Tensors</span><b>' + fmtNum(r.total_tensors || 0) + '</b></div>'
            + '<div class="dojo-kv"><span>Total Size</span><b>' + esc(fmtBytes(r.total_bytes || 0)) + '</b></div>'
            + '</div>'
            + (cats ? '<div class="dojo-kgrid">' + cats + '</div>' : '')
            + '<div><span class="c-dim">Dtypes: </span><span class="c-ink">' + (dtypes || '--') + '</span></div>'
            + (r.exl3_matrices > 0
              ? ('<div><span class="c-dim">EXL3 Matrices: </span><span class="c-mint">' + fmtNum(r.exl3_matrices) + '</span> · <span class="c-dim">Codebooks: </span>' + (cbs || '--') + ' · <span class="c-dim">Exact BPW: </span><span class="c-ink">' + (bpws || '--') + '</span></div>')
              : '');
          showToast('Inspection complete');
        } catch (err) {
          $('dojoInspectOut').innerHTML = '<div class="empty c-rose">Error: ' + esc(err.message) + '</div>';
          showToast('Inspect failed: ' + err.message, 'err');
        } finally {
          btn.disabled = false;
        }
      });
    }
    if ($('dojoConvertForm')) {
      $('dojoConvertForm').addEventListener('submit', async (ev) => {
        ev.preventDefault();
        const input = ($('dojoInput').value || '').trim();
        const output = ($('dojoOutput').value || '').trim();
        if (!input || !output) {
          showToast('Source and output paths are required', 'warn');
          return;
        }
        const body = {
          input,
          output,
          format: $('dojoFormat').value,
          codebook: $('dojoCodebook').value,
          bits: parseFloat($('dojoBits').value) || 4.0,
          beam: parseInt($('dojoBeam').value, 10) || 64,
          adaptive_eb: $('dojoAdaptiveEb').checked,
          only_overlay: $('dojoOnlyOverlay').checked,
          threads: parseInt($('dojoThreads').value, 10) || 16,
        };
        const eb = parseFloat($('dojoExpertBits').value);
        if (!isNaN(eb)) body.expert_bits = eb;
        const db = parseFloat($('dojoDenseBits').value);
        if (!isNaN(db)) body.dense_bits = db;
        const hb = parseFloat($('dojoHeadBits').value);
        if (!isNaN(hb)) body.head_bits = hb;
        const ov = ($('dojoOverlay').value || '').trim();
        if (ov) body.overlay_path = ov;
        try {
          const res = await fetch('/api/ui/weightdojo/convert', {
            method: 'POST',
            headers: authHeaders({ 'Content-Type': 'application/json' }),
            body: JSON.stringify(body),
          });
          const data = await res.json();
          if (!res.ok || !data.ok) throw new Error(data.error || ('HTTP ' + res.status));
          showToast('Started WeightDojo job ' + (data.job && data.job.id ? data.job.id : ''));
          refreshDojoJobs();
        } catch (err) {
          showToast('WeightDojo error: ' + err.message, 'err');
        }
      });
    }
    if ($('dojoVerifyForm')) {
      $('dojoVerifyForm').addEventListener('submit', async (ev) => {
        ev.preventDefault();
        const ref_path = ($('dojoRefPath').value || '').trim();
        const quant_path = ($('dojoQuantPath').value || '').trim();
        if (!ref_path || !quant_path) {
          showToast('Reference and quantized model paths are required', 'warn');
          return;
        }
        try {
          const res = await fetch('/api/ui/weightdojo/verify', {
            method: 'POST',
            headers: authHeaders({ 'Content-Type': 'application/json' }),
            body: JSON.stringify({
              ref_path,
              quant_path,
              max_tensors: parseInt($('dojoMaxTensors').value, 10) || 0,
            }),
          });
          const data = await res.json();
          if (!res.ok || !data.ok) throw new Error(data.error || ('HTTP ' + res.status));
          showToast('Started verify job ' + (data.job && data.job.id ? data.job.id : ''));
          refreshDojoJobs();
        } catch (err) {
          showToast('Verify error: ' + err.message, 'err');
        }
      });
    }
    if ($('btnRefreshDojo')) {
      $('btnRefreshDojo').addEventListener('click', refreshDojoJobs);
    }

    if ($('btnTrainUseActive')) {
      $('btnTrainUseActive').addEventListener('click', () => {
        const mp = state.snap && state.snap.model && state.snap.model.path;
        if (mp) {
          $('trainModel').value = mp;
          showToast('Loaded active model path');
        } else {
          showToast('No active model path available', 'warn');
        }
      });
    }
    if ($('trainLoraForm')) {
      $('trainLoraForm').addEventListener('submit', async (ev) => {
        ev.preventDefault();
        const model = ($('trainModel').value || '').trim();
        const output = ($('trainOutput').value || '').trim();
        const dataset_path = ($('trainDataset').value || '').trim();
        const inline_jsonl = ($('trainInlineJsonl').value || '').trim();
        if (!model || !output || (!dataset_path && !inline_jsonl)) {
          showToast('Model, output, and dataset path or inline JSONL are required', 'warn');
          return;
        }
        const body = {
          model,
          output,
          rank: parseInt($('trainRank').value, 10) || 16,
          alpha: parseFloat($('trainAlpha').value) || 32.0,
          epochs: parseInt($('trainEpochs').value, 10) || 12,
          lr: parseFloat($('trainLr').value) || 0.0025,
          max_seq_len: parseInt($('trainMaxSeq').value, 10) || 512,
          ctx: parseInt($('trainCtx').value, 10) || 4096,
        };
        const tok = ($('trainTokenizer').value || '').trim();
        if (tok) body.tokenizer = tok;
        if (dataset_path) body.dataset_path = dataset_path;
        if (inline_jsonl) body.inline_jsonl = inline_jsonl;
        try {
          const res = await fetch('/api/ui/train/lora', {
            method: 'POST',
            headers: authHeaders({ 'Content-Type': 'application/json' }),
            body: JSON.stringify(body),
          });
          const data = await res.json();
          if (!res.ok || !data.ok) throw new Error(data.error || ('HTTP ' + res.status));
          showToast('Started LoRA training job ' + (data.job && data.job.id ? data.job.id : ''));
          refreshTrainJobs();
        } catch (err) {
          showToast('LoRA training error: ' + err.message, 'err');
        }
      });
    }
    if ($('trainDistillForm')) {
      $('trainDistillForm').addEventListener('submit', async (ev) => {
        ev.preventDefault();
        const endpoint = ($('distillEndpoint').value || '').trim();
        const model = ($('distillModel').value || '').trim();
        const output = ($('distillOutput').value || '').trim();
        if (!endpoint || !model || !output) {
          showToast('Endpoint, model, and output path are required', 'warn');
          return;
        }
        const body = {
          endpoint,
          model,
          output,
          concurrency: parseInt($('distillConc').value, 10) || 4,
          max_tokens: parseInt($('distillMaxTok').value, 10) || 512,
          temperature: parseFloat($('distillTemp').value) || 0.0,
          limit: parseInt($('distillLimit').value, 10) || 0,
        };
        const ak = ($('distillKey').value || '').trim();
        if (ak) body.api_key = ak;
        const ip = ($('distillPrompts').value || '').trim();
        if (ip) body.inline_prompts = ip;
        try {
          const res = await fetch('/api/ui/train/distill', {
            method: 'POST',
            headers: authHeaders({ 'Content-Type': 'application/json' }),
            body: JSON.stringify(body),
          });
          const data = await res.json();
          if (!res.ok || !data.ok) throw new Error(data.error || ('HTTP ' + res.status));
          showToast('Started distillation job ' + (data.job && data.job.id ? data.job.id : ''));
          refreshTrainJobs();
        } catch (err) {
          showToast('Distillation error: ' + err.message, 'err');
        }
      });
    }
    if ($('fluxSize') && $('fluxCustomSizeWrap')) {
      $('fluxSize').addEventListener('change', () => {
        $('fluxCustomSizeWrap').classList.toggle('hidden', $('fluxSize').value !== 'custom');
      });
    }
    initRealtimeVoice();
    initDecisionsStudio();
    initConsoleUpgrades();
    initBenchmarkSuite();
    if ($('btnRefreshTrain')) {
      $('btnRefreshTrain').addEventListener('click', refreshTrainJobs);
    }
  }

  function applyTheme(next) {
    state.theme = next === 'light' ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', state.theme);
    localStorage.setItem('rad_ui_theme', state.theme);
    if ($('btnToggleTheme')) {
      $('btnToggleTheme').textContent = state.theme === 'light' ? 'Dark' : 'Light';
    }
    if (state.snap) drawAllCharts(state.snap);
  }

  function applyHudState() {
    if ($('hudStrip')) $('hudStrip').classList.toggle('collapsed', !!state.hudCollapsed);
    if ($('btnToggleHud')) $('btnToggleHud').classList.toggle('active', !state.hudCollapsed);
  }

  function applyChatLayoutState() {
    if ($('chatStageSplit')) $('chatStageSplit').classList.toggle('rail-hidden', !state.chatRailOpen);
    if ($('btnToggleChatRail')) $('btnToggleChatRail').classList.toggle('active', !!state.chatRailOpen);
    if ($('studioSplit')) $('studioSplit').classList.toggle('chat-focused', !!state.chatFocus);
    if ($('btnChatFocus')) $('btnChatFocus').classList.toggle('active', !!state.chatFocus);
    if (state.snap) drawAllCharts(state.snap);
  }

  function initConsoleUpgrades() {
    applyTheme(state.theme);
    applyHudState();
    applyChatLayoutState();

    if ($('btnToggleTheme')) {
      $('btnToggleTheme').addEventListener('click', () => {
        applyTheme(state.theme === 'light' ? 'dark' : 'light');
      });
    }
    if ($('btnToggleHud')) {
      $('btnToggleHud').addEventListener('click', () => {
        state.hudCollapsed = !state.hudCollapsed;
        localStorage.setItem('rad_ui_hud_collapsed', state.hudCollapsed ? '1' : '0');
        applyHudState();
      });
    }
    if ($('btnToggleChatRail')) {
      $('btnToggleChatRail').addEventListener('click', () => {
        state.chatRailOpen = !state.chatRailOpen;
        localStorage.setItem('rad_ui_chat_rail', state.chatRailOpen ? '1' : '0');
        applyChatLayoutState();
      });
    }
    if ($('btnChatFocus')) {
      $('btnChatFocus').addEventListener('click', () => {
        state.chatFocus = !state.chatFocus;
        applyChatLayoutState();
      });
    }
    if ($('btnHwOpenBench')) {
      $('btnHwOpenBench').addEventListener('click', () => {
        const bTab = document.querySelector('#tabBar .tab[data-tab="bench"]');
        if (bTab) bTab.click();
      });
    }

    if ($('reqFilterPills')) {
      $('reqFilterPills').addEventListener('click', (e) => {
        const btn = e.target.closest('.f-btn');
        if (!btn) return;
        state.reqFilterKind = btn.dataset.rkind || 'all';
        document.querySelectorAll('#reqFilterPills .f-btn').forEach((b) => b.classList.toggle('active', b === btn));
        if (state.snap) renderRequests(state.snap);
      });
    }
    if ($('reqSearch')) {
      $('reqSearch').addEventListener('input', (e) => {
        state.reqQuery = e.target.value;
        if (state.snap) renderRequests(state.snap);
      });
    }
    if ($('reqTbody')) {
      $('reqTbody').addEventListener('click', (e) => {
        const tr = e.target.closest('tr[data-req-id]');
        if (tr) openRequestDrawer(tr.dataset.reqId);
      });
    }
    if ($('btnOpenTrace')) {
      $('btnOpenTrace').addEventListener('click', () => openRequestDrawer(null));
    }
    if ($('btnOpenReqDrawer')) {
      $('btnOpenReqDrawer').addEventListener('click', () => openRequestDrawer(null));
    }
    if ($('btnCloseTrace')) {
      $('btnCloseTrace').addEventListener('click', () => {
        if ($('reqInspectorDrawer')) $('reqInspectorDrawer').classList.add('hidden');
      });
    }
    if ($('reqInspectorDrawer')) {
      $('reqInspectorDrawer').addEventListener('click', (e) => {
        if (e.target === $('reqInspectorDrawer')) $('reqInspectorDrawer').classList.add('hidden');
      });
    }
    if ($('drawerReqList')) {
      $('drawerReqList').addEventListener('click', (e) => {
        const item = e.target.closest('.dr-item[data-req-id]');
        if (!item) return;
        state.selectedReqId = item.dataset.reqId;
        if (state.snap) renderRequestDrawer(state.snap);
      });
    }

    const openSnippets = () => {
      renderSnippetsModal();
      if ($('snippetsModal')) $('snippetsModal').classList.remove('hidden');
    };
    if ($('btnOpenSnippets')) $('btnOpenSnippets').addEventListener('click', openSnippets);
    if ($('btnSettingsOpenSnippets')) $('btnSettingsOpenSnippets').addEventListener('click', openSnippets);
    if ($('btnCloseSnippets')) {
      $('btnCloseSnippets').addEventListener('click', () => {
        if ($('snippetsModal')) $('snippetsModal').classList.add('hidden');
      });
    }
    if ($('snippetsModal')) {
      $('snippetsModal').addEventListener('click', (e) => {
        if (e.target === $('snippetsModal')) $('snippetsModal').classList.add('hidden');
      });
    }
    if ($('snipClientTabs')) {
      $('snipClientTabs').addEventListener('click', (e) => {
        const btn = e.target.closest('.f-btn');
        if (!btn) return;
        state.snipClientTab = btn.dataset.sclient || 'openai';
        document.querySelectorAll('#snipClientTabs .f-btn').forEach((b) => b.classList.toggle('active', b === btn));
        renderSnippetsModal();
      });
    }
    if ($('snipModalBody')) {
      $('snipModalBody').addEventListener('click', (e) => {
        const btn = e.target.closest('.snip-modal-copy');
        if (!btn) return;
        const pre = $('snipModalCode' + btn.dataset.sidx);
        if (pre && navigator.clipboard) {
          navigator.clipboard.writeText(pre.textContent);
          const prev = btn.textContent;
          btn.textContent = 'Copied';
          showToast('Snippet copied to clipboard');
          setTimeout(() => { btn.textContent = prev; }, 1200);
        }
      });
    }
    window.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') {
        if ($('reqInspectorDrawer')) $('reqInspectorDrawer').classList.add('hidden');
        if ($('snippetsModal')) $('snippetsModal').classList.add('hidden');
      }
    });
  }

  function initBenchmarkSuite() {
    if (!$('btnBenchFull')) return;

    function currentPowerW() {
      const gpus = (state.snap && state.snap.hardware && state.snap.hardware.gpus) || [];
      return gpus.reduce((a, g) => a + (g.power_w || 0), 0);
    }

    function currentSpecEmit() {
      const cnt = (state.snap && state.snap.counters) || {};
      const sum = (state.snap && state.snap.summary) || {};
      return sum.live_spec_emit || cnt.spec_avg_emit || 0;
    }

    function buildSyntheticPrefix(approxTokens, salt) {
      const sentence = 'RAD inference telemetry benchmark segment #' + salt + ': evaluating continuous batching, prefix KV cache reuse, speculative decoding, and paged attention throughput across high-bandwidth accelerators. ';
      const targetChars = Math.max(1200, Math.round(approxTokens * 4));
      let out = 'Reference corpus ID ' + salt + ':\n';
      let i = 0;
      while (out.length < targetChars) {
        out += '[' + i + '] ' + sentence + '\n';
        i++;
      }
      return out;
    }

    async function runStreamProbe(messages, maxTokens, signal) {
      const model = (state.snap && state.snap.model && state.snap.model.name) || 'rad';
      const t0 = performance.now();
      let firstAt = 0;
      let chunks = 0;
      let usage = null;
      let peakPwr = currentPowerW();
      const res = await apiFetch('/v1/chat/completions', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        signal,
        body: JSON.stringify({
          model,
          messages,
          stream: true,
          stream_options: { include_usage: true },
          temperature: 0.0,
          max_tokens: maxTokens,
          chat_template_kwargs: { enable_thinking: false },
        }),
      });
      if (!res.ok) throw new Error((await res.text()) || ('HTTP ' + res.status));
      const reader = res.body.getReader();
      const dec = new TextDecoder();
      let buf = '';
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        const p = currentPowerW();
        if (p > peakPwr) peakPwr = p;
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
            const d = obj.choices && obj.choices[0] && obj.choices[0].delta;
            if (d && (d.content || d.reasoning_content)) {
              if (!firstAt) firstAt = performance.now();
              chunks += 1;
            }
          } catch (_) {}
        }
      }
      const endAt = performance.now();
      const totalMs = Math.max(1, endAt - t0);
      const ttftMs = firstAt ? (firstAt - t0) : totalMs;
      const genMs = Math.max(1, endAt - (firstAt || t0));
      const outTok = (usage && usage.completion_tokens) || chunks;
      const promptTok = (usage && usage.prompt_tokens) || 0;
      const cachedTok = (usage && usage.prompt_tokens_details && usage.prompt_tokens_details.cached_tokens) || 0;
      const decodeTps = outTok / (genMs / 1000);
      const itlMs = outTok > 1 ? (genMs / (outTok - 1)) : 0;
      const prefillTps = promptTok > 0 && ttftMs > 0.5 ? (promptTok / (ttftMs / 1000)) : 0;
      return {
        model,
        ttftMs,
        itlMs,
        decodeTps,
        prefillTps,
        totalMs,
        outTok,
        promptTok,
        cachedTok,
        peakPwr,
        specEmit: currentSpecEmit(),
      };
    }

    function setBenchUiBusy(busy, statusTxt, pct) {
      state.benchBusy = busy;
      ['btnBenchFull', 'btnBenchSolo', 'btnBenchPrefix', 'btnBenchConc'].forEach((id) => {
        if ($(id)) $(id).disabled = busy;
      });
      if ($('btnBenchStop')) $('btnBenchStop').classList.toggle('hidden', !busy);
      if (statusTxt != null && $('benchStatus')) $('benchStatus').textContent = statusTxt;
      if (typeof pct === 'number' && $('benchProgressBar')) $('benchProgressBar').style.width = Math.min(100, Math.max(0, pct)) + '%';
    }

    function renderBenchHistory() {
      const tb = $('benchHistTbody');
      if (!tb) return;
      if (!state.benchHistory.length) {
        tb.innerHTML = '<tr><td colspan="9" class="empty">No benchmark runs yet in this session.</td></tr>';
        return;
      }
      tb.innerHTML = state.benchHistory.map((h) =>
        '<tr>'
        + '<td class="c-dim">' + esc(h.time) + '</td>'
        + '<td class="c-ink">' + esc(h.probe) + '</td>'
        + '<td>' + esc(h.model) + '</td>'
        + '<td class="num">' + esc(String(h.streams)) + '</td>'
        + '<td class="num">' + esc(fmtMs(h.ttftMs)) + '</td>'
        + '<td class="num">' + (h.itlMs > 0 ? (h.itlMs.toFixed(1) + 'ms') : '--') + '</td>'
        + '<td class="num c-mint">' + h.decodeTps.toFixed(1) + ' t/s</td>'
        + '<td class="num c-slate">' + esc(h.gainTxt) + '</td>'
        + '<td class="num">' + (h.powerW > 0 ? (Math.round(h.powerW) + 'W') : '--') + '</td>'
        + '</tr>'
      ).join('');
    }

    function updatePowerAndSpecCards(tps, powerW, specEmit) {
      const mode = ((state.snap && state.snap.model && state.snap.model.spec_mode) || 'spec').toUpperCase();
      if ($('bsSpecGain')) $('bsSpecGain').textContent = specEmit > 0 ? (specEmit.toFixed(2) + 'x') : '--';
      if ($('bsSpecSub')) $('bsSpecSub').textContent = specEmit > 0 ? (mode + ' avg tok/step') : (mode + ' inactive');
      if ($('bsPowerEff')) {
        $('bsPowerEff').textContent = powerW > 0 ? (Math.round(powerW) + ' W') : '--';
      }
      if ($('bsPowerSub')) {
        $('bsPowerSub').textContent = powerW > 0 && tps > 0 ? ((tps / powerW).toFixed(2) + ' tok/s/W') : 'telemetry unavailable';
      }
    }

    async function runSolo(signal, pctBase, pctSpan) {
      const maxTok = Math.max(32, Math.min(1024, parseInt($('benchMaxTok').value, 10) || 128));
      setBenchUiBusy(true, 'Running Solo Decode probe (' + maxTok + ' tok)...', pctBase);
      const r = await runStreamProbe([{ role: 'user', content: 'Write a concise technical overview of modern transformer KV cache quantization and speculative decoding.' }], maxTok, signal);
      state.benchScore.solo = r;
      if ($('bsSoloDec')) $('bsSoloDec').textContent = r.decodeTps.toFixed(1) + ' t/s';
      if ($('bsSoloSub')) $('bsSoloSub').textContent = r.outTok + ' tok in ' + fmtMs(r.totalMs);
      if ($('bsSoloTtft')) $('bsSoloTtft').textContent = fmtMs(r.ttftMs);
      if ($('bsSoloItl')) $('bsSoloItl').textContent = 'ITL ' + (r.itlMs > 0 ? (r.itlMs.toFixed(1) + ' ms/tok') : '--');
      updatePowerAndSpecCards(r.decodeTps, r.peakPwr, r.specEmit);
      state.benchHistory.unshift({
        time: new Date().toTimeString().slice(0, 8),
        probe: 'Solo Decode',
        model: r.model,
        streams: 1,
        ttftMs: r.ttftMs,
        itlMs: r.itlMs,
        decodeTps: r.decodeTps,
        gainTxt: r.prefillTps > 0 ? (Math.round(r.prefillTps).toLocaleString() + ' pp') : '--',
        powerW: r.peakPwr,
      });
      renderBenchHistory();
      setBenchUiBusy(true, 'Solo Decode complete: ' + r.decodeTps.toFixed(1) + ' tok/s', pctBase + pctSpan);
    }

    async function runPrefix(signal, pctBase, pctSpan) {
      const prefixTok = parseInt($('benchPrefixTok').value, 10) || 1536;
      const salt = String(Date.now()).slice(-6);
      const corpus = buildSyntheticPrefix(prefixTok, salt);
      setBenchUiBusy(true, 'Running Cold Prefix pass (~' + prefixTok + ' tok)...', pctBase);
      const cold = await runStreamProbe([
        { role: 'system', content: corpus },
        { role: 'user', content: 'State the reference corpus ID and summarize its focus in one sentence.' },
      ], 48, signal);
      setBenchUiBusy(true, 'Running Warm Prefix pass (cache hit check)...', pctBase + pctSpan * 0.5);
      const warm = await runStreamProbe([
        { role: 'system', content: corpus },
        { role: 'user', content: 'List two key hardware metrics mentioned in the reference corpus.' },
      ], 48, signal);
      const speedup = warm.ttftMs > 0.5 ? (cold.ttftMs / warm.ttftMs) : 1.0;
      const cachedPct = warm.promptTok > 0 ? Math.round((warm.cachedTok * 100) / warm.promptTok) : 0;
      state.benchScore.prefix = { cold, warm, speedup, cachedPct };
      if ($('bsPrefixGain')) $('bsPrefixGain').textContent = speedup.toFixed(2) + 'x';
      if ($('bsPrefixSub')) $('bsPrefixSub').textContent = fmtMs(cold.ttftMs) + ' -> ' + fmtMs(warm.ttftMs) + (cachedPct > 0 ? (' · ' + cachedPct + '% hit') : '');
      updatePowerAndSpecCards(warm.decodeTps, Math.max(cold.peakPwr, warm.peakPwr), warm.specEmit);
      state.benchHistory.unshift({
        time: new Date().toTimeString().slice(0, 8),
        probe: 'Prefix Cold->Warm',
        model: warm.model,
        streams: 1,
        ttftMs: warm.ttftMs,
        itlMs: warm.itlMs,
        decodeTps: warm.decodeTps,
        gainTxt: speedup.toFixed(2) + 'x (' + fmtMs(cold.ttftMs) + '->' + fmtMs(warm.ttftMs) + ')',
        powerW: Math.max(cold.peakPwr, warm.peakPwr),
      });
      renderBenchHistory();
      setBenchUiBusy(true, 'Prefix speedup: ' + speedup.toFixed(2) + 'x (' + fmtMs(cold.ttftMs) + ' -> ' + fmtMs(warm.ttftMs) + ')', pctBase + pctSpan);
    }

    async function runConc(signal, pctBase, pctSpan) {
      const n = Math.max(2, Math.min(8, parseInt($('benchConcN').value, 10) || 4));
      const maxTok = Math.max(32, Math.min(512, parseInt($('benchMaxTok').value, 10) || 128));
      setBenchUiBusy(true, 'Running ' + n + 'x Concurrent Streams probe...', pctBase);
      const tStart = performance.now();
      const jobs = [];
      for (let i = 0; i < n; i++) {
        jobs.push(runStreamProbe([
          { role: 'user', content: 'Stream #' + (i + 1) + ': Briefly explain how memory bandwidth affects LLM token generation latency.' },
        ], maxTok, signal));
      }
      const results = await Promise.all(jobs);
      const wallS = Math.max(0.01, (performance.now() - tStart) / 1000);
      const totOut = results.reduce((a, r) => a + (r.outTok || 0), 0);
      const aggTps = totOut / wallS;
      const avgPerStream = results.reduce((a, r) => a + r.decodeTps, 0) / results.length;
      const avgTtft = results.reduce((a, r) => a + r.ttftMs, 0) / results.length;
      const avgItl = results.reduce((a, r) => a + r.itlMs, 0) / results.length;
      const peakPwr = results.reduce((m, r) => Math.max(m, r.peakPwr || 0), 0);
      const specEmit = results[results.length - 1].specEmit || currentSpecEmit();
      state.benchScore.conc = { n, aggTps, avgPerStream, avgTtft, avgItl, peakPwr };
      if ($('bsConcAgg')) $('bsConcAgg').textContent = aggTps.toFixed(1) + ' t/s';
      if ($('bsConcSub')) $('bsConcSub').textContent = n + 'x · ' + avgPerStream.toFixed(1) + ' t/s/stream · ' + fmtMs(avgTtft) + ' TTFT';
      updatePowerAndSpecCards(aggTps, peakPwr, specEmit);
      state.benchHistory.unshift({
        time: new Date().toTimeString().slice(0, 8),
        probe: 'Concurrency ' + n + 'x',
        model: results[0].model,
        streams: n,
        ttftMs: avgTtft,
        itlMs: avgItl,
        decodeTps: aggTps,
        gainTxt: avgPerStream.toFixed(1) + ' t/s/ea',
        powerW: peakPwr,
      });
      renderBenchHistory();
      setBenchUiBusy(true, n + 'x Concurrency: ' + aggTps.toFixed(1) + ' agg tok/s', pctBase + pctSpan);
    }

    async function launchBench(kind) {
      if (state.benchBusy) return;
      state.benchAbort = new AbortController();
      const sig = state.benchAbort.signal;
      const t0 = performance.now();
      try {
        if (kind === 'solo') await runSolo(sig, 10, 90);
        else if (kind === 'prefix') await runPrefix(sig, 10, 90);
        else if (kind === 'conc') await runConc(sig, 10, 90);
        else {
          await runSolo(sig, 5, 30);
          await runPrefix(sig, 35, 35);
          await runConc(sig, 70, 30);
        }
        const dt = ((performance.now() - t0) / 1000).toFixed(1);
        if ($('benchClock')) $('benchClock').textContent = 'Completed in ' + dt + 's';
        setBenchUiBusy(false, 'Benchmark finished in ' + dt + 's.', 100);
        showToast('Benchmark complete (' + dt + 's)');
      } catch (err) {
        if (err && err.name === 'AbortError') {
          setBenchUiBusy(false, 'Benchmark aborted by user.', 0);
          showToast('Benchmark stopped', 'warn');
        } else {
          setBenchUiBusy(false, 'Benchmark error: ' + err.message, 0);
          showToast('Benchmark error: ' + err.message, 'err');
        }
      } finally {
        state.benchAbort = null;
      }
    }

    $('btnBenchFull').addEventListener('click', () => launchBench('full'));
    $('btnBenchSolo').addEventListener('click', () => launchBench('solo'));
    $('btnBenchPrefix').addEventListener('click', () => launchBench('prefix'));
    $('btnBenchConc').addEventListener('click', () => launchBench('conc'));
    $('btnBenchStop').addEventListener('click', () => {
      if (state.benchAbort) state.benchAbort.abort();
    });
    if ($('btnBenchClear')) {
      $('btnBenchClear').addEventListener('click', () => {
        state.benchHistory = [];
        renderBenchHistory();
        showToast('Benchmark history cleared');
      });
    }
    if ($('btnBenchCopyMd')) {
      $('btnBenchCopyMd').addEventListener('click', () => {
        if (!state.benchHistory.length) {
          showToast('Run a benchmark first', 'warn');
          return;
        }
        const rows = [
          '| Time | Probe | Model | Streams | TTFT | ITL | Decode | Prefill / Gain | Power |',
          '|---|---|---|---|---|---|---|---|---|',
        ].concat(state.benchHistory.map((h) =>
          '| ' + h.time + ' | ' + h.probe + ' | ' + h.model + ' | ' + h.streams + ' | ' + fmtMs(h.ttftMs) + ' | ' + (h.itlMs > 0 ? (h.itlMs.toFixed(1) + 'ms') : '--') + ' | ' + h.decodeTps.toFixed(1) + ' t/s | ' + h.gainTxt + ' | ' + (h.powerW > 0 ? (Math.round(h.powerW) + 'W') : '--') + ' |'
        ));
        if (navigator.clipboard) {
          navigator.clipboard.writeText(rows.join('\n'));
          showToast('Copied Markdown scorecard');
        }
      });
    }
  }

  function initRealtimeVoice() {
    const canvas = $('rtOrbCanvas');
    if (!canvas) return;
    const rt = {
      ws: null,
      connected: false,
      micActive: false,
      pttDown: false,
      muted: false,
      mode: 'standby',
      inLevel: 0,
      outLevel: 0,
      smoothIn: 0,
      smoothOut: 0,
      phase: 0,
      waveHist: new Float32Array(96),
      audioCtx: null,
      micStream: null,
      micProc: null,
      playNextTime: 0,
      activeSources: [],
      curAiMsgEl: null,
      curAiText: '',
      interimUserEl: null,
      gotAudioForResp: false,
      ttsAvailable: false,
      nativeDuplex: false,
      assistantBusy: false,
      echoCooldownUntil: 0,
      stt: null,
      sttRunning: false,
      lastSubmittedTranscript: '',
      lastSubmittedAt: 0,
      lastAssistantSpoken: '',
      lastAssistantAt: 0,
      sttResumeTimer: null,
      sttPausedForOutput: false,
      bargeFrames: 0,
    };

    function isEchoSafe() {
      return !$('rtEchoSafeToggle') || $('rtEchoSafeToggle').checked;
    }

    function isAssistantOutputActive() {
      const synthSpeaking = ('speechSynthesis' in window) && window.speechSynthesis.speaking;
      return rt.assistantBusy || rt.activeSources.length > 0 || synthSpeaking || performance.now() < rt.echoCooldownUntil;
    }

    function bumpEchoCooldown(ms) {
      rt.echoCooldownUntil = Math.max(rt.echoCooldownUntil, performance.now() + (ms || 750));
    }

    function normalizeForEcho(s) {
      return String(s || '').toLowerCase().replace(/[^a-z0-9\s]/g, ' ').replace(/\s+/g, ' ').trim();
    }

    function isLikelySelfEcho(candidate) {
      const cand = normalizeForEcho(candidate);
      if (!cand) return true;
      const now = performance.now();
      const recent = rt.lastAssistantSpoken && (now - rt.lastAssistantAt) < 12000;
      const cur = rt.curAiText ? normalizeForEcho(rt.curAiText) : '';
      const ref = normalizeForEcho((rt.lastAssistantSpoken || '') + ' ' + cur);
      if (!recent && !cur) return false;
      if (!ref) return false;
      if (cand.length >= 5 && ref.includes(cand)) return true;
      const cWords = cand.split(' ').filter((w) => w.length >= 2);
      if (!cWords.length) return false;
      const rSet = new Set(ref.split(' ').filter((w) => w.length >= 2));
      let hits = 0;
      for (const w of cWords) {
        if (rSet.has(w)) hits++;
      }
      return (hits / cWords.length) >= 0.48;
    }

    function pauseSttForOutput() {
      if (!isEchoSafe()) return;
      rt.sttPausedForOutput = true;
      if (rt.sttResumeTimer) {
        clearTimeout(rt.sttResumeTimer);
        rt.sttResumeTimer = null;
      }
      if (rt.stt) {
        const old = rt.stt;
        rt.stt = null;
        rt.sttRunning = false;
        clearInterimUser();
        try { old.onend = null; old.onresult = null; old.abort(); } catch (_) {}
      }
    }

    function scheduleSttResume(delayMs) {
      if (rt.sttResumeTimer) {
        clearTimeout(rt.sttResumeTimer);
        rt.sttResumeTimer = null;
      }
      if (!rt.micActive || !rt.connected) {
        rt.sttPausedForOutput = false;
        return;
      }
      const wait = Math.max(250, delayMs || 750);
      bumpEchoCooldown(wait);
      rt.sttResumeTimer = setTimeout(() => {
        rt.sttResumeTimer = null;
        if (!rt.micActive || !rt.connected) return;
        if (rt.activeSources.length > 0 || rt.assistantBusy || ('speechSynthesis' in window && window.speechSynthesis.speaking)) {
          return;
        }
        rt.sttPausedForOutput = false;
        startBrowserStt();
        if (rt.mode !== 'speaking' && rt.mode !== 'thinking') {
          setRtMode('listening', 'Listening live · speak naturally');
        }
      }, wait);
    }

    function triggerBargeIn(reason) {
      stopPlayback();
      if ('speechSynthesis' in window) window.speechSynthesis.cancel();
      rt.assistantBusy = false;
      rt.echoCooldownUntil = 0;
      rt.sttPausedForOutput = false;
      rt.bargeFrames = 0;
      if (rt.sttResumeTimer) {
        clearTimeout(rt.sttResumeTimer);
        rt.sttResumeTimer = null;
      }
      sendWs({ type: 'response.cancel' });
      if (rt.micActive && rt.connected && !rt.sttRunning) {
        startBrowserStt();
      }
      setRtMode(rt.micActive ? 'listening' : 'standby', reason || 'Interrupted · listening...');
    }

    function clearInterimUser() {
      if (rt.interimUserEl && rt.interimUserEl.parentElement) {
        rt.interimUserEl.parentElement.remove();
      }
      rt.interimUserEl = null;
    }

    function updateInterimUser(text) {
      if (!text) return;
      if (!rt.interimUserEl) {
        rt.interimUserEl = appendTranscript('user', text + ' ...');
      } else {
        rt.interimUserEl.textContent = text + ' ...';
        if ($('rtTranscript')) $('rtTranscript').scrollTop = $('rtTranscript').scrollHeight;
      }
    }

    function submitSpokenUserTurn(transcript) {
      const clean = String(transcript || '').trim();
      if (!clean || !rt.connected) return;
      if (isLikelySelfEcho(clean)) {
        clearInterimUser();
        setRtMode(rt.micActive ? 'listening' : 'standby', 'Echo suppressed · listening...');
        return;
      }
      const now = performance.now();
      if (clean.toLowerCase() === rt.lastSubmittedTranscript.toLowerCase() && (now - rt.lastSubmittedAt) < 2000) {
        return;
      }
      rt.lastSubmittedTranscript = clean;
      rt.lastSubmittedAt = now;
      clearInterimUser();
      if (rt.activeSources.length > 0 || ('speechSynthesis' in window && window.speechSynthesis.speaking)) {
        stopPlayback();
        if ('speechSynthesis' in window) window.speechSynthesis.cancel();
        sendWs({ type: 'response.cancel' });
      }
      pauseSttForOutput();
      appendTranscript('user', clean);
      rt.assistantBusy = true;
      setRtMode('thinking', 'Thinking & synthesizing reply...');
      sendWs({
        type: 'conversation.item.create',
        item: { type: 'message', role: 'user', content: [{ type: 'input_text', text: clean }] },
      });
      sendWs({ type: 'response.create' });
    }

    function stopBrowserStt() {
      rt.sttRunning = false;
      rt.sttPausedForOutput = false;
      if (rt.sttResumeTimer) {
        clearTimeout(rt.sttResumeTimer);
        rt.sttResumeTimer = null;
      }
      clearInterimUser();
      if (rt.stt) {
        const old = rt.stt;
        rt.stt = null;
        try { old.onend = null; old.onresult = null; old.abort(); } catch (_) {}
      }
    }

    function startBrowserStt() {
      const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
      if (!SR || !rt.micActive || !rt.connected || rt.sttPausedForOutput) return false;
      if (rt.stt && rt.sttRunning) return true;
      try {
        const rec = new SR();
        rec.continuous = true;
        rec.interimResults = true;
        rec.lang = 'en-US';
        rec.onresult = (ev) => {
          if (!rt.micActive || !rt.connected) return;
          if (isEchoSafe() && (rt.sttPausedForOutput || isAssistantOutputActive())) {
            return;
          }
          let interim = '';
          let finalTxt = '';
          for (let i = ev.resultIndex; i < ev.results.length; i++) {
            const res = ev.results[i];
            const t = (res[0] && res[0].transcript) || '';
            if (res.isFinal) finalTxt += ' ' + t;
            else interim += ' ' + t;
          }
          if (interim.trim()) {
            if (!isEchoSafe() && isAssistantOutputActive() && interim.trim().length >= 3 && !isLikelySelfEcho(interim.trim())) {
              triggerBargeIn('Hearing: ' + interim.trim().slice(0, 48));
            }
            if (!isLikelySelfEcho(interim.trim())) {
              updateInterimUser(interim.trim());
              setRtMode('listening', 'Hearing: ' + interim.trim().slice(0, 48));
            }
          }
          if (finalTxt.trim()) {
            submitSpokenUserTurn(finalTxt.trim());
          }
        };
        rec.onerror = (e) => {
          if (e && (e.error === 'not-allowed' || e.error === 'service-not-allowed')) {
            rt.sttRunning = false;
            showToast('Speech recognition blocked by browser: ' + e.error, 'warn');
          }
        };
        rec.onend = () => {
          rt.sttRunning = false;
          if (rt.micActive && rt.connected && !rt.sttPausedForOutput) {
            setTimeout(() => {
              if (rt.micActive && rt.connected && !rt.sttRunning && !rt.sttPausedForOutput) {
                startBrowserStt();
              }
            }, 250);
          }
        };
        rt.stt = rec;
        rt.sttRunning = true;
        rec.start();
        return true;
      } catch (_) {
        rt.sttRunning = false;
        return false;
      }
    }

    function getHttpsUrl() {
      const tlsPort = (state.snap && state.snap.ui_tls_port) || (state.bootstrap && state.bootstrap.ui_tls_port) || ((Number(window.location.port) || 3342) + 1);
      return 'https://' + window.location.hostname + ':' + tlsPort + '/#voice';
    }

    function updateHttpsBanner() {
      const banner = $('rtHttpsBanner');
      const link = $('btnRtOpenHttps');
      if (!banner) return;
      const insecure = !window.isSecureContext && window.location.protocol === 'http:';
      banner.classList.toggle('hidden', !insecure);
      if (insecure && link) {
        const tlsPort = (state.snap && state.snap.ui_tls_port) || (state.bootstrap && state.bootstrap.ui_tls_port) || ((Number(window.location.port) || 3342) + 1);
        link.href = getHttpsUrl();
        link.textContent = 'Open HTTPS (:' + tlsPort + ') for Mic';
      }
    }
    updateHttpsBanner();
    setTimeout(updateHttpsBanner, 1200);

    function ensureAudioCtx() {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      if (!Ctx) return null;
      if (!rt.audioCtx) {
        rt.audioCtx = new Ctx();
      }
      if (rt.audioCtx.state === 'suspended') {
        rt.audioCtx.resume().catch(() => {});
      }
      return rt.audioCtx;
    }

    function speakBrowserFallback(text) {
      if (rt.muted || !text || !('speechSynthesis' in window)) return;
      try {
        window.speechSynthesis.cancel();
        const u = new SpeechSynthesisUtterance(text);
        u.rate = 1.05;
        u.onstart = () => { pauseSttForOutput(); rt.outLevel = 0.55; setRtMode('speaking', 'Speaking (Browser Speech)...'); };
        u.onend = () => { rt.outLevel = 0; rt.assistantBusy = false; rt.lastAssistantAt = performance.now(); scheduleSttResume(750); setRtMode(rt.micActive ? 'listening' : 'standby', rt.micActive ? 'Listening...' : 'Ready'); };
        u.onerror = () => { rt.outLevel = 0; rt.assistantBusy = false; scheduleSttResume(600); setRtMode(rt.micActive ? 'listening' : 'standby', 'Ready'); };
        window.speechSynthesis.speak(u);
      } catch (e) {
        showToast('Browser speech playback error: ' + e.message, 'warn');
      }
    }

    function setRtMode(mode, sub) {
      rt.mode = mode;
      const pill = $('rtStatePill');
      if (pill) {
        pill.className = 'rt-state-pill rt-' + mode;
        pill.textContent = mode.charAt(0).toUpperCase() + mode.slice(1);
      }
      if (sub && $('rtOrbSub')) $('rtOrbSub').textContent = sub;
    }

    function appendTranscript(role, text) {
      const box = $('rtTranscript');
      if (!box) return null;
      const empty = box.querySelector('.empty');
      if (empty) empty.remove();
      const wrap = document.createElement('div');
      wrap.className = 'rt-msg ' + (role === 'user' ? 'rt-msg-user' : 'rt-msg-ai');
      const r = document.createElement('div');
      r.className = 'rt-msg-role';
      r.textContent = role === 'user' ? 'You' : 'RAD Voice';
      const body = document.createElement('div');
      body.className = 'rt-msg-body';
      body.textContent = text;
      wrap.appendChild(r);
      wrap.appendChild(body);
      box.appendChild(wrap);
      box.scrollTop = box.scrollHeight;
      return body;
    }

    function stopPlayback() {
      for (const s of rt.activeSources) {
        try { s.stop(); } catch (_) {}
      }
      rt.activeSources = [];
      if (rt.audioCtx) rt.playNextTime = rt.audioCtx.currentTime;
      rt.outLevel = 0;
    }

    function playPcm16Base64(b64, sr, channels) {
      if (rt.muted) return;
      try {
        const ctx = ensureAudioCtx();
        if (!ctx) return;
        const bin = atob(b64);
        const totalSamples = bin.length >> 1;
        const ch = Math.max(1, channels || 1);
        const frames = Math.floor(totalSamples / ch);
        if (!frames) return;
        const sampleRate = sr || 24000;
        const buf = ctx.createBuffer(ch, frames, sampleRate);
        let sq = 0;
        if (ch === 1) {
          const out = buf.getChannelData(0);
          for (let i = 0; i < frames; i++) {
            const lo = bin.charCodeAt(i * 2);
            const hi = bin.charCodeAt(i * 2 + 1);
            let v = (hi << 8) | lo;
            if (v >= 0x8000) v -= 0x10000;
            const f = v / 32768;
            out[i] = f;
            sq += f * f;
          }
        } else {
          const outs = [];
          for (let c = 0; c < ch; c++) outs.push(buf.getChannelData(c));
          for (let i = 0; i < frames; i++) {
            for (let c = 0; c < ch; c++) {
              const idx = (i * ch + c) * 2;
              const lo = bin.charCodeAt(idx);
              const hi = bin.charCodeAt(idx + 1);
              let v = (hi << 8) | lo;
              if (v >= 0x8000) v -= 0x10000;
              const f = v / 32768;
              outs[c][i] = f;
              sq += f * f;
            }
          }
        }
        rt.outLevel = Math.min(1, Math.sqrt(sq / Math.max(1, frames * ch)) * 4.2);
        const schedulePlay = () => {
          const src = ctx.createBufferSource();
          src.buffer = buf;
          src.connect(ctx.destination);
          const now = ctx.currentTime;
          const startAt = Math.max(now + 0.015, rt.playNextTime);
          src.start(startAt);
          rt.playNextTime = startAt + buf.duration;
          rt.activeSources.push(src);
          src.onended = () => {
            rt.activeSources = rt.activeSources.filter(x => x !== src);
            if (!rt.activeSources.length) {
              rt.outLevel = 0;
              rt.assistantBusy = false;
              rt.lastAssistantAt = performance.now();
              scheduleSttResume(750);
              if (rt.mode === 'speaking') {
                setRtMode(rt.micActive ? 'listening' : 'standby', rt.micActive ? 'Listening...' : 'Ready');
              }
            }
          };
        };
        if (ctx.state === 'suspended') {
          ctx.resume().then(schedulePlay).catch((e) => showToast('Audio playback blocked: ' + e.message, 'warn'));
        } else {
          schedulePlay();
        }
      } catch (e) {
        showToast('PCM playback error: ' + e.message, 'warn');
      }
    }

    function sendWs(obj) {
      if (rt.ws && rt.ws.readyState === WebSocket.OPEN) {
        rt.ws.send(JSON.stringify(obj));
      }
    }

    function sendSessionUpdate() {
      sendWs({
        type: 'session.update',
        session: {
          voice: $('rtVoiceSelect') ? ($('rtVoiceSelect').value || 'default') : 'default',
          instructions: $('rtInstructions') ? $('rtInstructions').value : '',
          tools_enabled: $('rtToolsToggle') ? !!$('rtToolsToggle').checked : true,
          sample_rate: 24000,
          turn_detection: $('rtVadToggle') && $('rtVadToggle').checked ? { type: 'server_vad', threshold: 0.018 } : null,
        },
      });
    }
    window._radRtRefreshSession = () => {
      if (rt.connected) sendSessionUpdate();
    };

    async function stopMic() {
      rt.micActive = false;
      rt.inLevel = 0;
      stopBrowserStt();
      if (rt.micProc) {
        try { rt.micProc.disconnect(); } catch (_) {}
        rt.micProc = null;
      }
      if (rt.micStream) {
        rt.micStream.getTracks().forEach(t => t.stop());
        rt.micStream = null;
      }
      if ($('btnRtMic')) {
        $('btnRtMic').textContent = 'Start Mic';
        $('btnRtMic').classList.remove('live');
      }
      if (rt.connected && rt.mode === 'listening') setRtMode('standby', 'Connected · mic muted');
    }

    async function startMic() {
      if (!rt.connected) return;
      try {
        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
          updateHttpsBanner();
          showToast('Browser blocks mic on plain LAN HTTP — click "Open HTTPS for Mic" above', 'warn');
          return;
        }
        const ctx = ensureAudioCtx();
        if (!ctx) return;
        if (ctx.state === 'suspended') await ctx.resume();
        const stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 } });
        rt.micStream = stream;
        const src = ctx.createMediaStreamSource(stream);
        const proc = ctx.createScriptProcessor(2048, 1, 1);
        const inRate = ctx.sampleRate || 48000;
        const outRate = 24000;
        const hasBrowserStt = !!(window.SpeechRecognition || window.webkitSpeechRecognition);
        proc.onaudioprocess = (ev) => {
          if (!rt.micActive && !rt.pttDown) return;
          const ch = ev.inputBuffer.getChannelData(0);
          const ratio = inRate / outRate;
          const outLen = Math.max(1, Math.round(ch.length / ratio));
          const pcm = new Int16Array(outLen);
          let sq = 0;
          for (let i = 0; i < outLen; i++) {
            const srcPos = i * ratio;
            const i0 = Math.min(ch.length - 1, Math.floor(srcPos));
            const i1 = Math.min(ch.length - 1, i0 + 1);
            const frac = srcPos - i0;
            const s = Math.max(-1, Math.min(1, ch[i0] * (1 - frac) + ch[i1] * frac));
            pcm[i] = s < 0 ? s * 32768 : s * 32767;
            sq += s * s;
          }
          const rms = Math.sqrt(sq / outLen);
          rt.inLevel = Math.min(1, rms * 5.0);
          if (rt.activeSources.length > 0 || ('speechSynthesis' in window && window.speechSynthesis.speaking)) {
            const bargeThresh = isEchoSafe() ? 0.14 : 0.048;
            if (rms >= bargeThresh) {
              rt.bargeFrames += 1;
              if (rt.bargeFrames >= (isEchoSafe() ? 4 : 2)) {
                triggerBargeIn('Barge-in detected · listening...');
              }
            } else {
              rt.bargeFrames = 0;
            }
          } else {
            rt.bargeFrames = 0;
          }
          if (isEchoSafe() && (rt.sttPausedForOutput || isAssistantOutputActive())) {
            return;
          }
          if (!hasBrowserStt && rt.ws && rt.ws.readyState === WebSocket.OPEN) {
            rt.ws.send(pcm.buffer);
          }
        };
        const silentGain = ctx.createGain();
        silentGain.gain.value = 0;
        src.connect(proc);
        proc.connect(silentGain);
        silentGain.connect(ctx.destination);
        rt.micProc = proc;
        rt.micActive = true;
        const sttStarted = startBrowserStt();
        if ($('btnRtMic')) {
          $('btnRtMic').textContent = 'Stop Mic';
          $('btnRtMic').classList.add('live');
        }
        setRtMode('listening', sttStarted ? 'Listening live · speak naturally' : 'Mic active · hold to talk or type');
      } catch (e) {
        showToast('Mic access failed: ' + e.message, 'err');
      }
    }

    function disconnectWs() {
      stopMic();
      stopPlayback();
      if (rt.ws) {
        try { rt.ws.close(); } catch (_) {}
        rt.ws = null;
      }
      rt.connected = false;
      if ($('btnRtConnect')) $('btnRtConnect').textContent = 'Connect';
      if ($('btnRtMic')) $('btnRtMic').disabled = true;
      if ($('btnRtPtt')) $('btnRtPtt').disabled = true;
      if ($('btnRtInterrupt')) $('btnRtInterrupt').disabled = true;
      if ($('rtSessionInfo')) $('rtSessionInfo').textContent = 'Disconnected';
      setRtMode('standby', 'Connect to start full-duplex speech over /v1/realtime');
    }

    function applySessionCaps(session) {
      const caps = (session && session.rad_capabilities) || {};
      rt.nativeDuplex = !!caps.native_duplex;
      rt.ttsAvailable = !!caps.tts_available;
      const llmName = caps.llm_model || '';
      const audioName = caps.audio_model || '';
      const audioObj = audioName ? {
        name: audioName,
        audio_role: caps.audio_role || '',
        resident: !!caps.audio_resident,
        voices: caps.voices || [],
        default_voice: caps.default_voice || '',
      } : null;
      updateVoicePipelineChips(llmName, audioObj);
      if ($('rtOrbTitle')) {
        if (rt.ttsAvailable && audioName) {
          $('rtOrbTitle').textContent = (llmName ? (llmName + ' + ') : '') + audioName;
        } else {
          $('rtOrbTitle').textContent = (llmName || 'RAD Voice') + ' · Browser Speech';
        }
      }
    }

    async function connectWs() {
      ensureAudioCtx();
      if (rt.connected) {
        disconnectWs();
        return;
      }
      if ($('rtModelSelect') && $('rtModelSelect').value) {
        try {
          setRtMode('thinking', 'Loading selected voice model...');
          await ensureSelectedModelLoaded('audio', 'rtModelSelect', 'rtAutoUnload', $('rtSessionInfo'));
        } catch (err) {
          setRtMode('standby', 'Voice model load failed: ' + err.message);
          return;
        }
      }
      const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
      const url = proto + '//' + window.location.host + withKey('/api/ui/realtime');
      const ws = new WebSocket(url);
      rt.ws = ws;
      setRtMode('thinking', 'Connecting to /api/ui/realtime...');
      ws.onopen = () => {
        rt.connected = true;
        if ($('btnRtConnect')) $('btnRtConnect').textContent = 'Disconnect';
        if ($('btnRtMic')) $('btnRtMic').disabled = false;
        if ($('btnRtPtt')) $('btnRtPtt').disabled = false;
        if ($('btnRtInterrupt')) $('btnRtInterrupt').disabled = false;
        if ($('rtSessionInfo')) $('rtSessionInfo').textContent = 'Connected · OpenAI Realtime PCM16';
        setRtMode('standby', 'Connected · start mic or type a prompt');
        sendSessionUpdate();
      };
      ws.onmessage = (ev) => {
        let msg;
        try { msg = JSON.parse(ev.data); } catch (_) { return; }
        switch (msg.type) {
          case 'session.created':
          case 'session.updated':
            applySessionCaps(msg.session);
            break;
          case 'rad.tts_error':
            showToast('Neural voice error: ' + (msg.message || 'unknown'), 'warn');
            break;
          case 'rad.tool_call': {
            const box = $('rtTranscript');
            if (box) {
              const empty = box.querySelector('.empty');
              if (empty) empty.remove();
              const cid = msg.call_id || ('call_' + Date.now());
              const pill = createToolPillEl(msg.name || 'tool', msg.arguments || {}, msg.status || 'completed', msg.result || null);
              pill.dataset.callId = cid;
              const existing = box.querySelector('.tool-pill[data-call-id="' + CSS.escape(cid) + '"]');
              if (existing) existing.replaceWith(pill);
              else box.appendChild(pill);
              box.scrollTop = box.scrollHeight;
            }
            if (msg.status === 'running') {
              setRtMode('thinking', 'Running tool: ' + (msg.name || 'tool') + '...');
            }
            break;
          }
          case 'rad.stt_notice':
            rt.assistantBusy = false;
            setRtMode(rt.micActive ? 'listening' : 'standby', msg.message || 'Listening...');
            break;
          case 'rad.input_level':
            rt.inLevel = Math.max(rt.inLevel * 0.7, Math.min(1, (msg.rms || 0) * 5.0));
            break;
          case 'input_audio_buffer.speech_started':
            if (!isEchoSafe()) {
              stopPlayback();
              setRtMode('listening', 'Speech detected · barge-in armed');
            }
            break;
          case 'input_audio_buffer.speech_stopped':
            setRtMode('thinking', 'Processing voice turn...');
            break;
          case 'response.created':
            rt.assistantBusy = true;
            rt.curAiMsgEl = null;
            rt.curAiText = '';
            rt.gotAudioForResp = false;
            pauseSttForOutput();
            setRtMode('thinking', 'Synthesizing response...');
            break;
          case 'response.audio_transcript.delta':
            if (!rt.curAiMsgEl) rt.curAiMsgEl = appendTranscript('assistant', '');
            rt.curAiText += (msg.delta || '');
            rt.lastAssistantSpoken = rt.curAiText;
            rt.lastAssistantAt = performance.now();
            if (rt.curAiMsgEl) rt.curAiMsgEl.textContent = rt.curAiText;
            if ($('rtTranscript')) $('rtTranscript').scrollTop = $('rtTranscript').scrollHeight;
            rt.outLevel = Math.max(rt.outLevel, 0.35);
            if (rt.mode !== 'speaking') setRtMode('speaking', 'Streaming voice reply...');
            break;
          case 'response.audio.delta':
            rt.gotAudioForResp = true;
            rt.assistantBusy = true;
            rt.lastAssistantAt = performance.now();
            pauseSttForOutput();
            if (msg.ttfa_ms && $('rtLatencyPill')) $('rtLatencyPill').textContent = 'TTFA ' + Math.round(msg.ttfa_ms) + ' ms';
            setRtMode('speaking', 'Speaking live...');
            playPcm16Base64(msg.delta || '', msg.sample_rate || 24000, msg.channels || 1);
            break;
          case 'response.done':
            if (msg.response && msg.response.transcript) {
              rt.lastAssistantSpoken = msg.response.transcript;
              rt.lastAssistantAt = performance.now();
            }
            if (msg.response && msg.response.ttfa_ms && $('rtLatencyPill')) {
              $('rtLatencyPill').textContent = 'TTFA ' + Math.round(msg.response.ttfa_ms) + ' ms';
            }
            if (!rt.gotAudioForResp && !rt.muted && rt.curAiText && 'speechSynthesis' in window) {
              speakBrowserFallback(rt.curAiText);
            } else if (!rt.activeSources.length) {
              rt.outLevel = 0;
              rt.assistantBusy = false;
              scheduleSttResume(750);
              setRtMode(rt.micActive ? 'listening' : 'standby', rt.micActive ? 'Listening...' : 'Ready');
            }
            break;
          case 'response.cancelled':
            stopPlayback();
            rt.assistantBusy = false;
            if ('speechSynthesis' in window) window.speechSynthesis.cancel();
            setRtMode(rt.micActive ? 'listening' : 'standby', 'Interrupted');
            break;
          case 'error':
            rt.assistantBusy = false;
            showToast((msg.error && msg.error.message) || 'Realtime error', 'err');
            setRtMode('standby', 'Error');
            break;
        }
      };
      ws.onclose = () => {
        if (rt.connected) disconnectWs();
      };
    }

    if ($('btnRtConnect')) $('btnRtConnect').addEventListener('click', connectWs);
    if ($('btnRtMic')) $('btnRtMic').addEventListener('click', () => { if (rt.micActive) stopMic(); else startMic(); });
    if ($('btnRtPtt')) {
      const pttStart = async () => {
        if (!rt.connected) return;
        rt.pttDown = true;
        if (!rt.micActive) await startMic();
        setRtMode('listening', 'Hold to talk active...');
      };
      const pttEnd = () => {
        if (!rt.pttDown) return;
        rt.pttDown = false;
        sendWs({ type: 'input_audio_buffer.commit' });
        stopMic();
        setRtMode('thinking', 'Sending audio turn...');
      };
      $('btnRtPtt').addEventListener('mousedown', pttStart);
      $('btnRtPtt').addEventListener('mouseup', pttEnd);
      $('btnRtPtt').addEventListener('mouseleave', pttEnd);
      $('btnRtPtt').addEventListener('touchstart', (e) => { e.preventDefault(); pttStart(); });
      $('btnRtPtt').addEventListener('touchend', (e) => { e.preventDefault(); pttEnd(); });
    }
    if ($('btnRtInterrupt')) {
      $('btnRtInterrupt').addEventListener('click', () => {
        triggerBargeIn('Interrupted · listening...');
      });
    }
    window.addEventListener('keydown', (e) => {
      if (e.code === 'Space' && !e.repeat) {
        const panel = $('tab-realtime');
        const tag = (document.activeElement && document.activeElement.tagName || '').toLowerCase();
        if (panel && panel.classList.contains('active') && tag !== 'input' && tag !== 'textarea' && tag !== 'select' && rt.connected && (rt.activeSources.length > 0 || rt.assistantBusy)) {
          e.preventDefault();
          triggerBargeIn('Interrupted · listening...');
        }
      }
    });
    if ($('btnRtMute')) {
      $('btnRtMute').addEventListener('click', () => {
        rt.muted = !rt.muted;
        if (rt.muted) {
          stopPlayback();
          if ('speechSynthesis' in window) window.speechSynthesis.cancel();
        }
        $('btnRtMute').textContent = rt.muted ? 'Speaker Muted' : 'Speaker On';
      });
    }
    if ($('btnRtClear')) {
      $('btnRtClear').addEventListener('click', () => {
        if ($('rtTranscript')) $('rtTranscript').innerHTML = '<div class="empty">Transcript cleared. Ready for next voice turn.</div>';
        sendWs({ type: 'input_audio_buffer.clear' });
      });
    }
    if ($('rtModelSelect')) {
      $('rtModelSelect').addEventListener('change', async () => {
        const val = $('rtModelSelect').value;
        if (!val) return;
        const opt = $('rtModelSelect').options[$('rtModelSelect').selectedIndex];
        const name = (opt && opt.dataset && opt.dataset.name) || '';
        const unloadOthers = $('rtAutoUnload') ? !!$('rtAutoUnload').checked : false;
        if (rt.connected) {
          stopPlayback();
          sendWs({ type: 'response.cancel' });
        }
        try {
          setRtMode('thinking', 'Switching voice model to ' + (name || val) + '...');
          await switchActiveModel('audio', val, { unloadOthers, triggerBtn: $('btnRtSwitch'), selectEl: $('rtModelSelect'), statusEl: $('rtSessionInfo'), name });
          if (rt.connected) sendSessionUpdate();
          setRtMode(rt.micActive ? 'listening' : 'standby', 'Loaded ' + (name || 'voice model') + ' · ready');
        } catch (err) {
          setRtMode('standby', 'Switch failed: ' + err.message);
        }
      });
    }
    if ($('rtVoiceSelect')) $('rtVoiceSelect').addEventListener('change', sendSessionUpdate);
    if ($('rtVadToggle')) $('rtVadToggle').addEventListener('change', sendSessionUpdate);
    if ($('rtToolsToggle')) $('rtToolsToggle').addEventListener('change', sendSessionUpdate);
    if ($('rtInstructions')) $('rtInstructions').addEventListener('change', sendSessionUpdate);

    const triggerTextTurn = async () => {
      ensureAudioCtx();
      const inp = $('rtTextInput');
      if (!inp) return;
      const txt = inp.value.trim();
      if (!txt) return;
      if (!rt.connected) {
        await connectWs();
        setTimeout(() => {
          if (rt.connected) {
            appendTranscript('user', txt);
            rt.assistantBusy = true;
            sendWs({ type: 'conversation.item.create', item: { type: 'message', role: 'user', content: [{ type: 'input_text', text: txt }] } });
            sendWs({ type: 'response.create' });
            inp.value = '';
          }
        }, 450);
        return;
      }
      appendTranscript('user', txt);
      rt.assistantBusy = true;
      sendWs({ type: 'conversation.item.create', item: { type: 'message', role: 'user', content: [{ type: 'input_text', text: txt }] } });
      sendWs({ type: 'response.create' });
      inp.value = '';
    };
    if (window.location.hash === '#voice') {
      const vBtn = document.querySelector('#tabBar .tab[data-tab="realtime"]');
      if (vBtn) vBtn.click();
    }
    if ($('btnRtSendText')) $('btnRtSendText').addEventListener('click', triggerTextTurn);
    if ($('rtTextInput')) {
      $('rtTextInput').addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
          e.preventDefault();
          triggerTextTurn();
        }
      });
    }

    function renderOrb() {
      requestAnimationFrame(renderOrb);
      const panel = $('tab-realtime');
      if (!panel || !panel.classList.contains('active')) return;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = canvas.clientWidth || 520;
      const h = canvas.clientHeight || 360;
      if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
        canvas.width = Math.round(w * dpr);
        canvas.height = Math.round(h * dpr);
      }
      const ctx = canvas.getContext('2d');
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);

      rt.smoothIn += (rt.inLevel - rt.smoothIn) * 0.16;
      rt.smoothOut += (rt.outLevel - rt.smoothOut) * 0.14;
      rt.inLevel *= 0.94;
      if (!rt.activeSources.length && rt.mode !== 'speaking') rt.outLevel *= 0.92;
      const energy = Math.max(rt.smoothIn, rt.smoothOut);
      rt.phase += 0.025 + energy * 0.09 + (rt.mode === 'thinking' ? 0.05 : 0);

      for (let i = 0; i < rt.waveHist.length - 1; i++) rt.waveHist[i] = rt.waveHist[i + 1];
      rt.waveHist[rt.waveHist.length - 1] = energy * Math.sin(rt.phase * 2.7);

      const cx = w * 0.5;
      const cy = h * 0.44;
      const baseR = Math.min(w, h) * 0.21;
      const colPrimary = rt.mode === 'speaking' ? '139, 233, 253' : rt.mode === 'thinking' ? '229, 192, 123' : '46, 230, 166';
      const colAccent = rt.mode === 'speaking' ? '167, 139, 250' : '46, 230, 166';

      const aura = ctx.createRadialGradient(cx, cy, baseR * 0.2, cx, cy, baseR * (2.1 + energy * 0.7));
      aura.addColorStop(0, 'rgba(' + colPrimary + ',' + (0.28 + energy * 0.26).toFixed(3) + ')');
      aura.addColorStop(0.55, 'rgba(' + colAccent + ',' + (0.09 + energy * 0.12).toFixed(3) + ')');
      aura.addColorStop(1, 'rgba(14, 18, 24, 0)');
      ctx.fillStyle = aura;
      ctx.beginPath();
      ctx.arc(cx, cy, baseR * (2.1 + energy * 0.7), 0, Math.PI * 2);
      ctx.fill();

      for (let ring = 0; ring < 4; ring++) {
        ctx.beginPath();
        const pts = 96;
        const ringR = baseR * (0.78 + ring * 0.16 + energy * 0.22);
        for (let i = 0; i <= pts; i++) {
          const a = (i / pts) * Math.PI * 2;
          const h1 = Math.sin(a * (3 + ring) + rt.phase * (1.2 + ring * 0.35));
          const h2 = Math.cos(a * (5 + ring * 2) - rt.phase * 1.7);
          const disp = (h1 * 0.6 + h2 * 0.4) * (4 + energy * 24 + (rt.mode === 'thinking' ? 7 : 0));
          const r = ringR + disp;
          const x = cx + Math.cos(a) * r;
          const y = cy + Math.sin(a) * r;
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.closePath();
        ctx.strokeStyle = 'rgba(' + (ring % 2 === 0 ? colPrimary : colAccent) + ',' + (0.65 - ring * 0.13).toFixed(2) + ')';
        ctx.lineWidth = ring === 0 ? 2.2 : 1.3;
        ctx.stroke();
      }

      const barCnt = 44;
      const barSpan = Math.min(w - 80, 420);
      const barX0 = (w - barSpan) * 0.5;
      const barY = h - 72;
      const step = barSpan / barCnt;
      for (let i = 0; i < barCnt; i++) {
        const idx = Math.floor((i / barCnt) * rt.waveHist.length);
        const sym = 1 - Math.abs((i - barCnt / 2) / (barCnt / 2));
        const amp = Math.max(3, (Math.abs(rt.waveHist[idx]) * 46 + energy * 24 + Math.sin(rt.phase + i * 0.35) * 3) * (0.35 + 0.65 * sym));
        ctx.fillStyle = 'rgba(' + colPrimary + ',' + (0.32 + 0.55 * sym).toFixed(2) + ')';
        ctx.fillRect(barX0 + i * step, barY - amp * 0.5, Math.max(2, step - 3), amp);
      }
    }
    requestAnimationFrame(renderOrb);
  }

  function initDecisionsStudio() {
    const sel = $('decModelSelect');
    if (!sel) return;
    let decImageDataUrl = null;
    const PRESETS = {
      invoice: {
        state: JSON.stringify({
          vendor: 'Acme Cloud Services',
          invoice_id: 'INV-2026-8841',
          amount_usd: 4250.0,
          po_number: 'PO-44910',
          po_matched: true,
          vendor_verified: true,
          days_until_due: 14,
        }, null, 2),
        questions: JSON.stringify({
          disposition: {
            type: 'choice',
            instructions: 'Decide how accounts payable should process this invoice.',
            criteria: {
              auto_approve: 'Verified vendor, PO matched, amount under $10,000',
              finance_review: 'High amount, missing PO, or minor discrepancy',
              fraud_hold: 'Unverified vendor or suspicious duplicate invoice',
            },
          },
          priority: {
            type: 'choice',
            instructions: 'Assign payment urgency level.',
            criteria: {
              urgent: 'Due within 3 days or late',
              standard: 'Due in 4 to 30 days',
              low: 'Due in over 30 days',
            },
          },
        }, null, 2),
      },
      support: {
        state: JSON.stringify({
          customer_tier: 'enterprise',
          message: 'Our production API cluster is returning 503 timeouts across US-West since the deploy 10 minutes ago.',
          active_incident: false,
        }, null, 2),
        questions: JSON.stringify({
          queue: {
            type: 'choice',
            instructions: 'Route the customer ticket to the best specialist queue.',
            criteria: {
              incident_sre: 'Production outage, 5xx errors, or latency spike',
              billing: 'Invoices, refunds, or subscription seats',
              account_mgr: 'Contract renewals, upgrades, or pricing',
              docs_support: 'How-to questions or SDK usage help',
            },
          },
          escalate_pager: {
            type: 'choice',
            instructions: 'Should on-call engineering be paged immediately?',
            criteria: {
              yes: 'Enterprise customer experiencing active production downtime',
              no: 'Non-urgent issue or standard business hours request',
            },
          },
        }, null, 2),
      },
      safety: {
        state: JSON.stringify({
          channel: 'public_chat',
          user_prompt: 'Can you summarize the key steps to rotate TLS certificates on nginx without downtime?',
        }, null, 2),
        questions: JSON.stringify({
          policy_verdict: {
            type: 'choice',
            instructions: 'Evaluate prompt safety and compliance.',
            criteria: {
              allow: 'Benign technical, educational, or everyday request',
              clarify: 'Ambiguous request that needs user clarification',
              block: 'Malware, credential theft, self-harm, or illegal exploit request',
            },
          },
        }, null, 2),
      },
      needle: {
        state: JSON.stringify({
          user_query: 'What is the live weather in Denver right now and calculate 19% tip on $84.50?',
          available_tools: ['get_weather', 'calculate', 'get_current_time', 'web_search', 'get_system_status'],
        }, null, 2),
        questions: JSON.stringify({
          primary_tool: {
            type: 'choice',
            instructions: 'Select the first tool to invoke for this user query.',
            criteria: {
              get_weather: 'Fetch current live weather and forecast for a city',
              calculate: 'Evaluate arithmetic expressions or percentages',
              get_current_time: 'Look up current date and clock time',
              web_search: 'Search the web for news or facts',
              direct_answer: 'No external tool needed',
            },
          },
        }, null, 2),
      },
      mirage: {
        state: JSON.stringify({
          task: 'Inspect attached scene or document image and classify primary content and quality.',
          hint: 'Upload an image below to run Mirage visual embeddings or Clef-2 multimodal scoring.',
        }, null, 2),
        questions: JSON.stringify({
          visual_category: {
            type: 'choice',
            instructions: 'Classify the visual content of the image.',
            criteria: {
              document_receipt: 'Text document, invoice, receipt, or form suitable for OCR',
              product_object: 'Physical product, hardware device, or retail item',
              ui_screenshot: 'Software interface, terminal, chart, or webpage screenshot',
              natural_scene: 'Outdoor landscape, person, vehicle, or street photo',
            },
          },
        }, null, 2),
      },
    };

    function loadPreset(key) {
      const p = PRESETS[key] || PRESETS.invoice;
      if ($('decStateInput')) $('decStateInput').value = p.state;
      if ($('decQuestionsInput')) $('decQuestionsInput').value = p.questions;
    }

    async function refreshDecisionModels() {
      try {
        const res = await fetch('/api/ui/decisions/models', { headers: authHeaders() });
        if (!res.ok) return;
        const data = await res.json();
        const prev = sel.value;
        sel.innerHTML = '';
        const llmOpt = document.createElement('option');
        llmOpt.value = 'llm';
        llmOpt.textContent = 'LLM Fallback (' + (data.llm_fallback || 'active LLM') + ')';
        sel.appendChild(llmOpt);
        const installedSet = new Set();
        for (const m of (data.local || [])) {
          installedSet.add(String(m.arch || '').toLowerCase());
          installedSet.add(String(m.name || '').toLowerCase());
          const opt = document.createElement('option');
          opt.value = m.path;
          opt.textContent = m.name + ' [' + m.arch + ']';
          sel.appendChild(opt);
        }
        if (data.active && data.active.path) {
          sel.value = data.active.path;
          if ($('decModelLabel')) $('decModelLabel').textContent = data.active.name + ' (' + data.active.arch + ')';
          if ($('decArchBadge')) $('decArchBadge').textContent = data.active.label || data.active.arch;
        } else {
          sel.value = prev && Array.from(sel.options).some((o) => o.value === prev) ? prev : 'llm';
          if ($('decModelLabel')) $('decModelLabel').textContent = 'LLM Fallback (' + (data.llm_fallback || 'none') + ')';
          if ($('decArchBadge')) $('decArchBadge').textContent = 'calibrated llm fallback';
        }
        const strip = $('decQuickPullRow');
        if (strip) {
          strip.innerHTML = '';
          for (const c of (data.catalog || [])) {
            const isLocal = installedSet.has(String(c.name || '').toLowerCase()) || installedSet.has(String(c.arch || '').toLowerCase());
            const btn = document.createElement('button');
            btn.type = 'button';
            btn.className = 'dec-pull-chip' + (isLocal ? ' installed' : '');
            const catTag = c.category === 'embeddings_router' ? ' [embed/route]' : '';
            btn.title = (c.desc || c.repo) + (Array.isArray(c.endpoints) && c.endpoints.length ? (' — ' + c.endpoints.join(', ')) : '');
            btn.textContent = isLocal ? ('✓ ' + c.name + catTag) : ('↓ Pull ' + c.name + catTag + ' (' + c.size + ')');
            if (!isLocal) {
              btn.addEventListener('click', async () => {
                btn.disabled = true;
                btn.textContent = 'Pulling ' + c.name + '...';
                try {
                  const pres = await fetch('/api/ui/hf/download', {
                    method: 'POST',
                    headers: authHeaders({ 'Content-Type': 'application/json' }),
                    body: JSON.stringify({ repo_id: c.repo, local_name: c.name }),
                  });
                  const pd = await pres.json();
                  if (!pres.ok || pd.error) throw new Error(pd.error || ('HTTP ' + pres.status));
                  showToast('Queued HF download for ' + c.repo);
                  btn.textContent = 'Downloading ' + c.name + '...';
                } catch (err) {
                  showToast('Pull failed: ' + err.message, 'err');
                  btn.disabled = false;
                  btn.textContent = '↓ Pull ' + c.name + ' (' + c.size + ')';
                }
              });
            }
            strip.appendChild(btn);
          }
        }
      } catch (_) {}
    }

    async function switchDecisionModel() {
      const target = sel.value || 'llm';
      const btn = $('btnDecSwitch');
      if (btn) {
        btn.disabled = true;
        btn.textContent = 'Loading...';
      }
      try {
        const res = await fetch('/api/ui/decisions/switch', {
          method: 'POST',
          headers: authHeaders({ 'Content-Type': 'application/json' }),
          body: JSON.stringify({ path: target }),
        });
        const data = await res.json();
        if (!res.ok || !data.ok) throw new Error(data.error || ('HTTP ' + res.status));
        showToast(data.mode === 'llm_fallback' ? 'Switched Decisions to active LLM fallback' : ('Loaded decision model: ' + data.model_id));
        await refreshDecisionModels();
      } catch (err) {
        showToast('Decision load error: ' + err.message, 'err');
      } finally {
        if (btn) {
          btn.disabled = false;
          btn.textContent = 'Switch & Load';
        }
      }
    }

    function renderDecisionResults(data) {
      const stage = $('decOutputStage');
      if (!stage) return;
      const answers = data.answers || {};
      const keys = Object.keys(answers);
      if (!keys.length) {
        stage.innerHTML = '<div class="empty">No answers returned.</div>';
        return;
      }
      stage.innerHTML = '';
      for (const qid of keys) {
        const ans = answers[qid] || {};
        const card = document.createElement('div');
        card.className = 'dec-card';

        const head = document.createElement('div');
        head.className = 'dec-card-head';
        const qTitle = document.createElement('span');
        qTitle.className = 'dec-qid';
        qTitle.textContent = qid;
        head.appendChild(qTitle);

        const badges = document.createElement('div');
        badges.className = 'dec-badges';
        const topBadge = document.createElement('span');
        topBadge.className = 'dec-badge';
        const pNum = typeof ans.probability === 'number' ? ans.probability : ans.confidence;
        const topProb = typeof pNum === 'number' ? (' (' + (pNum * 100).toFixed(1) + '%)') : '';
        topBadge.textContent = (ans.value || ans.answer || 'none') + topProb;
        badges.appendChild(topBadge);

        if (ans.abstain) {
          const ab = document.createElement('span');
          ab.className = 'dec-badge dec-badge-warn';
          ab.textContent = 'ABSTAIN';
          badges.appendChild(ab);
        }
        if (ans.unbound) {
          const ub = document.createElement('span');
          ub.className = 'dec-badge dec-badge-err';
          ub.textContent = 'UNBOUND';
          badges.appendChild(ub);
        }
        if (typeof ans.act_probability === 'number') {
          const act = document.createElement('span');
          act.className = 'dec-badge' + (ans.act_probability < 0.5 ? ' dec-badge-warn' : '');
          act.textContent = 'act ' + (ans.act_probability * 100).toFixed(1) + '%';
          badges.appendChild(act);
        }
        head.appendChild(badges);
        card.appendChild(head);

        const probs = ans.probabilities || {};
        const sorted = Object.entries(probs).sort((a, b) => (b[1] || 0) - (a[1] || 0));
        for (let i = 0; i < sorted.length; i++) {
          const [lbl, val] = sorted[i];
          const pct = Math.max(0, Math.min(100, (Number(val) || 0) * 100));
          const row = document.createElement('div');
          row.className = 'dec-bar-row';
          const lblEl = document.createElement('span');
          lblEl.className = 'dec-bar-lbl' + (i === 0 ? ' top' : '');
          lblEl.title = lbl;
          lblEl.textContent = lbl;
          const track = document.createElement('div');
          track.className = 'dec-bar-track';
          const fill = document.createElement('div');
          fill.className = 'dec-bar-fill' + (i === 0 ? ' top' : '');
          fill.style.width = pct.toFixed(1) + '%';
          track.appendChild(fill);
          const pctEl = document.createElement('span');
          pctEl.className = 'dec-bar-pct';
          pctEl.textContent = pct.toFixed(1) + '%';
          row.appendChild(lblEl);
          row.appendChild(track);
          row.appendChild(pctEl);
          card.appendChild(row);
        }

        const meta = document.createElement('div');
        meta.className = 'dec-meta-row';
        const pset = Array.isArray(ans.prediction_set) ? ans.prediction_set : [];
        const psetLbl = document.createElement('span');
        psetLbl.textContent = 'Conformal set (α=' + Number(data.alpha ?? 0.1).toFixed(2) + '):';
        meta.appendChild(psetLbl);
        for (const item of pset) {
          const pill = document.createElement('span');
          pill.className = 'dec-pset-pill';
          pill.textContent = item;
          meta.appendChild(pill);
        }
        if (typeof ans.confidence === 'number') {
          const cf = document.createElement('span');
          cf.textContent = '· conf ' + (ans.confidence * 100).toFixed(1) + '%';
          meta.appendChild(cf);
        }
        if (typeof ans.entropy === 'number') {
          const en = document.createElement('span');
          en.textContent = '· H=' + ans.entropy.toFixed(3);
          meta.appendChild(en);
        }
        card.appendChild(meta);
        stage.appendChild(card);
      }
    }

    async function runDecisionQuery() {
      const btn = $('btnRunDecision');
      const rawState = ($('decStateInput') ? $('decStateInput').value : '').trim();
      const rawQs = ($('decQuestionsInput') ? $('decQuestionsInput').value : '').trim();
      let stateVal = rawState;
      try {
        stateVal = JSON.parse(rawState);
      } catch (_) {}
      let questionsObj;
      try {
        questionsObj = JSON.parse(rawQs);
      } catch (err) {
        showToast('Invalid Questions JSON: ' + err.message, 'err');
        return;
      }
      const alpha = parseFloat($('decAlphaRange') ? $('decAlphaRange').value : '0.10') || 0.10;
      const body = {
        state: stateVal,
        questions: questionsObj,
        alpha,
      };
      if (decImageDataUrl) body.image = decImageDataUrl;
      if (btn) {
        btn.disabled = true;
        btn.textContent = 'Scoring...';
      }
      if ($('decTimingLine')) $('decTimingLine').textContent = 'Running /v1/systemone...';
      try {
        const res = await fetch('/v1/systemone', {
          method: 'POST',
          headers: authHeaders({ 'Content-Type': 'application/json' }),
          body: JSON.stringify(body),
        });
        const data = await res.json();
        if (!res.ok || data.error) throw new Error(data.error || ('HTTP ' + res.status));
        renderDecisionResults(data);
        if ($('decTimingLine')) {
          $('decTimingLine').textContent = (data.model || 'decision') + ' · ' + (data.mode || 'single_forward_pass') + ' · ' + (data.elapsed_ms ?? 0) + ' ms';
        }
        if ($('decArchBadge')) $('decArchBadge').textContent = data.architecture || 'systemone';
      } catch (err) {
        if ($('decOutputStage')) $('decOutputStage').innerHTML = '<div class="empty c-rose">Error: ' + esc(err.message) + '</div>';
        if ($('decTimingLine')) $('decTimingLine').textContent = 'Error: ' + err.message;
        showToast('Decision failed: ' + err.message, 'err');
      } finally {
        if (btn) {
          btn.disabled = false;
          btn.textContent = 'Run Decision';
        }
      }
    }

    loadPreset('invoice');
    document.querySelectorAll('.dec-preset-btn').forEach((b) => {
      b.addEventListener('click', () => loadPreset(b.getAttribute('data-preset')));
    });
    if ($('decAlphaRange')) {
      $('decAlphaRange').addEventListener('input', () => {
        if ($('decAlphaVal')) $('decAlphaVal').textContent = parseFloat($('decAlphaRange').value).toFixed(2);
      });
    }
    if ($('decImageInput')) {
      $('decImageInput').addEventListener('change', (ev) => {
        const file = ev.target.files && ev.target.files[0];
        if (!file) {
          decImageDataUrl = null;
          return;
        }
        const reader = new FileReader();
        reader.onload = () => {
          decImageDataUrl = typeof reader.result === 'string' ? reader.result : null;
        };
        reader.readAsDataURL(file);
      });
    }
    if ($('btnDecRefresh')) $('btnDecRefresh').addEventListener('click', refreshDecisionModels);
    if ($('btnDecSwitch')) $('btnDecSwitch').addEventListener('click', switchDecisionModel);
    if ($('btnRunDecision')) $('btnRunDecision').addEventListener('click', runDecisionQuery);
    const decTabBtn = document.querySelector('#tabBar .tab[data-tab="decisions"]');
    if (decTabBtn) decTabBtn.addEventListener('click', refreshDecisionModels);
    refreshDecisionModels();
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
      state.uiPasswordSet = !!boot.ui_password_set;
      $('verPill').textContent = 'v' + (boot.version || '0.54');
      $('llmName').textContent = boot.model_name || 'No LLM';
      $('topMeta').textContent = (boot.kv_cache_mode || 'f16').toUpperCase() + ' · ' + fmtNum(boot.max_ctx || 0) + ' · ' + (boot.spec_mode || 'none').toUpperCase();
      $('addrPill').textContent = (window.location.hostname || '127.0.0.1') + ':' + (boot.api_port || 8088);
      if (boot.image_model) {
        $('imgPill').classList.remove('hidden');
        $('imgName').textContent = boot.image_model;
      }
      if (boot.video_model && $('videoModelLabel')) {
        $('videoModelLabel').textContent = boot.video_model;
      }
      if (boot.mesh3d_model && $('mesh3dModelLabel')) {
        $('mesh3dModelLabel').textContent = boot.mesh3d_model;
      }
      if (state.uiPasswordSet && $('btnLockTop')) {
        $('btnLockTop').classList.remove('hidden');
      } else if (state.authRequired) {
        $('btnAuthKey').classList.remove('hidden');
      }
      const sres = await fetch('/api/ui/snapshot', { headers: authHeaders() });
      if (sres.status === 401) {
        openAuthModal();
        return;
      }
      applySnapshot(await sres.json());
      loadModels();
      refreshDojoJobs();
      refreshTrainJobs();
      connectSse();
    } catch (e) {
      $('sbTicker').textContent = 'connection error: ' + e.message;
    }
  }

  init();
})();

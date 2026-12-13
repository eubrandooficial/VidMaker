'use strict';
function piperWorkerMain() {
  const ORT = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
  const PHON = 'https://cdn.jsdelivr.net/npm/@diffusionstudio/piper-wasm@1.0.0/build/piper_phonemize';
  const HF = 'https://huggingface.co/rhasspy/piper-voices/resolve/main/';
  let loaded = null, phonFiles = null, ready = false;

  const report = (id, text, value) => postMessage({ id, type: 'progress', text, value });

  function openDB() {
    return new Promise((res) => {
      try {
        const r = indexedDB.open('vidmaker-models', 1);
        r.onupgradeneeded = () => r.result.createObjectStore('files');
        r.onsuccess = () => res(r.result);
        r.onerror = () => res(null);
      } catch (e) { res(null); }
    });
  }

  async function cached(url, id, label) {
    const db = await openDB();
    if (db) {
      const hit = await new Promise((res) => {
        const q = db.transaction('files').objectStore('files').get(url);
        q.onsuccess = () => res(q.result); q.onerror = () => res(null);
      });
      if (hit) return hit;
    }
    const resp = await fetch(url);
    if (!resp.ok) throw new Error('Falha ao baixar ' + label + ' (HTTP ' + resp.status + ')');
    const total = +resp.headers.get('content-length') || 0;
    const reader = resp.body.getReader(), parts = [];
    let got = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      parts.push(value); got += value.length;
      report(id, 'Carregando ' + label + ': ' + (got / 1048576).toFixed(1) + ' MB', total ? got / total : null);
    }
    const blob = new Blob(parts);
    if (db) try { db.transaction('files', 'readwrite').objectStore('files').put(blob, url); } catch (e) {}
    return blob;
  }

  async function loadPhonemizer(id) {
    if (!ready) {
      report(id, 'Iniciando motor neural...', null);
      importScripts(ORT + 'ort.min.js', PHON + '.js');
      ort.env.wasm.wasmPaths = ORT;
      ort.env.wasm.numThreads = 1;
      ready = true;
    }
    if (!phonFiles) {
      const wasm = await cached(PHON + '.wasm', id, 'WASM de Fonemas');
      const data = await cached(PHON + '.data', id, 'Dicionário Fonético');
      phonFiles = {
        wasm: URL.createObjectURL(new Blob([wasm], { type: 'application/wasm' })),
        data: URL.createObjectURL(data)
      };
    }
  }

  async function loadModel(url, id) {
    if (loaded && loaded.url === url) return loaded.session;
    if (loaded) { await loaded.session.release?.(); loaded = null; }
    const model = await (await cached(url, id, 'Voz Neural')).arrayBuffer();
    report(id, 'Preparando modelo de fala...', null);
    loaded = { url, session: await ort.InferenceSession.create(model) };
    return loaded.session;
  }

  function join(parts, sr) {
    const audio = new Float32Array(parts.reduce((n, p) => n + p.length, 0));
    let o = 0;
    for (const p of parts) { audio.set(p, o); o += p.length; }
    return { audio, sr };
  }

  async function phonemize(texts, lang) {
    const lines = [];
    const mod = await createPiperPhonemize({
      print: (s) => { if (s[0] === '{') lines.push(JSON.parse(s)); },
      printErr: () => {},
      locateFile: (f) => f.endsWith('.wasm') ? phonFiles.wasm : f.endsWith('.data') ? phonFiles.data : f
    });
    try {
      mod.callMain(['-l', lang, '--input', JSON.stringify(texts.map((text) => ({ text }))), '--espeak_data', '/espeak-ng-data']);
    } catch (e) { if (!lines.length) throw e; }
    return lines;
  }

  async function synth({ id, path, chunks, noise, noiseW, speaker, lengthScale }) {
    await loadPhonemizer(id);
    const url = encodeURI(HF + path);
    const config = JSON.parse(await (await cached(url + '.json', id, 'Config')).text());
    const session = await loadModel(url, id);
    const sr = config.audio.sample_rate;
    const parts = [], lens = [];
    let done = 0;

    for (let i = 0; i < chunks.length; i++) {
      report(id, 'Sintetizando fala viral: cena ' + (done + 1) + ' de ' + chunks.length, done / chunks.length);
      const text = chunks[i].text, before = parts.reduce((n, p) => n + p.length, 0);
      const ids = (await phonemize([text], config.espeak.voice)).flatMap((l) => l.phoneme_ids);
      if (ids && ids.length) {
        const feeds = {
          input: new ort.Tensor('int64', BigInt64Array.from(ids, (n) => BigInt(n)), [1, ids.length]),
          input_lengths: new ort.Tensor('int64', BigInt64Array.from([BigInt(ids.length)])),
          scales: new ort.Tensor('float32', Float32Array.from([noise, lengthScale || 1, noiseW]))
        };
        if (config.num_speakers > 1) {
          feeds.sid = new ort.Tensor('int64', BigInt64Array.from([BigInt(speaker || 0)]));
        }
        const out = await session.run(feeds);
        parts.push(Float32Array.from(out.output.data));
        parts.push(new Float32Array(Math.round(sr * (chunks[i].pause || 200) / 1000)));
      }
      lens.push(parts.reduce((n, p) => n + p.length, 0) - before);
      done++;
    }
    return { ...join(parts, sr), lens };
  }

  onmessage = async (e) => {
    const m = e.data;
    try {
      const r = await synth(m);
      postMessage({ id: m.id, type: 'done', audio: r.audio, sr: r.sr, lens: r.lens }, [r.audio.buffer]);
    } catch (err) {
      postMessage({ id: m.id, type: 'error', text: String(err?.message || err) });
    }
  };
}

/* ----------------------------------------------------------------------------
 * 2. CATÁLOGO DE VOZES E MODELOS DE IA (ATUALIZADO DEZ/2026)
 * ---------------------------------------------------------------------------- */
const BASE_VOICES = [
  { code: 'pt_BR', name: 'faber', q: 'medium', g: 'M', label: 'Faber (Narrador Firme, PT-BR)', path: 'pt/pt_BR/faber/medium/pt_BR-faber-medium.onnx' },
  { code: 'pt_BR', name: 'cadu', q: 'medium', g: 'M', label: 'Cadu (Documentários & Retenção, PT-BR)', path: 'pt/pt_BR/cadu/medium/pt_BR-cadu-medium.onnx' },
  { code: 'pt_BR', name: 'jeff', q: 'medium', g: 'M', label: 'Jeff (Jovem Dinâmico TikTok, PT-BR)', path: 'pt/pt_BR/jeff/medium/pt_BR-jeff-medium.onnx' },
  { code: 'pt_BR', name: 'edresson', q: 'low', g: 'M', label: 'Edresson (Leve & Ágil, PT-BR)', path: 'pt/pt_BR/edresson/low/pt_BR-edresson-low.onnx' },
  { code: 'en_US', name: 'ryan', q: 'high', g: 'M', label: 'Ryan (Voz Épica Widescreen, EN-US)', path: 'en/en_US/ryan/high/en_US-ryan-high.onnx' },
  { code: 'en_US', name: 'amy', q: 'medium', g: 'F', label: 'Amy (Narradora Misteriosa, EN-US)', path: 'en/en_US/amy/medium/en_US-amy-medium.onnx' },
  { code: 'en_US', name: 'lessac', q: 'high', g: 'F', label: 'Lessac (Podcast Clean, EN-US)', path: 'en/en_US/lessac/high/en_US-lessac-high.onnx' }
];

const API_PROVIDERS = {
  groq: {
    name: 'Groq Cloud',
    url: 'https://api.groq.com/openai/v1/chat/completions',
    defaultModel: 'openai/gpt-oss-120b',
    models: [
      { id: 'openai/gpt-oss-120b', name: 'GPT OSS 120B (Grátis — 30 RPM)', free: true },
      { id: 'qwen/qwen3.8-27b', name: 'Qwen 3.8 27B (Grátis — 30 RPM)', free: true },
      { id: 'openai/gpt-oss-20b', name: 'GPT OSS 20B (Grátis)', free: true },
      { id: 'groq/compound', name: 'Groq Compound (Grátis — 30 RPM)', free: true }
    ],
    hint: 'Chave grátis em: console.groq.com/keys'
  },
  gemini: {
    name: 'Google Gemini',
    url: 'https://generativelanguage.googleapis.com/v1beta/models/',
    defaultModel: 'gemini-3.8-flash',
    models: [
      { id: 'gemini-3.8-flash', name: 'Gemini 3.8 Flash (Grátis)', free: true },
      { id: 'gemini-4-hydrogen', name: 'Gemini 4 Hydrogen (Grátis)', free: true },
      { id: 'gemini-3.6-flash', name: 'Gemini 3.6 Flash (Grátis)', free: true },
      { id: 'gemini-3.1-flash-lite', name: 'Gemini 3.1 Flash-Lite (Grátis)', free: true },
      { id: 'gemini-4-neon', name: 'Gemini 4 Neon (Pago)', free: false },
      { id: 'gemini-3.1-pro-preview', name: 'Gemini 3.1 Pro Preview (Pago)', free: false }
    ],
    hint: 'Chave grátis em: aistudio.google.com'
  },
  openai: {
    name: 'OpenAI',
    url: 'https://api.openai.com/v1/chat/completions',
    defaultModel: 'gpt-6.2-astra',
    models: [
      { id: 'gpt-6.2-astra', name: 'GPT-6.2 Astra (Frontier)', free: false },
      { id: 'gpt-6.2-sol', name: 'GPT-6.2 Sol (Rápido & Barato)', free: false },
      { id: 'gpt-6.1-terra', name: 'GPT-6.1 Terra (Balanceado)', free: false },
      { id: 'gpt-6-luna', name: 'GPT-6 Luna (Custo-benefício)', free: false },
      { id: 'gpt-4o-mini', name: 'GPT-4o Mini (Legado)', free: false }
    ],
    hint: 'Chave disponível em: platform.openai.com/api-keys'
  },
  anthropic: {
    name: 'Anthropic Claude',
    url: 'https://api.anthropic.com/v1/messages',
    defaultModel: 'claude-sonnet-5-5',
    models: [
      { id: 'claude-fable-5-2', name: 'Claude Fable 5.2 (Raciocínio Avançado)', free: false },
      { id: 'claude-opus-5-5', name: 'Claude Opus 5.5 (Agentic Longo)', free: false },
      { id: 'claude-sonnet-5-5', name: 'Claude Sonnet 5.5 (Melhor Custo-Benefício)', free: false },
      { id: 'claude-haiku-5-5', name: 'Claude Haiku 5.5 (Mais Rápido & Barato)', free: false }
    ],
    hint: 'Chave disponível em: console.anthropic.com'
  },
  deepseek: {
    name: 'DeepSeek',
    url: 'https://api.deepseek.com/chat/completions',
    defaultModel: 'deepseek-v4-pro',
    models: [
      { id: 'deepseek-v4-pro', name: 'DeepSeek V4 Pro (Raciocínio Poderoso)', free: false },
      { id: 'deepseek-flash', name: 'DeepSeek V4.1 Flash (Multimodal & Rápido)', free: false }
    ],
    hint: 'Chave disponível em: platform.deepseek.com'
  },
  openrouter: {
    name: 'OpenRouter',
    url: 'https://openrouter.ai/api/v1/chat/completions',
    defaultModel: 'google/gemma-4-31b-it:free',
    models: [
      { id: 'google/gemma-4-31b-it:free', name: 'Gemma 4 31B (Grátis — 262k ctx)', free: true },
      { id: 'liquid/lfm-3-1.7b:free', name: 'Liquid LFM 3 1.7B (Grátis)', free: true },
      { id: 'nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free', name: 'Nemotron 3 Nano 30B (Grátis)', free: true },
      { id: 'recursive/flint-v1.1:free', name: 'Flint 1.1 (Grátis — 262k ctx)', free: true },
      { id: 'baidu/ernie-5.5-flash-preview:free', name: 'ERNIE 5.5 Flash (Grátis)', free: true },
      { id: 'openrouter/free', name: 'OpenRouter Free Router (Auto)', free: true },
      { id: 'deepseek/deepseek-chat', name: 'DeepSeek V3 via OpenRouter', free: false }
    ],
    hint: 'Chave disponível em: openrouter.ai/keys'
  },
  ollama: {
    name: 'Ollama (Localhost)',
    url: 'http://localhost:11434/api/chat',
    defaultModel: 'llama3:latest',
    models: [
      { id: 'llama3:latest', name: 'Llama 3 (Local)', free: true },
      { id: 'mistral:latest', name: 'Mistral 7B (Local)', free: true },
      { id: 'qwen2.5:latest', name: 'Qwen 2.5 (Local)', free: true }
    ],
    hint: 'Inicie com: `ollama run llama3` na sua máquina'
  }
};

let worker = null, workerSeq = 0, pendingTasks = new Map();
function getWorker() {
  if (worker) return worker;
  const blob = new Blob(['(' + piperWorkerMain.toString() + ')()'], { type: 'text/javascript' });
  worker = new Worker(URL.createObjectURL(blob));
  worker.onmessage = (e) => {
    const { id, type, audio, sr, lens, text, value } = e.data;
    const task = pendingTasks.get(id);
    if (!task) return;
    if (type === 'progress') {
      updateProgress(text, value);
    } else if (type === 'done') {
      pendingTasks.delete(id);
      task.res({ audio, sr, lens });
    } else if (type === 'error') {
      pendingTasks.delete(id);
      task.rej(new Error(text));
    }
  };
  worker.onerror = (e) => { pendingTasks.forEach((t) => t.rej(new Error(e.message || 'falha no motor de voz'))); pendingTasks.clear(); worker = null; };
  return worker;
}

function askWorker(msg) {
  return new Promise((res, rej) => {
    const id = ++workerSeq;
    pendingTasks.set(id, { res, rej });
    getWorker().postMessage({ ...msg, id });
  });
}

async function masterAudio(pcmData, sr) {
  const ctx = new OfflineAudioContext(1, pcmData.length + Math.round(sr * 0.3), sr);
  const buf = ctx.createBuffer(1, pcmData.length, sr);
  buf.copyToChannel(pcmData, 0);
  const src = ctx.createBufferSource();
  src.buffer = buf;

  const bass = ctx.createBiquadFilter();
  bass.type = 'lowshelf';
  bass.frequency.value = 160;
  bass.gain.value = state.bass;

  const clarity = ctx.createBiquadFilter();
  clarity.type = 'peaking';
  clarity.frequency.value = 3200;
  clarity.gain.value = 2.5;

  const comp = ctx.createDynamicsCompressor();
  comp.threshold.value = -18 - (state.comp * 0.2);
  comp.ratio.value = 3 + (state.comp * 0.1);
  comp.attack.value = 0.003;
  comp.release.value = 0.15;

  src.connect(bass);
  bass.connect(clarity);
  clarity.connect(comp);
  comp.connect(ctx.destination);
  src.start();

  const rendered = await ctx.startRendering();
  return rendered.getChannelData(0);
}

async function callAiChat(prompt, systemInstruction) {
  const providerKey = state.activeProvider;
  const config = API_PROVIDERS[providerKey];
  const apiKey = state.apiKeys[providerKey];
  const model = state.selectedModels[providerKey] || config.defaultModel;

  if (!apiKey && providerKey !== 'ollama') {
    throw new Error(`Insira sua chave da API ${config.name} na aba IA, ou use Meu roteiro.`);
  }

  if (['groq', 'openai', 'deepseek', 'openrouter'].includes(providerKey)) {
    const res = await fetch(config.url, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'Authorization': `Bearer ${apiKey}`
      },
      body: JSON.stringify({
        model,
        messages: [
          { role: 'system', content: systemInstruction },
          { role: 'user', content: prompt }
        ],
        temperature: 0.7
      })
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.error?.message || `Erro HTTP ${res.status}`);
    }
    const data = await res.json();
    return data.choices[0].message.content.trim();
  }

  if (providerKey === 'gemini') {
    const url = `${config.url}${model}:generateContent?key=${apiKey}`;
    const res = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        contents: [{ role: 'user', parts: [{ text: `${systemInstruction}\n\nTema: ${prompt}` }] }]
      })
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.error?.message || `Erro Gemini ${res.status}`);
    }
    const data = await res.json();
    return data.candidates[0].content.parts[0].text.trim();
  }

  if (providerKey === 'anthropic') {
    const res = await fetch(config.url, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'x-api-key': apiKey,
        'anthropic-version': '2023-06-01',
        'anthropic-dangerous-direct-browser-access': 'true'
      },
      body: JSON.stringify({
        model,
        max_tokens: 4000,
        system: systemInstruction,
        messages: [{ role: 'user', content: prompt }]
      })
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.error?.message || `Erro Claude ${res.status}`);
    }
    const data = await res.json();
    return data.content.filter((c) => c.type === 'text').map((c) => c.text).join('').trim();
  }

  if (providerKey === 'ollama') {
    const res = await fetch(config.url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model,
        messages: [
          { role: 'system', content: systemInstruction },
          { role: 'user', content: prompt }
        ],
        stream: false
      })
    });
    if (!res.ok) throw new Error('Não foi possível conectar ao Ollama local.');
    const data = await res.json();
    return data.message.content.trim();
  }

  throw new Error('Provedor não suportado.');
}


/* ============================================================================
 * MOTOR DE ANIMAÇÃO: tudo é desenhado no canvas, então vai junto no download
 * ========================================================================== */
const $ = (s) => document.querySelector(s), $$ = (s) => [...document.querySelectorAll(s)];
const POSES = ['explicar','apontar','pensar','surpreso','comemorar','andar','acenar','dancar','sentar','triste','apresentar','contar','concordar','duvida'];
const BGS = ['sala','cidade','espaco','natureza','laboratorio','oceano','praia','neve','deserto','escola','palco','quarto','aurora','pordosol','doce','bolinhas','raios','matrix','estudio','noite'];
const LOOK_DEFAULT = { modelo:'r6', pele:'#ffcc99', camisa:'#2f7de1', detalhe:'#ffffff', calca:'#2b3348', sapato:'#1b1d27',
  roupa:'lisa', perna:'calca', cabelo:'topete', corCabelo:'#4a2c1d', chapeu:'nenhum', corChapeu:'#e5484d',
  oculos:'nenhum', rosto:'sorriso', olhos:'normal', bicho:'gato', cabeca:1, largura:1, contorno:1, tamanho:1, giro:0, sombra:'sim', extra:'nenhum', corExtra:'#e5484d', pernas:1, bracos:1, olhoTam:1, tinta:'#231b2b' };

const rect = (x,y,w,h,c) => { ctx.fillStyle = c; ctx.fillRect(x,y,w,h); };
const dot = (x,y,r,c) => { ctx.fillStyle = c; ctx.beginPath(); ctx.arc(x,y,Math.max(0,r),0,7); ctx.fill(); };
const oval = (x,y,rx,ry,c,rot=0) => { ctx.fillStyle = c; ctx.beginPath(); ctx.ellipse(x,y,Math.max(0,rx),Math.max(0,ry),rot,0,7); ctx.fill(); };
const line = (pts,w,c) => { ctx.strokeStyle = c; ctx.lineWidth = w; ctx.lineCap = ctx.lineJoin = 'round'; ctx.beginPath(); pts.forEach((p,i) => i ? ctx.lineTo(p[0],p[1]) : ctx.moveTo(p[0],p[1])); ctx.stroke(); };
const poly = (pts,fill,stroke,w) => { ctx.beginPath(); pts.forEach((p,i) => i ? ctx.lineTo(p[0],p[1]) : ctx.moveTo(p[0],p[1])); ctx.closePath(); if (fill) { ctx.fillStyle = fill; ctx.fill(); } if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = w; ctx.lineJoin = 'round'; ctx.stroke(); } };
const rrect = (x,y,w,h,r,fill,stroke,lw) => { ctx.beginPath(); ctx.roundRect(x,y,w,h,r); if (fill) { ctx.fillStyle = fill; ctx.fill(); } if (stroke && lw) { ctx.strokeStyle = stroke; ctx.lineWidth = lw; ctx.stroke(); } };
function shade(hex, k) {
  const n = parseInt(hex.slice(1,7), 16), f = (v) => Math.round(Math.max(0, Math.min(255, k <= 1 ? v*k : v + (255-v)*(k-1))));
  return '#' + [n>>16, n>>8&255, n&255].map((v) => f(v).toString(16).padStart(2,'0')).join('');
}

/* ---------- mini renderizador 3D ---------- */
const rX = (p,a) => { const c = Math.cos(a), s = Math.sin(a); return [p[0], p[1]*c - p[2]*s, p[1]*s + p[2]*c]; };
const rY = (p,a) => { const c = Math.cos(a), s = Math.sin(a); return [p[0]*c + p[2]*s, p[1], p[2]*c - p[0]*s]; };
const rZ = (p,a) => { const c = Math.cos(a), s = Math.sin(a); return [p[0]*c - p[1]*s, p[0]*s + p[1]*c, p[2]]; };
const add3 = (a,b) => [a[0]+b[0], a[1]+b[1], a[2]+b[2]], sub3 = (a,b) => [a[0]-b[0], a[1]-b[1], a[2]-b[2]];
const dot3 = (a,b) => a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
const cross = (a,b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
const unit = (a) => { const l = Math.hypot(...a) || 1; return a.map((v) => v/l); };
const LIGHT = unit([-.45,.65,.75]);
const CAM = [0,3.6,18];

function box(x0,x1,y0,y1,z0,z1) {
  const v = (i) => [i&1 ? x1 : x0, i&2 ? y1 : y0, i&4 ? z1 : z0];
  return [[4,5,7,6],[1,0,2,3],[5,1,3,7],[0,4,6,2],[6,7,3,2],[0,1,5,4]].map((f) => f.map(v));
}
/* bloco com cantos verticais chanfrados (sem emendas entre camisa e pele) */
function prism(x0,x1,y0,y1,z0,z1,b=.11) {
  const p = [[x0+b,z1],[x1-b,z1],[x1,z1-b],[x1,z0+b],[x1-b,z0],[x0+b,z0],[x0,z0+b],[x0,z1-b]];
  const F = p.map(([x,z],i) => { const [X,Z] = p[(i+1)%8], f = [[x,y0,z],[X,y0,Z],[X,y1,Z],[x,y1,z]]; f.soft = i%2 === 0 ? false : true; return f; });
  F.push(p.map(([x,z]) => [x,y1,z]), p.map(([x,z]) => [x,y0,z]).reverse());
  return F;
}
/* sólido de revolução: perfil = [[raio, altura], ...] de baixo para cima */
function lathe(prof, seg = 20, capTop = true, capBottom = true, from = 0, to = Math.PI*2) {
  const F = [], at = (r,y,a) => [Math.sin(a)*r, y, Math.cos(a)*r];
  for (let i = 0; i < seg; i++) {
    const a = from + (to-from)*i/seg, b = from + (to-from)*(i+1)/seg;
    for (let k = 0; k < prof.length-1; k++) { const [r0,y0] = prof[k], [r1,y1] = prof[k+1]; F.push([at(r0,y0,a), at(r0,y0,b), at(r1,y1,b), at(r1,y1,a)]); }
  }
  const ring = [...Array(seg)].map((_,i) => from + (to-from)*i/seg);
  if (capTop) { const [r,y] = prof[prof.length-1]; F.push(ring.map((a) => at(r,y,a))); }
  if (capBottom) { const [r,y] = prof[0]; F.push(ring.map((a) => at(r,y,a)).reverse()); }
  return F;
}

/* view: { cx, base, U, lift } */
const project = (p, v) => { const s = CAM[2]/(CAM[2]-p[2]); return [v.cx + p[0]*v.U*s, v.base - (p[1] + v.lift - p[2]*.16)*v.U*s]; };

function solid(faces, tf, color, v, opts = {}) {
  const list = [];
  for (const f of faces) {
    const w = f.map(tf);
    const n = unit(cross(sub3(w[1],w[0]), sub3(w[w.length-1],w[0])));
    const facing = dot3(n, sub3(CAM, w[0]));
    if (facing <= 0 && !opts.double) continue;
    const z = w.reduce((a,p) => a+p[2], 0)/w.length;
    list.push({ soft: f.soft, pts: w.map((p) => project(p,v)), z, k: .68 + .42*Math.max(0, dot3(facing > 0 ? n : n.map((q) => -q), LIGHT)) });
  }
  list.sort((a,b) => a.z - b.z);
  for (const q of list) {
    const c = shade(color, state.look.sombra === 'sim' ? q.k : 1);
    poly(q.pts, c, c, 1.2);
    if (opts.edge && !q.soft) poly(q.pts, null, '#14101c55', v.U*.022*state.look.contorno);
  }
}
function ball(c, r, color, tf, v) {
  const w = tf(c), [x,y] = project(w,v), R = r*v.U*CAM[2]/(CAM[2]-w[2]);
  const g = ctx.createRadialGradient(x-R*.3, y-R*.35, R*.1, x, y, R);
  g.addColorStop(0, shade(color,1.25)); g.addColorStop(.6, color); g.addColorStop(1, shade(color,.65));
  dot(x,y,R,g);
}

/* ---------- poses do R6: só 5 juntas, como no Roblox (pescoço, 2 ombros, 2 quadris) ---------- */
function r6Pose(pose, t) {
  const s = Math.sin(t*4), c = Math.cos(t*4), D = Math.PI/180;
  /* braço: [frente, abertura] em graus. perna: [frente, abertura] */
  const P = { ar:[s*2,3], al:[-s*2,3], lr:[0,0], ll:[0,0], head:[Math.sin(t*1.7)*3, Math.sin(t*.9)*7, 0], turn:0, lean:0 };
  if (pose === 'explicar') { P.ar = [48+s*16, 16+c*7]; P.al = [30-s*14, 14-c*5]; }
  if (pose === 'apontar') { P.ar = [18, 108+s*3]; P.al = [4,6]; P.turn = 8; P.head[1] = 16; }
  if (pose === 'pensar') { P.ar = [118+s*3, -30]; P.al = [8,5]; P.head = [8,-8,9]; }
  if (pose === 'surpreso') { P.ar = [62, 78+s*3]; P.al = [62, 78+s*3]; P.head = [-10,0,0]; }
  if (pose === 'comemorar') { P.ar = [6, 154+s*10]; P.al = [6, 154-s*10]; P.head = [-8, s*8, 0]; P.lr = [0,7]; P.ll = [0,7]; }
  if (pose === 'acenar') { P.ar = [8, 148+Math.sin(t*9)*20]; P.head = [0,0,-6]; }
  if (pose === 'andar') { const w = Math.sin(t*6); P.lr = [w*34,0]; P.ll = [-w*34,0]; P.ar = [-w*36,3]; P.al = [w*36,3]; }
  if (pose === 'dancar') { const w = Math.sin(t*5); P.ar = [20, 90+w*60]; P.al = [20, 90-w*60]; P.lr = [0, Math.max(0,w)*20]; P.ll = [0, Math.max(0,-w)*20]; P.turn = w*18; P.head = [0,0,w*10]; }
  if (pose === 'sentar') { P.lr = [90,4]; P.ll = [90,4]; P.ar = [36+s*8, 8]; P.al = [30, 8]; }
  if (pose === 'triste') { P.ar = [-4,1]; P.al = [-4,1]; P.head = [22,0,4]; P.lean = 5; }
  if (pose === 'comemorar') { P.ar = [165+s*10, -8]; P.al = [165-s*10, -8]; }
  if (pose === 'acenar') P.ar = [165, -16-Math.sin(t*9)*16];
  if (pose === 'dancar') { const w = Math.sin(t*5); P.ar = [90+w*75, 0]; P.al = [90-w*75, 0]; }
  if (pose === 'apresentar') { P.ar = [30, 65+s*12]; P.al = [8, 4]; P.turn = -10; }
  if (pose === 'contar') { P.ar = [85+(Math.floor(t*2)%3)*14, 6]; P.al = [50, 4]; }
  if (pose === 'concordar') { P.head = [8+Math.sin(t*7)*12, 0, 0]; P.ar = [25, 12]; }
  if (pose === 'duvida') { P.ar = [35, 40+s*6]; P.al = [35, 40+s*6]; P.head = [0, 0, 12]; }
  for (const k of ['ar','al']) P[k][1] = P[k][0] > 90 ? Math.min(0, P[k][1]) : Math.max(0, Math.min(90, P[k][1]));
  for (const k of ['lr','ll']) P[k][1] = Math.max(0, P[k][1]);
  for (const k of ['ar','al','lr','ll','head']) P[k] = P[k].map((a) => a*D);
  P.turn *= D; P.lean *= D;
  return P;
}

function r6(sc, t, mouth, view, logo) {
  const L = state.look, P = r6Pose(sc.pose, t);
  const yaw = L.giro*Math.PI/180 + Math.sin(t*.6)*.16 + P.turn;
  const root = (p) => rY(add3(rX(sub3(p,[0,2,0]), P.lean), [0,2,0]), yaw);
  /* frente/trás gira no pivô; abertura do braço gira no topo do ombro; perna sentada dobra na borda da frente */
  const joint = (pivot, rx, rz, side) => (p) => {
    const a = pivot[1] > 3 ? pivot : [0, 2, rx > 1 ? .5 : 0], b = pivot[1] > 3 ? [pivot[0], 4, 0] : pivot;
    const q = add3(rX(sub3(p,a), -rx), a);
    return add3(rZ(sub3(q,b), rz*side), b);
  };
  const limb = (j) => (p) => root(j(p));
  const arms = [['ar',1],['al',-1]].map(([k,side]) => ({ side, j: joint([side,3.5,0], P[k][0], P[k][1], side) }));
  const legs = [['lr',1],['ll',-1]].map(([k,side]) => ({ side, j: joint([0,2,0], P[k][0], P[k][1], side) }));
  /* pés sempre no chão: o ponto mais baixo das pernas encosta no piso */
  view.lift = 0;
  let low = Infinity;
  for (const g of legs) for (const f of box(g.side*.5-.49, g.side*.5+.49, 0, 2, -.5, .5)) for (const p of f) low = Math.min(low, g.j(p)[1]);
  view.lift = -low;

  const edge = L.contorno > 0;
  /* sombra no chão */
  const [sx,sy] = project([0,-view.lift,0], view);
  oval(sx, sy, view.U*1.9, view.U*.34, '#00000045');

  /* segmentos empilhados de um membro, desenhados na ordem certa para a câmera */
  const stack = (tf, x0, x1, parts) => {
    const o = tf([(x0+x1)/2,3,0]), up = unit(sub3(tf([(x0+x1)/2,4,0]), o));
    const camY = dot3(sub3(CAM,o), up);
    const ordered = camY > 0 ? parts : [...parts].reverse();
    for (const [y0,y1,color,inset] of ordered) solid(prism(x0+inset, x1-inset, y0, y1, -.5+inset, .5-inset), tf, color, view, { edge });
  };
  const sleeve = L.roupa === 'regata' ? 3.65 : L.roupa === 'lisa' || L.roupa === 'listrada' || L.roupa === 'icone' ? 3.05 : 2.45;
  const drawArm = (a) => {
    const x0 = a.side > 0 ? 1.01 : -2, x1 = a.side > 0 ? 2 : -1.01;
    stack(limb(a.j), x0, x1, [[2, sleeve, L.pele, .015], [sleeve, 4, L.camisa, 0]]);
  };
  const drawLeg = (g) => {
    const x0 = g.side > 0 ? .02 : -.99, x1 = g.side > 0 ? .99 : -.02;
    const knee = L.perna === 'shorts' ? 1.15 : .4;
    const parts = [[0,.4,L.sapato,0]];
    if (L.perna === 'shorts') parts.push([.4,knee,L.pele,.02]);
    parts.push([knee,2,L.calca,0]);
    stack(limb(g.j), x0, x1, parts);
  };
  const torso = () => {
    solid(prism(-1,1,2,4,-.5,.5), root, L.camisa, view, { edge });
    torsoDecals(root, view, logo);
    if (L.extra === 'cachecol') { solid(prism(-.72,.72,3.74,4.08,-.6,.62), root, L.corExtra, view, { edge }); solid(box(.2,.55,3.0,3.75,.52,.64), root, L.corExtra, view, { edge }); }
    if (L.extra === 'gravata') poly([[-.1,3.9],[.1,3.9],[.2,2.75],[0,2.5],[-.2,2.75]].map(([x,y]) => project(root([x,y,.52]),view)), L.corExtra);
  };
  const neck = (p) => root(add3(rZ(rY(rX(sub3(p,[0,4,0]), P.head[0]), P.head[1]), P.head[2]), [0,4,0]));

  const items = [{ z: root([0,3,0])[2], draw: torso }, { z: root([0,4.6,0])[2] + .35, draw: () => r6Head(neck, view, sc, t, mouth) }];
  for (const a of arms) items.push({ z: limb(a.j)([1.5*a.side,2.8,0])[2] - .05, draw: () => drawArm(a) });
  for (const g of legs) { const z = limb(g.j)([.5*g.side,.8,0])[2]; items.push({ z: z > .7 ? z : z - 3, draw: () => drawLeg(g) }); }
  if (L.cabelo === 'longo') items.push({ z:-9, draw: () => solid(box(-.96,.96,3.35,5.05,-.78,-.3), neck, L.corCabelo, view, { edge }) });
  if (L.extra === 'capa') items.push({ z:-10, draw: () => solid([[[-1.05,3.95,-.55],[1.05,3.95,-.55],[1.6,.7,-1.1],[-1.6,.7,-1.1]]], root, L.corExtra, view, { double:true, edge }) });
  items.sort((a,b) => a.z - b.z).forEach((i) => i.draw());
}

function torsoDecals(tf, v, logo) {
  const L = state.look;
  if (dot3(sub3(tf([0,3,1.5]), tf([0,3,.5])), sub3(CAM, tf([0,3,.5]))) <= 0) return;
  const F = (u,w) => project(tf([-.89+1.78*u, 4-2*w, .505]), v);
  const q = (pts, c) => poly(pts.map(([a,b]) => F(a,b)), c);
  if (L.roupa === 'listrada') for (let w = .16; w < .95; w += .26) q([[0,w],[1,w],[1,w+.12],[0,w+.12]], L.detalhe);
  if (L.roupa === 'jaqueta') { q([[.3,0],[.7,0],[.62,1],[.38,1]], L.detalhe); line([F(.3,0),F(.38,1)], v.U*.06, shade(L.camisa,.6)); line([F(.7,0),F(.62,1)], v.U*.06, shade(L.camisa,.6)); }
  if (L.roupa === 'terno') { q([[.3,0],[.7,0],[.5,.72]], '#f4f4f6'); q([[.46,.04],[.54,.04],[.58,.55],[.5,.66],[.42,.55]], L.detalhe); q([[.3,0],[.5,.72],[.36,.42],[.22,.3]], shade(L.camisa,.72)); q([[.7,0],[.5,.72],[.64,.42],[.78,.3]], shade(L.camisa,.72)); [.8,.92].forEach((w) => dot(...F(.5,w), v.U*.06, '#111')); }
  if (L.roupa === 'moletom') { q([[.2,.62],[.8,.62],[.86,.92],[.14,.92]], shade(L.camisa,.84)); line([F(.3,0),F(.5,.2),F(.7,0)], v.U*.14, shade(L.camisa,.75)); line([F(.42,.14),F(.4,.45)], v.U*.05, L.detalhe); line([F(.58,.14),F(.6,.45)], v.U*.05, L.detalhe); }
  if (L.roupa === 'regata') { q([[.28,0],[.72,0],[.62,.2],[.38,.2]], L.pele); }
  if (L.roupa === 'lisa') line([F(.34,.02),F(.5,.14),F(.66,.02)], v.U*.07, shade(L.camisa,.7));
  if (L.roupa === 'icone' && logo) {
    const a = F(.24,.2), b = F(.76,.2), c = F(.24,.72);
    ctx.save(); ctx.transform((b[0]-a[0])/100, (b[1]-a[1])/100, (c[0]-a[0])/100, (c[1]-a[1])/100, a[0], a[1]); ctx.drawImage(logo,0,0,100,100); ctx.restore();
  }
  if (L.perna !== 'shorts' || true) q([[0,.93],[1,.93],[1,1],[0,1]], shade(L.calca,.8));
}

function r6Head(tf, v, sc, t, mouth) {
  const L = state.look, edge = L.contorno > 0;
  const R = .66, hat = L.chapeu, hc = L.corCabelo;
  const front = (x, y, r = R+.012) => project(tf([x, y, Math.sqrt(Math.max(0, r*r - x*x))]), v);
  const ringFaces = (prof, color, top = true, bottom = false) => solid(lathe(prof, 22, top, bottom), tf, color, v);

  if (['longo','curto','topete','coque','rabo'].includes(L.cabelo)) solid(lathe([[.7,4.45],[.71,5.1]], 14, false, false, Math.PI*.55, Math.PI*1.45), tf, hc, v, { double:true });
  solid(lathe([[.46,4.0],[.62,4.07],[R,4.2],[R,5.05],[.62,5.18],[.46,5.25]], 22), tf, L.pele, v);
  if (edge) { const a = [], b = []; for (let i = 0; i <= 14; i++) { const g = -1.45 + 2.9*i/14; a.push(project(tf([Math.sin(g)*.62,4.07,Math.cos(g)*.62]),v)); } line(a, v.U*.03, '#00000030'); }

  /* rosto */
  const ink = '#1f1a22', U = v.U, blink = t % 3.4 < .12;
  const feature = (pts, w, c = ink) => line(pts.map(([x,y]) => front(x,y)), U*w, c);
  const disc = (cx, cy, rx, ry, c) => poly([...Array(16)].map((_,i) => front(cx + Math.cos(i/16*6.283)*rx, cy + Math.sin(i/16*6.283)*ry, R+.02)), c);
  const wide = sc.pose === 'surpreso' ? 1.3 : 1;
  for (const d of [-1,1]) {
    const ex = d*.23, ey = 4.74;
    if (blink || (L.rosto === 'piscada' && d > 0) || L.olhos === 'felizes') feature([[ex-.09,ey-.02],[ex,ey+(L.olhos === 'felizes' ? .08 : 0)],[ex+.09,ey-.02]], .055);
    else if (L.olhos === 'anime') { disc(ex,ey,.11*wide,.15*wide,'#fff'); disc(ex,ey-.01,.08*wide,.12*wide,'#3b4fd8'); disc(ex,ey-.02,.045,.07,ink); disc(ex-.03,ey+.05,.03,.035,'#fff'); }
    else if (L.olhos === 'grandes') { disc(ex,ey,.12*wide,.13*wide,'#fff'); disc(ex,ey,.06,.07,ink); }
    else disc(ex,ey,.065*wide,.11*wide,ink);
    const tilt = L.rosto === 'bravo' ? d*.08 : sc.pose === 'triste' ? -d*.05 : sc.pose === 'pensar' && d > 0 ? .07 : 0;
    feature([[ex-.11,4.95+tilt*d*-d],[ex+.11,4.95-tilt*d*-d]], .045, shade(hc,.6));
  }
  if (mouth > .08) { disc(0,4.4,.14,.04+mouth*.13,'#5c1a26'); if (mouth > .35) disc(0,4.36-mouth*.05,.09,.04,'#e8637a'); }
  else if (sc.pose === 'triste') feature([[-.18,4.35],[0,4.44],[.18,4.35]], .055);
  else if (sc.pose === 'surpreso') disc(0,4.4,.08,.1,'#5c1a26');
  else if (L.rosto === 'serio') feature([[-.16,4.42],[.16,4.42]], .055);
  else if (L.rosto === 'dentes') { poly([[-.22,4.48],[.22,4.48],[.14,4.34],[0,4.3],[-.14,4.34]].map(([x,y]) => front(x,y)), '#fff', ink, U*.045); }
  else feature([[-.22,4.48],[-.12,4.4],[0,4.37],[.12,4.4],[.22,4.48]], .055);
  if (L.rosto === 'corado') { disc(-.4,4.52,.1,.055,'#ff6f8c88'); disc(.4,4.52,.1,.055,'#ff6f8c88'); }

  faceFx(t, (x,y) => front(x*.66, 4.674 - y*.66, R+.03), U*.66);

  /* cabelo */
  const cap = [[.7,4.98],[.7,5.16],[.56,5.33],[.3,5.4]];
  if (['curto','topete','longo','coque','rabo'].includes(L.cabelo)) ringFaces(cap, hc);
  if (L.cabelo === 'longo') for (const d of [-1,1]) solid(box(d*.72-.11, d*.72+.11, 4.0, 5.05, -.2, .3), tf, hc, v, { edge });
  if (hat === 'nenhum') {
    if (L.cabelo === 'topete') solid(box(-.45,.5,5.22,5.55,.05,.68), (p) => tf(add3(rZ(sub3(p,[0,5.3,0]), .09), [0,5.3,0])), hc, v, { edge });
    if (L.cabelo === 'moicano') for (let i = 0; i < 6; i++) solid(box(-.13,.13,5.2,5.55+Math.sin(i/5*Math.PI)*.3,-.55+i*.2,-.32+i*.2), tf, hc, v, { edge });
    if (L.cabelo === 'coque') ball([0,5.55,-.25], .34, hc, tf, v);
  }
  if (L.cabelo === 'rabo') [[.62,4.9,-.35,.24],[.85,4.6,-.4,.24],[.95,4.25,-.4,.2],[.95,3.95,-.35,.14]].forEach(([x,y,z,r]) => ball([x,y,z], r, hc, tf, v));
  if (L.cabelo === 'cacheado') {
    const curls = [];
    for (let i = 0; i < 12; i++) { const a = i/12*6.283; curls.push([Math.sin(a)*.58, 5.12 + (Math.cos(a) < 0 ? -.18 : .06), Math.cos(a)*.58, .25]); }
    for (let i = 0; i < 6; i++) { const a = i/6*6.283; curls.push([Math.sin(a)*.3, 5.34, Math.cos(a)*.3, .27]); }
    curls.sort((a,b) => tf(a)[2] - tf(b)[2]).forEach(([x,y,z,r]) => { if (hat === 'nenhum' || y < 5.1) ball([x,y,z], r, hc, tf, v); });
  }

  if (hat === 'nenhum' && L.cabelo === 'afro') [[0,5.45,0,.55],[-.55,5.2,-.1,.45],[.55,5.2,-.1,.45],[0,5.15,-.55,.5],[-.3,5.45,.25,.38],[.3,5.45,.25,.38]].forEach(([x,y,z,r]) => ball([x,y,z], r, hc, tf, v));
  if (['espetado','afro'].includes(L.cabelo)) ringFaces(cap, hc);
  if (hat === 'nenhum' && L.cabelo === 'espetado') for (const [x,z] of [[-.35,.3],[0,.4],[.35,.3],[-.3,-.15],[.3,-.15],[0,0]]) solid(lathe([[.2,5.3],[.01,5.85]], 8), (p) => tf(add3(p,[x,0,z])), hc, v);

  /* óculos */
  if (['coracao','estrela'].includes(L.oculos)) for (const d of [-1,1]) poly(lens(L.oculos, d*.25, 4.74, .23).map(([x,y]) => project(tf([x,y,R+.08]),v)), L.oculos === 'coracao' ? '#ff4f7bdd' : '#ffd23fdd', '#14141c', U*.035);
  else if (L.oculos !== 'nenhum') {
    const frame = L.oculos === 'nerd' ? '#2a1a14' : L.oculos === 'redondo' ? '#c99a2e' : '#14141c';
    const gr = R + .07, g = (x,y) => front(x,y,gr);
    for (const d of [-1,1]) {
      const n = 20, shape = [...Array(n)].map((_,i) => {
        const a = i/n*6.283, c = Math.cos(a), s = Math.sin(a), sq = L.oculos === 'redondo' ? 1 : .55;
        return g(d*.25 + Math.sign(c)*Math.abs(c)**sq*.19, 4.74 + Math.sign(s)*Math.abs(s)**sq*(L.oculos === 'redondo' ? .19 : .14));
      });
      poly(shape, L.oculos === 'escuro' ? '#11131cee' : '#bfe6ff33', frame, U*(L.oculos === 'nerd' ? .09 : .05));
      if (L.oculos === 'escuro') line([g(d*.25-.1,4.79), g(d*.25-.02,4.82)], U*.04, '#ffffff99');
      line([g(d*.43,4.76), project(tf([d*.7,4.76,0]),v)], U*.05, frame);
    }
    line([g(-.07,4.77), g(0,4.8), g(.07,4.77)], U*.05, frame);
  }

  /* chapéus e acessórios */
  const c = L.corChapeu;
  if (hat === 'bone') {
    ringFaces([[.71,5.0],[.7,5.2],[.52,5.45],[.22,5.55]], c);
    const brim = [...Array(9)].map((_,i) => { const a = -.9 + 1.8*i/8; return [Math.sin(a)*1.12, 5.02, Math.cos(a)*1.12]; });
    const inner = [...Array(9)].map((_,i) => { const a = .9 - 1.8*i/8; return [Math.sin(a)*.68, 5.08, Math.cos(a)*.68]; });
    solid([[...brim, ...inner]], tf, shade(c,.82), v, { double:true, edge });
    ball([0,5.57,0], .08, shade(c,.7), tf, v);
  }
  if (hat === 'cartola') { ringFaces([[1.0,5.08],[1.0,5.18]], c); ringFaces([[.6,5.18],[.64,6.15]], c); ringFaces([[.615,5.19],[.625,5.42]], '#f4c430', false); }
  if (hat === 'gorro') { ringFaces([[.72,4.99],[.72,5.2]], shade(c,.75), false); ringFaces([[.69,5.2],[.6,5.5],[.36,5.72],[.1,5.8]], c); ball([0,5.92,0], .2, '#f5f5f5', tf, v); }
  if (hat === 'festa') { ringFaces([[.5,5.18],[.04,6.25]], c); ball([0,6.28,0], .14, '#ffffff', tf, v); }
  if (hat === 'chef') { ringFaces([[.66,5.08],[.66,5.55]], '#f4f4f6'); ball([0,5.8,0], .62, '#ffffff', tf, v); }
  if (hat === 'capacete') { ringFaces([[.82,4.98],[.8,5.25],[.62,5.52],[.3,5.66]], c); ringFaces([[.9,4.94],[.9,5.02]], shade(c,.7)); }
  if (hat === 'palha') { ringFaces([[1.25,5.06],[1.22,5.13]], '#e2b65c'); ringFaces([[.66,5.13],[.58,5.6],[.4,5.7]], '#ecc572'); ringFaces([[.668,5.14],[.645,5.3]], c, false); }
  if (hat === 'coroa') {
    ringFaces([[.58,5.2],[.66,5.5]], '#ffcb2e', false);
    const tips = [...Array(8)].map((_,i) => { const a = i/8*6.283; return { a, z: tf([Math.sin(a),5.5,Math.cos(a)])[2] }; }).sort((x,y) => x.z - y.z);
    for (const { a } of tips) { const p = (da, y) => [Math.sin(a+da)*.66, y, Math.cos(a+da)*.66]; solid([[p(-.3,5.48), p(.3,5.48), p(0,5.9)]], tf, '#ffcb2e', v, { double:true, edge }); ball(p(0,5.9), .07, c, tf, v); }
  }
  if (hat === 'fones') {
    line([...Array(17)].map((_,i) => { const a = Math.PI*i/16; return project(tf([Math.cos(a)*.82, 4.78+Math.sin(a)*.75, 0]), v); }), U*.14, '#22242f');
    for (const d of [-1,1]) solid(box(d*.76-.14, d*.76+.14, 4.45, 5.05, -.26, .26), tf, c, v, { edge });
  }
}

/* ---------- personagens 2D ---------- */
function pose2d(pose, t) {
  const s = Math.sin(t*4);
  /* [ombro, cotovelo] em graus: 0 = para baixo, positivo = para fora */
  const P = { ar:[16+s*3,8], al:[16-s*3,8], lr:[6,0], ll:[6,0], head:0 };
  if (pose === 'explicar') { P.ar = [34+s*10, 70+s*20]; P.al = [30-s*8, 55-s*15]; }
  if (pose === 'apontar') { P.ar = [102+s*3, 6]; P.head = 5; }
  if (pose === 'pensar') { P.ar = [32, 122+s*4]; P.head = 9; }
  if (pose === 'surpreso') { P.ar = [62, 100]; P.al = [62, 100]; }
  if (pose === 'comemorar') { P.ar = [140+s*14, 20]; P.al = [140-s*14, 20]; P.lr = [16,0]; P.ll = [16,0]; }
  if (pose === 'acenar') { P.ar = [112, 45+Math.sin(t*9)*28]; P.head = -5; }
  if (pose === 'andar') { const w = Math.sin(t*6); P.lr = [w*24, -Math.max(0,w)*20]; P.ll = [w*24, Math.max(0,-w)*20]; P.ar = [16+w*20,14]; P.al = [16-w*20,14]; }
  if (pose === 'dancar') { const w = Math.sin(t*5); P.ar = [95+w*55, 30]; P.al = [95-w*55, 30]; P.lr = [8+Math.max(0,w)*18, 0]; P.ll = [8+Math.max(0,-w)*18, 0]; P.head = w*9; }
  if (pose === 'sentar') { P.lr = [78,-76]; P.ll = [78,-76]; P.ar = [28,40]; P.al = [28,40]; }
  if (pose === 'triste') { P.ar = [6,0]; P.al = [6,0]; P.head = 12; }
  if (pose === 'apresentar') { P.ar = [75+s*10, 15]; }
  if (pose === 'contar') { P.ar = [60, 80+(Math.floor(t*2)%3)*22]; }
  if (pose === 'concordar') { P.head = Math.sin(t*7)*8; P.ar = [35, 60]; }
  if (pose === 'duvida') { P.ar = [55, 65+s*8]; P.al = [55, 65+s*8]; P.head = 10; }
  return P;
}

function char2d(sc, t, mouth, view, logo) {
  const L = state.look, st = state.style, stick = ['palito','lousa','neon'].includes(st);
  const U = view.U*1.05, P = pose2d(sc.pose, t), D = Math.PI/180;
  const chibi = st === 'chibi', animal = st === 'bicho', robot = st === 'robo';
  const legLen = (chibi ? .72 : 1.05)*U*L.pernas, torsoH = (chibi ? 1.35 : 1.85)*U, torsoW = (chibi ? 1.55 : 1.7)*U*L.largura;
  const armLen = (chibi ? .72 : .95)*U*L.bracos, headR = (chibi ? 1.45 : .98)*U*L.cabeca;
  const ink = st === 'neon' ? '#3df5ff' : st === 'lousa' ? '#1d1d24' : L.tinta;
  const lw = stick ? U*.17 : U*.11*L.contorno;
  const chain = (ox, oy, a1, a2, len, side) => {
    const e = [ox + Math.sin(a1*D)*len*side, oy + Math.cos(a1*D)*len];
    return [[ox,oy], e, [e[0] + Math.sin((a1+a2)*D)*len*side, e[1] + Math.cos((a1+a2)*D)*len]];
  };
  const hipW = stick ? U*.08 : torsoW*.24;
  const rawLegs = [[1,P.lr],[-1,P.ll]].map(([d,a]) => chain(d*hipW, 0, a[0], a[1], legLen, d));
  const drop = Math.max(...rawLegs.map((l) => Math.max(l[1][1], l[2][1])));
  const cx = view.cx, hipY = view.base - drop - U*.14;
  const at = (p) => [cx + p[0], hipY + p[1]];
  oval(cx, view.base, U*1.6, U*.26, '#00000040');
  if (st === 'neon') { ctx.shadowColor = ink; ctx.shadowBlur = U*.35; }

  const limb = (pts, w, color) => {
    if (stick) return line(pts, lw, ink);
    if (lw) line(pts, w + lw*1.6, ink);
    line(pts, w, color);
  };
  const leftover = (a, b, k) => [a[0]+(b[0]-a[0])*k, a[1]+(b[1]-a[1])*k];
  const legW = (chibi ? .5 : .52)*U, armW = (chibi ? .4 : .4)*U;
  rawLegs.forEach((l) => {
    const p = l.map(at);
    if (L.perna === 'shorts' && !stick && !robot) { limb(p, legW*.82, L.pele); line([p[0], leftover(p[0],p[1],.75)], legW, L.calca); }
    else limb(p, legW, robot ? '#9aa6bd' : L.calca);
    const dir = p[2][0] >= cx ? 1 : -1;
    if (stick) line([p[2], [p[2][0]+dir*U*.3, p[2][1]]], lw, ink);
    else rrect(p[2][0] - U*.3 + dir*U*.1, p[2][1] - U*.16, U*.6, U*.32, U*.16, L.sapato, ink, lw*.8);
  });
  if (animal) { const w = Math.sin(t*3)*U*.25; const tail = [at([torsoW*.35,-U*.3]), at([torsoW*.8+w*.3,-U*.5]), at([torsoW*.85+w,-U*1.3])]; if (L.bicho === 'coelho') dot(...at([torsoW*.52,-U*.35]), U*.28, '#fff'); else if (L.bicho !== 'urso') limb(tail, U*.26, L.pele); }

  const sy = -torsoH + U*.3;
  const arms = [[1,P.ar],[-1,P.al]].map(([d,a]) => chain(d*(stick ? U*.04 : torsoW*.48), sy, a[0], a[1], armLen, d).map(at));
  const drawArm = (p) => {
    if (stick) { limb(p, armW, ink); return dot(...p[2], lw*.8, ink); }
    limb(p, armW, robot ? '#9aa6bd' : L.pele);
    const sleeve = L.roupa === 'regata' || robot ? null : ['lisa','listrada','icone'].includes(L.roupa) ? [p[0], leftover(p[0],p[1],.7)] : [p[0], p[1], leftover(p[1],p[2],.7)];
    if (sleeve) line(sleeve, armW*1.08, L.camisa);
    dot(...p[2], armW*.62, robot ? '#c7cfe0' : L.pele); if (lw) { ctx.strokeStyle = ink; ctx.lineWidth = lw*.7; ctx.stroke(); }
  };
  if (L.extra === 'capa') poly([at([-torsoW*.4,sy]), at([torsoW*.4,sy]), at([torsoW*.8+Math.sin(t*3)*U*.1,legLen*.6]), at([-torsoW*.8,legLen*.6])], L.corExtra, ink, lw);
  const back = sc.pose !== 'pensar';
  if (back) arms.forEach(drawArm);

  if (stick) line([at([0,0]), at([0,-torsoH])], lw, ink);
  else {
    const x = cx - torsoW/2, y = hipY - torsoH, col = robot ? '#c7cfe0' : L.camisa;
    ctx.save();
    rrect(x, y, torsoW, torsoH + U*.12, robot ? U*.18 : [torsoW*.38, torsoW*.38, U*.28, U*.28], col);
    ctx.clip();
    if (L.sombra === 'sim') rect(x + torsoW*.7, y, torsoW*.3, torsoH*1.2, '#0000001e');
    if (robot) { rrect(x+torsoW*.18, y+torsoH*.22, torsoW*.64, torsoH*.42, U*.12, L.camisa, ink, lw*.7); ['#ff5d6c','#ffd23f','#4ade80'].forEach((c,i) => dot(x+torsoW*(.3+i*.2), y+torsoH*.78, U*.1, c)); }
    else {
      if (L.roupa === 'listrada') for (let k = .12; k < .9; k += .24) rect(x, y+torsoH*k, torsoW, torsoH*.11, L.detalhe);
      if (L.roupa === 'jaqueta') poly([[cx-torsoW*.2,y],[cx+torsoW*.2,y],[cx+torsoW*.1,y+torsoH],[cx-torsoW*.1,y+torsoH]], L.detalhe, ink, lw*.5);
      if (L.roupa === 'terno') { poly([[cx-torsoW*.24,y],[cx+torsoW*.24,y],[cx,y+torsoH*.7]], '#f4f4f6', ink, lw*.5); poly([[cx-U*.09,y+U*.1],[cx+U*.09,y+U*.1],[cx+U*.14,y+torsoH*.5],[cx,y+torsoH*.62],[cx-U*.14,y+torsoH*.5]], L.detalhe); }
      if (L.roupa === 'moletom') { rrect(x+torsoW*.2, y+torsoH*.6, torsoW*.6, torsoH*.28, U*.12, shade(L.camisa,.84)); line([[cx-U*.15,y+U*.25],[cx-U*.18,y+U*.75]], U*.06, L.detalhe); line([[cx+U*.15,y+U*.25],[cx+U*.18,y+U*.75]], U*.06, L.detalhe); }
      if (L.roupa === 'icone' && logo) ctx.drawImage(logo, cx-U*.45, y+torsoH*.24, U*.9, U*.9);
      rect(x, y+torsoH*.86, torsoW, torsoH*.3, L.calca);
    }
    ctx.restore();
    rrect(x, y, torsoW, torsoH + U*.12, robot ? U*.18 : [torsoW*.38, torsoW*.38, U*.28, U*.28], null, ink, lw);
  }

  if (L.extra === 'gravata') poly([at([-U*.1,-torsoH+U*.1]), at([U*.1,-torsoH+U*.1]), at([U*.18,-torsoH*.4]), at([0,-torsoH*.25]), at([-U*.18,-torsoH*.4])], L.corExtra, ink, lw*.5);
  if (L.extra === 'cachecol') { rrect(cx-torsoW*.36, hipY-torsoH-U*.08, torsoW*.72, U*.34, U*.17, L.corExtra, ink, lw*.7); rrect(cx+U*.12, hipY-torsoH+U*.2, U*.28, U*.7, U*.1, L.corExtra, ink, lw*.7); }
  ctx.save();
  ctx.translate(cx, hipY - torsoH); ctx.rotate(P.head*D); ctx.translate(0, -headR*.82);
  head2d(headR, sc, t, mouth, { stick, animal, robot, ink, lw });
  ctx.restore();
  if (!back) arms.forEach(drawArm);
  ctx.shadowBlur = 0;
}

/* contorno das lentes divertidas; y para cima */
const lens = (kind, x, y, r) => [...Array(20)].map((_,i) => {
  const a = i/20*Math.PI*2;
  if (kind === 'estrela') { const k = i%4 === 0 ? 1.15 : i%2 ? .75 : .55; return [x + Math.sin(a)*r*k, y + Math.cos(a)*r*k]; }
  return [x + Math.sin(a)**3*r, y + (13*Math.cos(a)-5*Math.cos(2*a)-2*Math.cos(3*a)-Math.cos(4*a))/16*r];
});

function faceFx(t, at, k) {
  const e = state.look.rosto, pl = (pts,c) => poly(pts.map(([x,y]) => at(x,y)), c);
  for (const d of [-1,1]) {
    if (e === 'apaixonado' || e === 'uau') pl(lens(e === 'uau' ? 'estrela' : 'coracao', d*.35, .1, .22).map(([x,y]) => [x,-y]), e === 'uau' ? '#ffd23f' : '#ff3b6b');
    if (e === 'chorando') { const y = .08 + (t*.8 % .4); pl([[d*.4,y],[d*.46,y+.14],[d*.4,y+.2],[d*.34,y+.14]], '#4fc3ff'); }
  }
  if (e === 'lingua') pl([[-.1,.46],[.1,.46],[.08,.62],[0,.67],[-.08,.62]], '#ff6f8c');
  if (e === 'sonolento') { const y = -.7 - (t*.4 % .3); line([[.55,y],[.8,y],[.55,y+.22],[.8,y+.22]].map(([x,a]) => at(x,a)), k*.05, '#4fc3ff'); }
}
/* cabeça 2D desenhada em volta de (0,0) */
function head2d(r, sc, t, mouth, o) {
  const L = state.look, { stick, animal, robot, ink, lw } = o;
  const skin = robot ? '#c7cfe0' : stick ? (state.style === 'neon' ? '#0c0620' : '#fff') : L.pele;
  const hc = L.corCabelo, hat = animal && L.chapeu === 'fones' ? 'fones' : L.chapeu;
  const shape = (pts, fill, w = lw) => poly(pts.map(([x,y]) => [x*r,y*r]), fill, ink, w);
  const blob = (x,y,rx,ry,fill,rot=0,w=lw) => { oval(x*r,y*r,rx*r,ry*r,fill,rot); if (w) { ctx.strokeStyle = ink; ctx.lineWidth = w; ctx.stroke(); } };
  const hairOk = !robot && !animal && !stick || (stick && L.cabelo !== 'curto');

  if (hairOk && L.cabelo === 'longo') shape([[-1.12,0],[-.9,-.9],[0,-1.18],[.9,-.9],[1.12,0],[1.2,1.25],[.55,1.1],[-.55,1.1],[-1.2,1.25]], hc);
  if (hairOk && L.cabelo === 'rabo') blob(1.05,.15,.36,.8,hc,-.35);
  if (hairOk && L.cabelo === 'coque' && hat === 'nenhum') blob(0,-1.15,.45,.42,hc);
  if (animal) {
    for (const d of [-1,1]) {
      if (L.bicho === 'coelho') { blob(d*.45,-1.35,.25,.75,skin,d*.18); blob(d*.45,-1.3,.12,.52,'#ffb3c1',d*.18,0); }
      else if (L.bicho === 'urso' || L.bicho === 'panda') { blob(d*.72,-.72,.36,.36,L.bicho === 'panda' ? '#2b2b33' : skin); blob(d*.72,-.72,.18,.18,'#ffb3c1',0,0); }
      else if (L.bicho === 'cachorro') { blob(d*.98,-.15,.32,.7,shade(skin,.72),-d*.35); }
      else { shape([[d*.3,-.85],[d*.95,-1.35],[d*.95,-.35]], skin); shape([[d*.52,-.83],[d*.84,-1.1],[d*.84,-.62]], '#ffb3c1', 0); }
    }
  }
  if (robot) {
    line([[0,-r*.9],[0,-r*1.35]], Math.max(lw,r*.07), ink); blob(0,-1.42,.15,.15,Math.sin(t*6) > 0 ? '#ff5d6c' : '#ffd23f');
    for (const d of [-1,1]) rrect(d*r*1.05 - r*.12, -r*.3, r*.24, r*.6, r*.08, '#9aa6bd', ink, lw);
    rrect(-r, -r*.92, r*2, r*1.84, r*.38, skin, ink, lw);
    rrect(-r*.76, -r*.55, r*1.52, r*1.1, r*.24, '#10162c', ink, lw*.6);
  } else {
    dot(0,0,r,skin);
    if (L.sombra === 'sim' && !stick) { ctx.save(); ctx.beginPath(); ctx.arc(0,0,r,0,7); ctx.clip(); ctx.fillStyle = '#0000001a'; ctx.beginPath(); ctx.rect(-r,-r,r*2,r*2); ctx.arc(-r*.2,-r*.22,r*1.03,0,7,true); ctx.fill('evenodd'); ctx.restore(); }
    if (lw) { ctx.beginPath(); ctx.arc(0,0,r,0,7); ctx.strokeStyle = ink; ctx.lineWidth = lw; ctx.stroke(); }
  }
  if (animal && L.bicho === 'panda') for (const d of [-1,1]) blob(d*.36,-.08,.26,.32,'#2b2b33',d*.5,0);
  if (animal) blob(0,.38,.48,.34,shade(skin,1.45),0,0);

  /* rosto */
  const eye = robot ? '#3df5ff' : state.style === 'neon' ? ink : '#1f1a22';
  const blink = (t+1) % 3.4 < .12, wide = sc.pose === 'surpreso' ? 1.3 : 1;
  const stroke = (pts, w = .075, c = eye) => line(pts.map(([x,y]) => [x*r,y*r]), Math.max(2,w*r), c);
  for (const d of [-1,1]) {
    const x = d*.35, y = -.1;
    if (blink || L.olhos === 'felizes' || (L.rosto === 'piscada' && d > 0)) stroke([[x-.13,y],[x,y-(L.olhos === 'felizes' ? .12 : 0)],[x+.13,y]]);
    else if (L.olhos === 'anime' && !robot) { blob(x,y,.18*wide,.25*wide,'#fff',0,lw*.5); blob(x,y+.02,.13*wide,.2*wide,'#3b4fd8',0,0); blob(x,y+.05,.08,.12,'#14141c',0,0); blob(x-.05,y-.08,.05,.06,'#fff',0,0); }
    else if (L.olhos === 'grandes' && !robot) { blob(x,y,.2*wide,.22*wide,'#fff',0,lw*.5); blob(x,y,.09,.1,eye,0,0); }
    else oval(x*r, y*r, r*.09*wide*L.olhoTam, r*.14*wide*L.olhoTam, eye);
    const tilt = L.rosto === 'bravo' ? d*.14 : sc.pose === 'triste' ? -d*.08 : sc.pose === 'pensar' && d > 0 ? -.1 : 0;
    if (!robot) stroke([[x-.15,-.45+tilt],[x+.15,-.45-tilt]], .06);
  }
  if (animal) { blob(0,.2,.11,.08,'#3a2430',0,0); stroke([[0,.26],[0,.34]], .04); if (L.bicho === 'gato') for (const d of [-1,1]) { stroke([[d*.5,.25],[d*1.15,.16]], .025); stroke([[d*.5,.38],[d*1.15,.44]], .025); } }
  const my = animal ? .46 : .38;
  if (mouth > .08) { blob(0,my,.2,.05+mouth*.2,robot ? eye : '#5c1a26',0,0); }
  else if (sc.pose === 'triste') stroke([[-.22,my+.08],[0,my-.04],[.22,my+.08]]);
  else if (sc.pose === 'surpreso') blob(0,my,.11,.14,robot ? eye : '#5c1a26',0,0);
  else if (L.rosto === 'serio') stroke([[-.2,my],[.2,my]]);
  else if (L.rosto === 'dentes' && !robot) shape([[-.28,my-.08],[.28,my-.08],[.17,my+.12],[0,my+.16],[-.17,my+.12]], '#fff', Math.max(2,r*.05));
  else stroke([[-.26,my-.04],[-.13,my+.07],[0,my+.1],[.13,my+.07],[.26,my-.04]]);
  if (L.rosto === 'corado' && !robot) { oval(-r*.6,r*.24,r*.16,r*.1,'#ff6f8c88'); oval(r*.6,r*.24,r*.16,r*.1,'#ff6f8c88'); }

  faceFx(t, (x,y) => [x*r,y*r], r);

  /* cabelo da frente */
  if (hairOk) {
    const dome = () => { ctx.beginPath(); ctx.arc(0,0,r*1.06,Math.PI*1.05,Math.PI*1.95); ctx.quadraticCurveTo(r*.35,-r*.5,-r*.98,-r*.25); ctx.closePath(); ctx.fillStyle = hc; ctx.fill(); if (lw) { ctx.strokeStyle = ink; ctx.lineWidth = lw; ctx.stroke(); } };
    if (['curto','topete','longo','rabo','coque'].includes(L.cabelo)) dome();
    if (hat === 'nenhum') {
      if (L.cabelo === 'topete') shape([[-.55,-.9],[-.3,-1.35],[.2,-1.55],[.75,-1.3],[.5,-1.15],[.8,-.75],[.1,-.85]], hc);
      if (L.cabelo === 'moicano') shape([[-.25,-.95],[-.35,-1.5],[-.05,-1.25],[0,-1.75],[.2,-1.3],[.45,-1.55],[.32,-.92]], hc);
    }
    if (['espetado','afro'].includes(L.cabelo)) dome();
    if (hat === 'nenhum' && L.cabelo === 'espetado') shape([[-.9,-.55],[-1,-1.25],[-.55,-1.05],[-.4,-1.55],[0,-1.15],[.35,-1.6],[.55,-1.05],[1,-1.3],[.9,-.55],[0,-.9]], hc);
    if (hat === 'nenhum' && L.cabelo === 'afro') for (let i = 0; i < 7; i++) { const a = Math.PI*(1 + i/6); blob(Math.cos(a)*.85, Math.sin(a)*.95, .48, .48, hc, 0, 0); }
    if (L.cabelo === 'cacheado') for (let i = 0; i < 9; i++) { const a = Math.PI*(1 + i/8); blob(Math.cos(a)*.93, Math.sin(a)*.93, .32, .32, hc); }
  }
  if (['coracao','estrela'].includes(L.oculos)) for (const d of [-1,1]) shape(lens(L.oculos, d*.36, .1, .31).map(([x,y]) => [x,-y]), L.oculos === 'coracao' ? '#ff4f7bdd' : '#ffd23fdd', r*.05);
  else if (L.oculos !== 'nenhum') {
    const frame = L.oculos === 'nerd' ? '#2a1a14' : L.oculos === 'redondo' ? '#c99a2e' : '#14141c';
    const w = r*(L.oculos === 'nerd' ? .11 : .065);
    for (const d of [-1,1]) {
      if (L.oculos === 'redondo') { ctx.beginPath(); ctx.arc(d*r*.36,-r*.1,r*.27,0,7); ctx.fillStyle = '#bfe6ff33'; ctx.fill(); ctx.strokeStyle = frame; ctx.lineWidth = w; ctx.stroke(); }
      else rrect(d*r*.36 - r*.28, -r*.3, r*.56, r*.4, r*.1, L.oculos === 'escuro' ? '#11131cee' : '#bfe6ff33', frame, w);
      line([[d*r*.63,-r*.14],[d*r*.98,-r*.18]], w, frame);
    }
    line([[-r*.09,-r*.14],[r*.09,-r*.14]], w, frame);
  }
  const c = L.corChapeu;
  if (hat === 'bone') { ctx.beginPath(); ctx.arc(0,-r*.42,r*.94,Math.PI,0); ctx.closePath(); ctx.fillStyle = c; ctx.fill(); ctx.strokeStyle = ink; ctx.lineWidth = lw || 1; ctx.stroke(); rrect(-r*.15,-r*.55,r*1.55,r*.24,r*.12,shade(c,.8),ink,lw); blob(0,-1.38,.1,.08,shade(c,.7)); }
  if (hat === 'cartola') { rrect(-r*.68,-r*2.02,r*1.36,r*1.3,r*.1,c,ink,lw); rect(-r*.68,-r*1.06,r*1.36,r*.22,'#f4c430'); rrect(-r*1.15,-r*.86,r*2.3,r*.22,r*.11,c,ink,lw); }
  if (hat === 'gorro') { ctx.beginPath(); ctx.arc(0,-r*.45,r*.98,Math.PI,0); ctx.closePath(); ctx.fillStyle = c; ctx.fill(); ctx.strokeStyle = ink; ctx.lineWidth = lw || 1; ctx.stroke(); rrect(-r*1.03,-r*.66,r*2.06,r*.32,r*.14,shade(c,.75),ink,lw); blob(0,-1.52,.24,.24,'#f5f5f5'); }
  if (hat === 'festa') { shape([[-.55,-.82],[0,-2.1],[.55,-.82]], c); blob(0,-2.12,.16,.16,'#fff'); }
  if (hat === 'chef') { for (const [x,y] of [[-.45,-1.5],[.45,-1.5],[0,-1.7]]) blob(x,y,.45,.45,'#fff'); rrect(-r*.65,-r*1.4,r*1.3,r*.65,r*.1,'#f4f4f6',ink,lw); }
  if (hat === 'capacete') { ctx.beginPath(); ctx.arc(0,-r*.3,r*1.12,Math.PI,0); ctx.closePath(); ctx.fillStyle = c; ctx.fill(); ctx.strokeStyle = ink; ctx.lineWidth = lw || 1; ctx.stroke(); rrect(-r*1.22,-r*.42,r*2.44,r*.18,r*.09,shade(c,.75),ink,lw*.7); }
  if (hat === 'palha') { blob(0,-.66,1.55,.26,'#e2b65c'); shape([[-.72,-.72],[-.58,-1.38],[.58,-1.38],[.72,-.72]], '#ecc572'); rect(-r*.69,-r*.94,r*1.38,r*.18,c); }
  if (hat === 'coroa') { shape([[-.68,-.72],[-.82,-1.5],[-.38,-1.12],[0,-1.68],[.38,-1.12],[.82,-1.5],[.68,-.72]], '#ffcb2e'); [[-.82,-1.5],[0,-1.68],[.82,-1.5]].forEach(([x,y]) => blob(x,y,.1,.1,c)); }
  if (hat === 'fones') { ctx.beginPath(); ctx.arc(0,0,r*1.14,Math.PI,0); ctx.strokeStyle = '#22242f'; ctx.lineWidth = r*.16; ctx.stroke(); for (const d of [-1,1]) rrect(d*r*1.1 - r*.2, -r*.32, r*.4, r*.64, r*.16, c, ink, lw); }
}
/* ============================================================================
 * ESTADO
 * ========================================================================== */
const state = { mode:'ia', style:'r6', aspect:'9:16', res:720, speed:1.05, pitch:0, noise:.67, pause:250, bass:3, comp:45,
  music:'suspense', voice:BASE_VOICES[0].path, cap:'#ffffff', hl:'#ffd23f', wm:'@vidmaker', legenda:'sim',
  bgSource:'openverse', iconSet:'fluent-emoji-flat', iconOn:'sim', pixabayKey:'', polliKey:'',
  look:{ ...LOOK_DEFAULT }, activeProvider:'groq', apiKeys:{}, selectedModels:{} };
let scenes = [], audio = null, sr = 22050, buffer = null, actx, source, startedAt = 0, offset = 0, playing = false, raf, recording = false, job = 0;
const cv = $('#cv'), ctx = cv.getContext('2d');

/* ============================================================================
 * ÍCONES (API Iconify, sem chave)
 * ========================================================================== */
const ICONIFY = 'https://api.iconify.design';
const ICON_SETS = { 'fluent-emoji-flat':'Fluent (colorido)', noto:'Noto (cartoon)', twemoji:'Twemoji', openmoji:'OpenMoji (traço)', 'streamline-emojis':'Streamline', ph:'Phosphor (simples)' };
const iconImgs = new Map(), iconIds = new Map();

async function fetchTimeout(url, ms = 12000) {
  const c = new AbortController(), t = setTimeout(() => c.abort(), ms);
  try { const r = await fetch(url, { signal:c.signal }); if (!r.ok) throw new Error('HTTP ' + r.status); return r; }
  finally { clearTimeout(t); }
}
async function searchIcons(q, set = state.iconSet, limit = 32) {
  const get = async (prefixes) => (await (await fetchTimeout(`${ICONIFY}/search?query=${encodeURIComponent(q)}&limit=${limit}&prefixes=${prefixes}`)).json()).icons || [];
  const first = await get(set);
  return first.length ? first : get(Object.keys(ICON_SETS).join(','));
}
function loadIcon(id) {
  if (!iconImgs.has(id)) iconImgs.set(id, (async () => {
    const [p, n] = id.split(':');
    const svg = await (await fetchTimeout(`${ICONIFY}/${p}/${n}.svg?height=256&color=%23232639`)).text();
    const img = new Image(); img.src = 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(svg);
    await img.decode(); return img;
  })().catch((e) => { iconImgs.delete(id); throw e; }));
  return iconImgs.get(id);
}
async function resolveIcon(word) {
  const key = state.iconSet + '|' + word;
  if (!iconIds.has(key)) {
    const list = await searchIcons(word);
    /* prefere o nome mais curto que contém a palavra: "rocket" antes de "rocket-launch-dark" */
    const slug = word.toLowerCase().replace(/\s+/g,'-');
    const best = list.find((i) => i.split(':')[1] === slug) || list[0];
    if (!best) return null;
    iconIds.set(key, best);
  }
  return iconIds.get(key);
}

/* ============================================================================
 * FUNDOS POR API (Openverse, Pixabay, Pollinations) ou imagem sua
 * ========================================================================== */
const BG_QUERY = { sala:'living room', cidade:'city skyline', espaco:'outer space planets', natureza:'forest landscape', laboratorio:'science laboratory',
  oceano:'underwater ocean', praia:'beach', neve:'snow mountain', deserto:'desert', escola:'classroom', palco:'stage spotlight', quarto:'bedroom' };
const bgCache = new Map(), credits = new Map();

async function toBitmap(url) { return createImageBitmap(await (await fetchTimeout(url, 60000)).blob()); }

async function bgCandidates(query, portrait) {
  if (state.bgSource === 'openverse') {
    const q = encodeURIComponent(query + ' cartoon');
    for (const lic of ['license=cc0,pdm', 'license_type=commercial,modification']) {
      const data = await (await fetchTimeout(`https://api.openverse.org/v1/images/?q=${q}&category=illustration&page_size=20&mature=false&${lic}`)).json();
      if (data.results?.length) return data.results.map((r) => ({ url:r.thumbnail + (r.thumbnail.includes('?') ? '&' : '?') + 'full_size=true', alt:r.thumbnail,
        credit: ['cc0','pdm'].includes(r.license) ? null : `${r.title || 'imagem'} por ${r.creator || 'autor desconhecido'} (CC ${r.license.toUpperCase()}) ${r.foreign_landing_url || ''}` }));
    }
    return [];
  }
  if (state.bgSource === 'pixabay') {
    if (!state.pixabayKey) throw new Error('cole sua chave grátis do Pixabay na aba Mundo');
    const data = await (await fetchTimeout(`https://pixabay.com/api/?key=${encodeURIComponent(state.pixabayKey)}&q=${encodeURIComponent((query + ' cartoon').slice(0,100))}&image_type=illustration&orientation=${portrait ? 'vertical' : 'horizontal'}&safesearch=true&per_page=20`)).json();
    return (data.hits || []).map((h) => ({ url:h.largeImageURL, alt:h.webformatURL, credit:`Pixabay, por ${h.user} ${h.pageURL}` }));
  }
  if (state.bgSource === 'pollinations') {
    if (!state.polliKey) throw new Error('cole sua chave pk_ do Pollinations na aba Mundo');
    const prompt = encodeURIComponent(`cartoon background of ${query}, flat vector style, vibrant colors, empty floor in the foreground, no people, no text`);
    const [w,h] = portrait ? [720,1280] : [1280,720];
    return [0,1,2,3].map((n) => ({ url:`https://gen.pollinations.ai/image/${prompt}?model=flux&width=${w}&height=${h}&seed=${n*97+7}&key=${encodeURIComponent(state.polliKey)}` }));
  }
  return [];
}
async function loadBg(sc) {
  const query = sc.busca || BG_QUERY[sc.cenario], portrait = state.aspect === '9:16';
  const key = [state.bgSource, query, sc.variante || 0, portrait].join('|');
  if (!bgCache.has(key)) bgCache.set(key, (async () => {
    const list = await bgCandidates(query, portrait);
    if (!list.length) throw new Error('nenhum fundo encontrado para "' + query + '"');
    for (let i = 0; i < Math.min(3, list.length); i++) {
      const c = list[((sc.variante || 0) + i) % list.length];
      for (const url of [c.url, c.alt]) { if (!url) continue;
        try { const bmp = await toBitmap(url); if (c.credit) credits.set(key, c.credit); return bmp; } catch (e) {} }
    }
    throw new Error('o fundo não pôde ser baixado');
  })().catch((e) => { bgCache.delete(key); throw e; }));
  return { key, img: await bgCache.get(key) };
}

/* busca ícones e fundos das cenas; se falhar, usa o desenho offline */
let mediaJob = 0;
async function prepareMedia(list) {
  const mine = ++mediaJob, errors = [];
  for (let i = 0; i < list.length; i++) {
    const sc = list[i];
    status(`Buscando ícones e fundos: cena ${i+1} de ${list.length}`);
    sc.iconImg = null; sc.bgImg = null; sc.bgKey = null;
    if (state.iconOn === 'sim' && (sc.iconId || sc.busIcone)) {
      try { const id = sc.iconId || await resolveIcon(sc.busIcone); if (id) { sc.iconUsed = id; sc.iconImg = await loadIcon(id); } }
      catch (e) { errors.push('ícones indisponíveis'); }
    }
    if (sc.customBg) sc.bgImg = sc.customBg;
    else if (state.bgSource !== 'desenho') {
      try { const r = await loadBg(sc); sc.bgImg = r.img; sc.bgKey = r.key; }
      catch (e) { errors.push('fundo: ' + e.message); }
    }
    if (mine !== mediaJob) return null;
    if (!playing) draw(offset);
  }
  return [...new Set(errors)].slice(0,2).join(' · ');
}
function showCredits() {
  const used = [...new Set(scenes.map((s) => credits.get(s.bgKey)).filter(Boolean))];
  $('#credits').hidden = !used.length;
  $('#credits textarea').value = used.join('\n');
}
async function refreshMedia() {
  if (!scenes.length) { draw(offset); return; }
  const warn = await prepareMedia(scenes);
  if (warn === null) return;
  status(warn ? 'Usei o desenho offline onde faltou. ' + warn : '');
  draw(offset); showCredits(); showScenes();
}

/* ============================================================================
 * CENÁRIOS DESENHADOS (offline)
 * ========================================================================== */
function background(kind, t, W, H) {
  const floor = H*.74, u = Math.min(W,H), st = state.style, OL = '#00000030';
  const G = { aurora:['#06122e','#1fa58a'], pordosol:['#5b2a86','#ff9a4d'], doce:['#ffc2e2','#bfe6ff'], bolinhas:['#ffd23f','#ffb020'], raios:['#e5484d','#8e1f4f'], matrix:['#000000','#032b12'], estudio:['#4a5280','#161a33'], noite:['#070a1f','#2a2f6b'] }[kind];
  if (G && st !== 'lousa') {
    const g = ctx.createLinearGradient(0,0,0,H); g.addColorStop(0,G[0]); g.addColorStop(1,G[1]); rect(0,0,W,H,g);
    for (let i = 0; i < 40; i++) {
      const x = (i*.618%1)*W, y = (i*.377%1)*floor;
      if (kind === 'noite') dot(x,y,u*.004*(1+Math.sin(t*3+i)),'#fff');
      if (kind === 'bolinhas') dot(x,y,u*.025,'#ffffff66');
      if (kind === 'matrix') rect(x, (y+t*u*.3)%H, u*.008, u*.07, '#2dff7a88');
      if (kind === 'doce' && i < 10) dot(x,y,u*.06,['#fff','#ff8fc7','#9be7c4'][i%3]);
      if (kind === 'raios' && i < 14) { const a = i/14*6.283+t*.15, R = W+H; poly([[W/2,H*.5],[W/2+Math.cos(a)*R,H*.5+Math.sin(a)*R],[W/2+Math.cos(a+.2)*R,H*.5+Math.sin(a+.2)*R]], '#ffffff18'); }
      if (kind === 'aurora' && i < 5) oval(W*i/4, H*.25+Math.sin(t+i)*u*.06, u*.3, u*.05, '#6dffc833', -.3);
    }
    if (kind === 'pordosol') dot(W*.5,floor,u*.25,'#ffe08a');
    rect(0,floor,W,H-floor,'#00000045'); return;
  }
  if (st === 'lousa') {
    rect(0,0,W,H,'#f7f5ee');
    for (let y = u*.08; y < H; y += u*.08) line([[0,y],[W,y]], 1, '#3b6fd41c');
    line([[W*.08,H*.78],[W*.92,H*.78]], u*.008, '#222'); return;
  }
  const pal = { sala:['#8f7ac4','#b7a2e0','#a9714f'], cidade:['#ff8f6b','#ffd0a1','#4a4560'], espaco:['#070920','#2a2266','#6c6a86'],
    natureza:['#62bff0','#d4f3ff','#59b25a'], laboratorio:['#8fd3cc','#d5f1ee','#5f7480'], oceano:['#1a93c2','#06395a','#d3b276'],
    praia:['#59c3f3','#ffe9bf','#f3d28c'], neve:['#8fb7e8','#e8f3ff','#f4f8ff'], deserto:['#ffb25b','#ffe3a6','#e0a35c'],
    escola:['#f6d98c','#fbeab9','#b98157'], palco:['#2a0d3f','#6a1d6e','#7a4630'], quarto:['#7ba6d9','#a9c8ee','#8d6748'] }[kind] || ['#333','#111','#222'];
  const neon = st === 'neon';
  const g = ctx.createLinearGradient(0,0,0,floor);
  g.addColorStop(0, neon ? '#05010f' : pal[0]); g.addColorStop(1, neon ? '#210a45' : pal[1]);
  rect(0,0,W,H,g);
  const R = (x,y,w,h,c,r = u*.015) => rrect(x,y,w,h,r,c,OL,u*.006);
  const cloud = (x,y,s,c = '#ffffffdd') => [[0,0,1],[1,.2,.75],[-1,.25,.7],[.4,-.45,.8]].forEach(([a,b,k]) => dot(x+a*s, y+b*s, s*k, c));
  const drift = (i, sp) => ((i*.41 + t*sp) % 1.4 - .2) * W;
  const hills = (color, base, amp, n, ph) => { ctx.beginPath(); ctx.moveTo(0,floor); for (let i = 0; i <= n; i++) { const x = W*i/n; ctx.quadraticCurveTo(x - W/n/2, base - amp*(1+Math.sin(i*2.1+ph)), x, base); } ctx.lineTo(W,floor); ctx.fillStyle = color; ctx.fill(); };

  if (!neon) {
    if (['natureza','praia','neve','cidade','deserto'].includes(kind)) { dot(W*.8,H*.13,u*.085,'#fff3b055'); dot(W*.8,H*.13,u*.06,'#ffe372'); for (let i = 0; i < 3; i++) cloud(drift(i, .012+i*.004), H*(.1+i*.07), u*(.05-i*.008)); }
    if (kind === 'natureza') { hills('#8fd07c', floor-H*.08, H*.06, 3, 1); hills('#6fbd62', floor-H*.02, H*.04, 4, 3);
      [.08,.24,.8,.93].forEach((x,i) => { const h = u*(.22 + (i%2)*.07); R(W*x-u*.018, floor-h*.55, u*.036, h*.6, '#8a5a36'); dot(W*x, floor-h*.7, u*.085, '#2f8f4e'); dot(W*x-u*.04, floor-h*.55, u*.06, '#37a058'); dot(W*x+u*.045, floor-h*.6, u*.065, '#45b463'); }); }
    if (kind === 'cidade') for (let i = 0; i < 8; i++) { const x = i*W/8, h = H*(.16 + ((i*37)%5)*.045); R(x, floor-h, W/8.3, h, ['#5a4a86','#6f5a9e','#48406f'][i%3]); for (let a = 0; a < 2; a++) for (let b = 0; b < 5; b++) if (b*u*.055 + u*.06 < h) rect(x+W/8*(.18+a*.42), floor-h+u*.025+b*u*.055, W/8*.22, u*.028, (i+a+b)%3 ? '#ffdf8a' : '#2c2752'); }
    if (kind === 'sala') { R(W*.07,H*.17,W*.3,H*.2,'#7fd0f0'); cloud(W*.19,H*.24,u*.03); line([[W*.22,H*.17],[W*.22,H*.37]],u*.012,'#fff'); line([[W*.07,H*.27],[W*.37,H*.27]],u*.012,'#fff');
      R(W*.62,H*.2,W*.22,H*.11,'#f6d28b'); dot(W*.73,H*.255,u*.035,'#e86a5c');
      R(W*.02,floor-u*.2,u*.34,u*.14,'#d9546a',u*.05); R(W*.02,floor-u*.1,u*.4,u*.1,'#c2405a',u*.04);
      R(W*.88,floor-u*.09,u*.08,u*.09,'#d9845b'); [[-.5,0],[0,-.6],[.5,0]].forEach(([a,b]) => oval(W*.88+u*.04+a*u*.045, floor-u*.15+b*u*.04, u*.03, u*.07, '#3f9d5b', a)); }
    if (kind === 'laboratorio') { for (let y = 0; y < floor; y += u*.12) line([[0,y],[W,y]],1,'#ffffff66'); R(W*.04,H*.3,W*.42,u*.025,'#5f7480');
      for (let i = 0; i < 4; i++) { const x = W*.07+i*W*.1, c = ['#e85d75','#4ad08f','#ffd23f','#6a7bff'][i]; R(x+u*.015,H*.3-u*.12,u*.025,u*.06,'#ffffffaa'); poly([[x+u*.015,H*.3-u*.07],[x+u*.04,H*.3-u*.07],[x+u*.075,H*.3],[x-u*.02,H*.3]], c, OL, u*.006); dot(x+u*.028, H*.3-u*.14-((t*40+i*23)%60)*u*.001, u*.008, c); }
      R(W*.6,H*.14,W*.32,H*.16,'#263a52'); line([...Array(20)].map((_,i) => [W*.62+i*W*.015, H*.22+Math.sin(i*.9+t*3)*H*.03]), u*.008, '#5df2a0'); }
    if (kind === 'escola') { R(W*.1,H*.15,W*.8,H*.25,'#2f6b50'); line([[W*.16,H*.21],[W*.5,H*.21]],u*.01,'#ffffffaa'); line([[W*.16,H*.26],[W*.42,H*.26]],u*.01,'#ffffff77'); line([[W*.62,H*.34],[W*.72,H*.22],[W*.82,H*.34],[W*.62,H*.34]],u*.008,'#ffe08a'); R(W*.1,H*.4,W*.8,u*.022,'#c98d55'); }
    if (kind === 'quarto') { R(W*.6,H*.15,W*.28,H*.2,'#1d2b57'); dot(W*.78,H*.2,u*.035,'#fff4c2'); dot(W*.66,H*.29,u*.006,'#fff'); dot(W*.7,H*.19,u*.006,'#fff');
      R(W*.02,floor-u*.17,u*.06,u*.17,'#6d4a34'); R(W*.02,floor-u*.1,u*.45,u*.08,'#e86a7a'); R(W*.05,floor-u*.14,u*.12,u*.05,'#fff'); R(W*.08,H*.22,u*.16,u*.2,'#ffd66b'); }
    if (kind === 'praia') { rect(0,floor-H*.12,W,H*.12,'#2aa8cf'); for (let i = 0; i < 7; i++) line([[drift(i,.03),floor-H*(.02+(i%4)*.025)],[drift(i,.03)+u*.07,floor-H*(.02+(i%4)*.025)]], u*.007, '#ffffffaa');
      line([[W*.12,floor+u*.05],[W*.16,floor-u*.14],[W*.14,floor-u*.3]], u*.04, '#9a6a3c'); [[-1,.1],[-.6,-.6],[.5,-.7],[1,0]].forEach(([a,b]) => oval(W*.14+a*u*.1, floor-u*.3+b*u*.07, u*.12, u*.035, '#2f9e52', Math.atan2(b,a))); }
    if (kind === 'neve') { poly([[0,floor],[W*.28,floor-H*.22],[W*.56,floor]],'#9db7d8',OL,u*.006); poly([[W*.4,floor],[W*.74,floor-H*.28],[W*1.08,floor]],'#86a3c9',OL,u*.006); poly([[W*.66,floor-H*.214],[W*.74,floor-H*.28],[W*.82,floor-H*.214],[W*.74,floor-H*.19]],'#fff');
      for (let i = 0; i < 40; i++) dot((i*.137+Math.sin(t+i)*.01)%1*W, (i*.219*H + t*H*(.04+(i%3)*.015))%floor, u*.006, '#ffffffee'); }
    if (kind === 'deserto') { hills('#e8a85f', floor-H*.04, H*.07, 2, .5); for (const [x,s] of [[.1,1],[.88,.75]]) { const X = W*x, h = u*.24*s; line([[X,floor],[X,floor-h]], u*.05*s, '#3f8f57'); line([[X,floor-h*.45],[X-u*.07*s,floor-h*.45],[X-u*.07*s,floor-h*.75]], u*.032*s, '#3f8f57'); line([[X,floor-h*.3],[X+u*.07*s,floor-h*.3],[X+u*.07*s,floor-h*.62]], u*.032*s, '#3f8f57'); } }
    if (kind === 'palco') { for (const [x,d,c] of [[.18,1,'#ffd23f2a'],[.82,-1,'#4fd1ff2a']]) { const tx = W*(.5 + Math.sin(t*d)*.18); poly([[W*x,0],[tx-u*.22,floor+u*.1],[tx+u*.22,floor+u*.1]], c); dot(W*x,u*.02,u*.035,'#fff6'); }
      for (const d of [0,1]) for (let i = 0; i < 4; i++) oval(d ? W-i*u*.045 : i*u*.045, floor*.5, u*.045, floor*.55, i%2 ? '#a3213f' : '#c22e4d'); }
  }
  if (kind === 'espaco') { for (let i = 0; i < 46; i++) dot((i*.137%1)*W, (i*.291%1)*floor, u*.003*(1.2+Math.sin(t*3+i)), '#fff'); dot(W*.18,H*.17,u*.09,'#ff9d6b'); ctx.save(); ctx.translate(W*.18,H*.17); ctx.rotate(-.35); ctx.beginPath(); ctx.ellipse(0,0,u*.15,u*.03,0,0,7); ctx.strokeStyle = '#ffd6a8'; ctx.lineWidth = u*.012; ctx.stroke(); ctx.restore(); dot(W*.86,H*.34,u*.045,'#8ea8ff'); }
  if (kind === 'oceano') { for (let i = 0; i < 5; i++) poly([[W*(i*.24),0],[W*(i*.24+.07),0],[W*(i*.24-.1),floor],[W*(i*.24-.22),floor]], '#ffffff0d');
    for (let i = 0; i < 4; i++) { const x = drift(i, .03+i*.006), y = H*(.14+i*.11), c = ['#ffb03a','#ff6f91','#ffe45c','#7ee0c3'][i]; oval(x,y,u*.04,u*.025,c); poly([[x-u*.03,y],[x-u*.07,y-u*.025],[x-u*.07,y+u*.025]], c); dot(x+u*.018,y-u*.004,u*.005,'#111'); }
    for (let i = 0; i < 16; i++) dot((i*.173%1)*W, floor - (t*H*.06 + i*H*.09) % floor, u*.008, '#ffffff55');
    [.06,.14,.9].forEach((x,i) => line([...Array(7)].map((_,k) => [W*x+Math.sin(k+t*2+i)*u*.018, floor-k*u*.04]), u*.028, '#2e9e70')); }

  rect(0,floor,W,H-floor, neon ? '#0c0620' : pal[2]);
  rect(0,floor,W,u*.012,'#00000022');
  if (neon) { for (let i = -6; i <= 6; i++) line([[W/2+i*W*.07,floor],[W/2+i*W*.25,H]], 2, '#ff2bd6'); for (let y = floor, d = u*.02; y < H; y += d, d *= 1.35) line([[0,y],[W,y]], 2, '#ff2bd677'); }
  else if (['sala','quarto','escola','palco'].includes(kind)) for (let i = -5; i <= 5; i++) line([[W/2+i*W*.1,floor],[W/2+i*W*.2,H]], u*.004, '#00000028');
  else for (let i = 0; i < 26; i++) oval((i*.317%1)*W, floor+u*.03+(i*.191%1)*(H-floor), u*.016, u*.006, '#0000001c');
}

function cover(img, W, H, zoom) {
  const k = Math.max(W/img.width, H/img.height) * zoom, w = img.width*k, h = img.height*k;
  ctx.drawImage(img, (W-w)/2, (H-h)/2, w, h);
}

/* ============================================================================
 * QUADRO COMPLETO
 * ========================================================================== */
function prop(sc, t, W, H, pop) {
  if (!sc.iconImg || state.iconOn !== 'sim' || pop <= 0) return;
  const tall = state.aspect === '9:16', r = Math.min(W,H)*(tall ? .13 : .11);
  const x = W*(tall ? .77 : .8), y = H*(tall ? .17 : .24) + Math.sin(t*2)*r*.1;
  const back = 1 + 2.7*(pop-1)**3 + 1.7*(pop-1)**2; /* entrada com "pulinho" */
  ctx.save(); ctx.translate(x,y); ctx.scale(back,back); ctx.rotate(Math.sin(t*1.6)*.06);
  dot(0, r*.1, r*1.05, '#00000035'); dot(0,0,r,'#fff'); ctx.lineWidth = r*.09; ctx.strokeStyle = state.hl; ctx.stroke();
  const img = sc.iconImg, k = r*1.3/Math.max(img.width, img.height);
  ctx.drawImage(img, -img.width*k/2, -img.height*k/2, img.width*k, img.height*k);
  ctx.restore();
}

function captions(sc, t, W, H) {
  const words = sc.texto.split(/\s+/), dur = sc.end - sc.start;
  const i = Math.max(0, Math.min(words.length-1, Math.floor((t - sc.start) / dur * words.length)));
  const from = i - i % 3, group = words.slice(from, from+3);
  let size = Math.min(W,H)*.075; const font = () => ctx.font = `800 ${size}px "${state.capFont || 'Baloo 2'}",sans-serif`; font();
  while (ctx.measureText(group.join(' ')).width > W*.9 && size > 12) { size *= .92; font(); }
  let x = (W - ctx.measureText(group.join(' ')).width) / 2;
  const anim = state.capAnim || 'karaoke', p = (t - sc.start) / dur * words.length % 1;
  ctx.textAlign = 'left'; ctx.textBaseline = 'middle'; ctx.lineJoin = 'round'; ctx.lineWidth = size*.22; ctx.strokeStyle = '#000';
  group.forEach((w,k) => {
    const on = from+k === i, wd = ctx.measureText(w).width, step = ctx.measureText(w+' ').width;
    if (anim !== 'digitar' || from+k <= i) {
      ctx.save(); ctx.translate(x+wd/2, H*.88);
      if (on && anim === 'pop') { const z = 1 + .28*Math.sin(Math.min(1,p*2)*Math.PI); ctx.scale(z,z); }
      if (on && anim === 'pular') ctx.translate(0, -Math.sin(p*Math.PI)*size*.45);
      if (on && anim === 'tremer') ctx.rotate(Math.sin(t*40)*.07);
      if (on && anim === 'caixa') rrect(-wd/2-size*.15, -size*.62, wd+size*.3, size*1.24, size*.25, '#7c3aed');
      ctx.strokeText(w, -wd/2, 0); ctx.fillStyle = on ? state.hl : state.cap; ctx.fillText(w, -wd/2, 0); ctx.restore();
    }
    x += step;
  });
}

function draw(t) {
  const W = cv.width, H = cv.height, sc = scenes.find((s) => t < s.end) || scenes[scenes.length-1];
  const view = sc || { pose:'acenar', cenario:'sala', start:0, end:1 };
  let mouth = 0;
  if (audio && playing) { let sum = 0; const i = Math.floor(t*sr); for (let k = i; k < i+400; k++) sum += (audio.voice[k] || 0)**2; mouth = Math.min(1, Math.sqrt(sum/400)*6); }
  const local = sc ? t - sc.start : t;
  const bg = state.meuFundo || view.bgImg;
  if (bg && state.style !== 'lousa') {
    cover(bg, W, H, 1.02 + Math.min(.08, local*.012));
    const g = ctx.createLinearGradient(0,H*.6,0,H); g.addColorStop(0,'#0000'); g.addColorStop(1,'#0007'); rect(0,H*.6,W,H*.4,g);
  } else background(view.cenario, t, W, H);

  const L = state.look, tall = state.aspect === '9:16';
  const U = Math.min(H*(tall ? .083 : .098), W*.14) * L.tamanho;
  const v = { cx: W*(view.iconImg && !tall ? .46 : .5), base: H*(tall ? .78 : .815), U, lift:0 };
  if (view.pose === 'andar' && sc) v.cx += W*.16*(Math.min(1, local/(sc.end - sc.start)) - .5);
  const logo = view.iconImg || null;
  const poses = ['explicar','apresentar','contar','concordar','duvida'];
  const act = view.pose === 'explicar' ? { ...view, pose: poses[Math.floor(local/2.5) % poses.length] } : view;
  ctx.save(); ctx.filter = { pb:'grayscale(1)', sepia:'sepia(.9)', vivo:'saturate(1.8)', holograma:'hue-rotate(160deg) opacity(.75)' }[L.efeito] || 'none';
  if (state.style === 'r6') r6(act, t, mouth, v, logo); else char2d(act, t, mouth, v, logo);
  ctx.restore();
  if (sc && state.balao !== 'nao') thought(sc, W, H);

  if (sc) prop(view, t, W, H, playing ? Math.min(1, local*3) : 1);
  if (sc && state.legenda === 'sim') captions(sc, t, W, H);
  if (state.wm) { ctx.font = `600 ${Math.min(W,H)*.032}px Manrope,sans-serif`; ctx.textAlign = 'left'; ctx.textBaseline = 'top'; const light = state.style === 'lousa'; ctx.lineWidth = Math.min(W,H)*.006; ctx.strokeStyle = light ? '#fff' : '#0008'; ctx.strokeText(state.wm, W*.04, H*.035); ctx.fillStyle = light ? '#0008' : '#fffd'; ctx.fillText(state.wm, W*.04, H*.035); }
}

function resize() {
  const long = Math.round(state.res * 16 / 9);
  [cv.width, cv.height] = state.aspect === '9:16' ? [state.res, long] : [long, state.res];
  draw(offset);
}

/* ============================================================================
 * DIRETOR: pedido -> cenas
 * ========================================================================== */
const guess = (s, table, fallback) => (table.find(([re]) => re.test(s)) || [0,fallback])[1];
const newScene = (o) => ({ texto:'', pose:'explicar', cenario:'sala', busIcone:'', busca:'', iconId:null, variante:0, customBg:null, ...o });
function localScenes(text) {
  let prev = 'sala';
  return (text.match(/[^.!?\n]+[.!?]*/g) || []).map((s) => s.trim()).filter(Boolean).map((texto,i) => {
    const s = texto.toLowerCase();
    const cenario = prev = guess(s, [[/espa[cç]o|planeta|estrela|\blua\b|buraco negro|universo/,'espaco'],[/\bmar\b|oceano|peixe/,'oceano'],[/praia|ver[aã]o|f[eé]rias/,'praia'],[/neve|frio|inverno|gelo/,'neve'],[/deserto|areia|calor/,'deserto'],[/escola|aula|professor|estud/,'escola'],[/show|m[uú]sica|palco|filme/,'palco'],[/dormi|sono|sonho|quarto/,'quarto'],[/cidade|dinheiro|trabalh|empresa/,'cidade'],[/floresta|animal|planta|natureza/,'natureza'],[/ci[eê]ncia|c[eé]lula|qu[ií]mic|experimento/,'laboratorio']], prev);
    return newScene({ texto, cenario,
      pose: guess(s, [[/\?/,'pensar'],[/!|incr[ií]vel|chocante/,'surpreso'],[/triste|morr|perd/,'triste'],[/venc|conseg|sucesso/,'comemorar'],[/festa|dan[cç]/,'dancar'],[/descans|sent/,'sentar'],[/olh|veja|isso/,'apontar'],[/^(oi|ol[aá])/,'acenar'],[/caminh|viaj|\bir\b/,'andar']], ['explicar','apontar','explicar','andar'][i%4]),
      busIcone: guess(s, [[/buraco negro/,'milky way'],[/dinheiro|reais|rico|pre[cç]o/,'money bag'],[/foguete|lan[cç]/,'rocket'],[/planeta|terra|mundo/,'globe'],[/estrela/,'star'],[/\blua\b/,'moon'],[/\bsol\b/,'sun'],[/cresc|dados|mercado/,'chart increasing'],[/amor|cora[cç]/,'heart'],[/tempo|hora|anos/,'clock'],[/ideia|descobr|segredo/,'light bulb'],[/c[eé]rebro|mente|pensa/,'brain'],[/computador|internet|tecnologia/,'laptop'],[/celular|telefone/,'mobile phone'],[/comida|comer/,'hamburger'],[/carro/,'car'],[/gato/,'cat'],[/cachorro/,'dog'],[/livro|ler|hist[oó]ria/,'book'],[/fogo|quente/,'fire'],[/[aá]gua/,'droplet'],[/jogo|game/,'video game'],[/\?/,'question mark']], '') });
  });
}
async function aiScenes(request) {
  const system = `Você roteiriza vídeos curtos animados com um boneco explicando. Responda SOMENTE JSON: {"cenas":[{"texto":"narração em português, uma frase curta","pose":"${POSES.join('|')}","cenario":"${BGS.join('|')}","icone":"1 ou 2 palavras EM INGLÊS do objeto que ilustra a frase (ex: rocket, brain, money bag)","fundo":"2 a 4 palavras EM INGLÊS descrevendo o lugar ao fundo"}]}. Gere de 5 a 10 cenas, com gancho na primeira.`;
  const raw = await callAiChat(request, system);
  const data = JSON.parse(raw.slice(raw.indexOf('{'), raw.lastIndexOf('}')+1));
  const list = (data.cenas || []).filter((c) => c.texto).map((c) => newScene({ texto:String(c.texto), pose:POSES.includes(c.pose) ? c.pose : 'explicar', cenario:BGS.includes(c.cenario) ? c.cenario : 'sala', busIcone:String(c.icone || '').slice(0,40), busca:String(c.fundo || '').slice(0,60) }));
  if (!list.length) throw new Error('A IA não devolveu cenas. Tente de novo.');
  return list;
}

/* ============================================================================
 * ÁUDIO, PLAYER, EXPORTAÇÃO
 * ========================================================================== */
function status(text) { const el = $('#status'); el.hidden = !text; $('#status span').textContent = text || ''; }
function updateProgress(text, v) { status(text + (v ? ` (${Math.round(v*100)}%)` : '')); }

async function mix(voice) {
  const off = new OfflineAudioContext(1, voice.length, sr), add = (data) => { const b = off.createBuffer(1, data.length, sr); b.copyToChannel(data,0); const s = off.createBufferSource(); s.buffer = b; s.connect(off.destination); s.start(); };
  add(voice);
  const notes = { suspense:[110,130.8,103.8,98], alegre:[261.6,329.6,392,329.6], calma:[174.6,220,196,164.8] }[state.music];
  if (notes) for (let t = 0, i = 0; t < voice.length/sr; t += .6, i++) {
    const o = off.createOscillator(), g = off.createGain(); o.type = 'triangle'; o.frequency.value = notes[i%4];
    g.gain.setValueAtTime(0,t); g.gain.linearRampToValueAtTime(.06,t+.05); g.gain.exponentialRampToValueAtTime(.001,t+.58);
    o.connect(g); g.connect(off.destination); o.start(t); o.stop(t+.6);
  }
  return (await off.startRendering()).getChannelData(0);
}

async function build(list) {
  const id = ++job; stop(); offset = 0;
  const rate = 2 ** (state.pitch/12);
  let voice, lens, warn = '';
  try {
    status('Preparando a voz...');
    const res = await askWorker({ path:state.voice, chunks:list.map((c) => ({ text:c.texto, pause:state.pause*rate })), noise:state.noise, noiseW:.8, lengthScale:rate/state.speed });
    status('Finalizando o áudio...');
    let pcm = res.audio;
    if (rate !== 1) pcm = Float32Array.from({ length:Math.floor(pcm.length/rate) }, (_,i) => { const p = i*rate, a = Math.floor(p); return pcm[a] + ((pcm[a+1]||0) - pcm[a])*(p-a); });
    sr = res.sr; voice = await masterAudio(pcm, sr); lens = res.lens.map((n) => n/rate/sr);
  } catch (e) {
    sr = 22050; lens = list.map((c) => Math.max(1.8, c.texto.split(/\s+/).length/2.5));
    voice = new Float32Array(Math.ceil(lens.reduce((a,b) => a+b)*sr));
    warn = 'A voz não carregou (' + e.message + '). O vídeo foi criado sem narração.';
  }
  if (id !== job) return;
  const mediaWarn = await prepareMedia(list);
  if (id !== job) return;
  let t = 0; scenes = list.map((c,i) => ({ ...c, start:t, end:(t += lens[i]) }));
  audio = { voice, full:await mix(voice) };
  $('#play').disabled = $('#seek').disabled = $('#export').disabled = false;
  status([warn, mediaWarn && 'Usei o desenho offline onde faltou. ' + mediaWarn].filter(Boolean).join(' '));
  showScenes(); showCredits(); seek(0);
}

const total = () => audio ? audio.full.length/sr : 0;
const icon = (n) => `<svg class="i" aria-hidden="true"><use href="#i-${n}"/></svg>`;
const clock = (t) => `${Math.floor(t/60)}:${String(Math.floor(t%60)).padStart(2,'0')}`;
function playButton() { $('#play').innerHTML = icon(playing ? 'pause' : 'play'); $('#play').setAttribute('aria-label', playing ? 'Pausar' : 'Tocar'); }
function stop() { playing = false; cancelAnimationFrame(raf); if (source) { source.onended = null; source.stop(); source = null; } playButton(); }
function seek(t) { offset = t; draw(t); $('#seek').value = total() ? t/total()*1000 : 0; $('#time').textContent = clock(t) + ' / ' + clock(total()); }
async function play(extra, done) {
  actx = actx || new (window.AudioContext || window.webkitAudioContext)(); await actx.resume();
  buffer = actx.createBuffer(1, audio.full.length, sr); buffer.copyToChannel(audio.full, 0);
  source = actx.createBufferSource(); source.buffer = buffer; source.connect(actx.destination); if (extra) source.connect(extra);
  startedAt = actx.currentTime - offset; source.start(0, offset); playing = true; playButton();
  (function tick() {
    if (!playing) return;
    const t = actx.currentTime - startedAt;
    if (t >= total()) { stop(); seek(0); if (done) done(); return; }
    seek(t); raf = requestAnimationFrame(tick);
  })();
}

async function exportVideo() {
  if (state.balao !== 'nao') await Promise.all(scenes.map(loadThought));
  if (!window.MediaRecorder || !cv.captureStream) return status('Este navegador ou emulador não grava vídeo. Abra no Chrome atualizado.');
  const type = ['video/mp4;codecs=avc1.42E01E,mp4a.40.2','video/mp4','video/webm;codecs=vp9,opus','video/webm'].find((m) => MediaRecorder.isTypeSupported(m));
  stop(); offset = 0; actx = actx || new AudioContext();
  const dest = actx.createMediaStreamDestination(), parts = [];
  const rec = new MediaRecorder(new MediaStream([...cv.captureStream(30).getVideoTracks(), ...dest.stream.getAudioTracks()]), { mimeType:type, videoBitsPerSecond:8e6 });
  rec.ondataavailable = (e) => parts.push(e.data);
  rec.onstop = () => { db('videos', 'add', { blob: new Blob(parts,{type}), nome: (scenes[0]?.texto || 'Vídeo').slice(0,40), data: Date.now() }).then(gallery).catch(() => status('Vídeo baixado, mas não coube na galeria.')); const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob(parts,{type})); a.download = `vidmaker-${Date.now()}.${type.includes('mp4') ? 'mp4' : 'webm'}`; a.click(); recording = false; $('#app').inert = false; status('Vídeo baixado.'); };
  recording = true; status('Gravando. Deixe esta tela aberta até terminar.'); $('#app').inert = true;
  rec.start(); await play(dest, () => rec.stop());
}

/* ============================================================================
 * INTERFACE
 * ========================================================================== */
const NAMES = { explicar:'Explicar', apontar:'Apontar', pensar:'Pensar', surpreso:'Surpreso', comemorar:'Comemorar', andar:'Andar', acenar:'Acenar', dancar:'Dançar', sentar:'Sentar', triste:'Triste', apresentar:'Apresentar', contar:'Contar', concordar:'Concordar', duvida:'Dúvida',
  sala:'Sala', cidade:'Cidade', espaco:'Espaço', natureza:'Natureza', laboratorio:'Laboratório', oceano:'Oceano', praia:'Praia', neve:'Neve', deserto:'Deserto', escola:'Escola', palco:'Palco', quarto:'Quarto', aurora:'Aurora', pordosol:'Pôr do sol', doce:'Mundo doce', bolinhas:'Bolinhas', raios:'Raios', matrix:'Códigos', estudio:'Estúdio', noite:'Noite estrelada' };
const MODELS = [['r6','Bloco R6 3D'],['cartoon','Cartoon 2D'],['chibi','Chibi 2D'],['bicho','Bichinho'],['robo','Robô'],['palito','Palito'],['lousa','Lousa'],['neon','Neon']];
const SWATCH = {
  pele:['#ffcc99','#f5cd30','#e8a87c','#b97a56','#8d5524','#5a3825','#9fd8ff','#a8e6a1'],
  camisa:['#2f7de1','#e5484d','#22a565','#8e4ec6','#ff8a1f','#f5c518','#20222b','#f2f2f5'],
  detalhe:['#ffffff','#ffd23f','#e5484d','#111111','#4fd1ff','#ff7ac6'],
  calca:['#2b3348','#23408e','#111218','#6b4a2f','#4b5320','#a6adbb','#7a2638','#e8dcc0'],
  sapato:['#1b1d27','#f5f5f5','#d93a3a','#6b4a2f','#2f7de1','#f5c518'],
  corCabelo:['#4a2c1d','#111111','#a5622c','#f2c14e','#d94f30','#e9e9ee','#ff5fa8','#3f7cff'],
  corExtra:['#e5484d','#20222b','#2f7de1','#22a565','#8e4ec6','#f5c518'],
  tinta:['#231b2b','#ffffff','#5a2d0c','#1d3b8b','#8b1d4f'],
  corChapeu:['#e5484d','#20222b','#2f7de1','#22a565','#8e4ec6','#f5c518'],
};
/* [chave, rótulo, opções, quando mostrar] */
const FIELDS = [
  ['Corpo', [
    ['pele','Pele / corpo'],
    ['rosto','Expressão',{sorriso:'Sorriso',dentes:'Sorrisão',serio:'Sério',piscada:'Piscadinha',corado:'Corado',bravo:'Bravo',chorando:'Chorando',apaixonado:'Apaixonado',sonolento:'Com sono',lingua:'Língua',uau:'Uau'}],
    ['olhos','Olhos',{normal:'Ovais',grandes:'Grandes',anime:'Anime',felizes:'Felizes'}],
    ['bicho','Animal',{gato:'Gato',cachorro:'Cachorro',urso:'Urso',panda:'Panda',coelho:'Coelho'}, () => state.style === 'bicho'],
  ]],
  ['Roupa', [
    ['roupa','Parte de cima',{lisa:'Camiseta',listrada:'Listrada',icone:'Estampa do ícone',regata:'Regata',moletom:'Moletom',jaqueta:'Jaqueta',terno:'Terno'}],
    ['camisa','Cor da camisa'], ['detalhe','Cor dos detalhes'],
    ['perna','Parte de baixo',{calca:'Calça',shorts:'Shorts'}], ['calca','Cor da calça'], ['sapato','Cor do sapato'],
  ]],
  ['Cabelo e acessórios', [
    ['cabelo','Cabelo',{nenhum:'Careca',curto:'Curto',topete:'Topete',moicano:'Moicano',cacheado:'Cacheado',longo:'Longo',coque:'Coque',afro:'Afro',espetado:'Espetado',rabo:'Rabo de cavalo'}],
    ['corCabelo','Cor do cabelo'],
    ['chapeu','Chapéu',{nenhum:'Sem chapéu',bone:'Boné',gorro:'Gorro',cartola:'Cartola',palha:'Palha',coroa:'Coroa',festa:'Festa',chef:'Chef',capacete:'Capacete',fones:'Fones'}],
    ['corChapeu','Cor do chapéu'],
    ['oculos','Óculos',{nenhum:'Sem óculos',redondo:'Redondo',quadrado:'Quadrado',nerd:'Nerd',escuro:'Escuro',coracao:'Coração',estrela:'Estrela'}],
    ['extra','Extra',{nenhum:'Nenhum',capa:'Capa',cachecol:'Cachecol',gravata:'Gravata'}],
    ['corExtra','Cor do extra'],
  ]],
  ['Forma', [
    ['efeito','Estilo do boneco',{nenhum:'Normal',pb:'Preto e branco',sepia:'Antigo',vivo:'Vibrante',holograma:'Holograma'}],
    ['pernas','Comprimento das pernas',[.6,1.5,.05], () => state.style !== 'r6'],
    ['bracos','Comprimento dos braços',[.7,1.4,.05], () => state.style !== 'r6'],
    ['olhoTam','Tamanho dos olhos ovais',[.6,1.8,.1], () => state.style !== 'r6'],
    ['tinta','Cor do contorno', null, () => !['r6','neon','lousa'].includes(state.style)],
    ['tamanho','Tamanho',[.7,1.2,.05]],
    ['giro','Girar o boneco',[-45,45,5], () => state.style === 'r6'],
    ['contorno','Contorno',[0,2,.25]],
    ['cabeca','Tamanho da cabeça',[.7,1.35,.05], () => !['r6'].includes(state.style)],
    ['largura','Largura do corpo',[.65,1.45,.05], () => !['r6','palito','lousa','neon'].includes(state.style)],
    ['sombra','Sombreado',{sim:'Ligado',nao:'Desligado'}],
  ]],
];
const PRESETS = {
  Ninja:{ pele:'#e8a87c', camisa:'#111218', calca:'#111218', sapato:'#111218', roupa:'lisa', cabelo:'nenhum', chapeu:'gorro', corChapeu:'#20222b', extra:'cachecol', corExtra:'#e5484d', oculos:'nenhum' },
  Alien:{ pele:'#a8e6a1', camisa:'#8e4ec6', calca:'#20222b', cabelo:'nenhum', chapeu:'nenhum', olhos:'anime', extra:'capa', corExtra:'#22a565' },
  Herói:{ pele:'#ffcc99', camisa:'#2f7de1', calca:'#23408e', sapato:'#d93a3a', cabelo:'topete', corCabelo:'#111111', chapeu:'nenhum', extra:'capa', corExtra:'#e5484d' },
  Noob:{ pele:'#f5cd30', camisa:'#0d69ac', calca:'#4b974b', sapato:'#4b974b', roupa:'lisa', cabelo:'nenhum', chapeu:'nenhum', oculos:'nenhum', perna:'calca' },
  Chefe:{ pele:'#e8a87c', camisa:'#20222b', detalhe:'#e5484d', calca:'#111218', sapato:'#111218', roupa:'terno', cabelo:'curto', corCabelo:'#111111', chapeu:'nenhum', oculos:'quadrado', perna:'calca' },
  Gamer:{ pele:'#ffcc99', camisa:'#8e4ec6', detalhe:'#4fd1ff', calca:'#20222b', sapato:'#f5f5f5', roupa:'moletom', cabelo:'topete', corCabelo:'#3f7cff', chapeu:'fones', corChapeu:'#22a565', oculos:'nenhum', perna:'calca' },
  Praia:{ pele:'#b97a56', camisa:'#ff8a1f', detalhe:'#ffffff', calca:'#2f7de1', sapato:'#f5c518', roupa:'regata', cabelo:'cacheado', corCabelo:'#111111', chapeu:'palha', corChapeu:'#e5484d', oculos:'escuro', perna:'shorts' },
  Rainha:{ pele:'#8d5524', camisa:'#7a2638', detalhe:'#ffd23f', calca:'#8e4ec6', sapato:'#f5c518', roupa:'jaqueta', cabelo:'longo', corCabelo:'#111111', chapeu:'coroa', corChapeu:'#e5484d', oculos:'nenhum', perna:'calca' },
};

const save = () => { try { const { style, aspect, res, voice, music, speed, pitch, cap, hl, wm, legenda, bgSource, iconSet, iconOn, balao, capFont, capAnim, bgUrl, pixabayKey, polliKey, look, apiKeys, selectedModels } = state;
  localStorage.setItem('vidmaker.v2', JSON.stringify({ style, aspect, res, voice, music, speed, pitch, cap, hl, wm, legenda, bgSource, iconSet, iconOn, balao, capFont, capAnim, bgUrl, pixabayKey, polliKey, look, selectedModels }));
  localStorage.setItem('vidmaker.apiKeys', JSON.stringify(apiKeys)); localStorage.setItem('vidmaker.provider', state.activeProvider); } catch (e) {} };

function buildLook() {
  const root = $('#look'); root.innerHTML = '';
  for (const [title, fields] of FIELDS) {
    const card = document.createElement('section'); card.className = 'card'; card.innerHTML = `<h3>${icon({ Corpo:'user', Roupa:'shirt', 'Cabelo e acessórios':'glasses', Forma:'ruler' }[title])}${title}</h3>`;
    for (const [key, label, opt, when] of fields) {
      if (when && !when()) continue;
      const row = document.createElement('div'); row.className = 'field'; row.innerHTML = `<span>${label}</span>`;
      const set = (val) => { state.look[key] = val; save(); draw(offset); };
      if (SWATCH[key]) {
        const box = document.createElement('div'); box.className = 'swatches';
        box.innerHTML = SWATCH[key].map((c) => `<button type="button" style="--c:${c}" data-c="${c}" aria-label="${label} ${c}"></button>`).join('') + `<input type="color" value="${state.look[key]}" aria-label="${label}: outra cor">`;
        const mark = () => box.querySelectorAll('button').forEach((b) => b.classList.toggle('on', b.dataset.c === state.look[key]));
        box.onclick = (e) => { const c = e.target.dataset.c; if (c) { set(c); box.querySelector('input').value = c; mark(); } };
        box.querySelector('input').oninput = (e) => { set(e.target.value); mark(); };
        mark(); row.append(box);
      } else if (Array.isArray(opt)) {
        const inp = document.createElement('input'); inp.type = 'range'; [inp.min, inp.max, inp.step] = opt; inp.value = state.look[key]; inp.setAttribute('aria-label', label);
        inp.oninput = () => set(+inp.value); row.append(inp);
      } else {
        const box = document.createElement('div'); box.className = 'chips';
        box.innerHTML = Object.entries(opt).map(([v,n]) => `<button type="button" data-v="${v}" class="${state.look[key] === v ? 'on' : ''}">${n}</button>`).join('');
        box.onclick = (e) => { const v = e.target.dataset.v; if (!v) return; set(v); box.querySelectorAll('button').forEach((b) => b.classList.toggle('on', b === e.target)); };
        row.append(box);
      }
      card.append(row);
    }
    root.append(card);
  }
}

function showScenes() {
  const opts = (list, v) => list.map((o) => `<option value="${o}" ${o === v ? 'selected' : ''}>${NAMES[o]}</option>`).join('');
  $('#t-cenas .empty').hidden = !!scenes.length; $('#redo').hidden = !scenes.length;
  const root = $('#scenes'); root.innerHTML = '';
  scenes.forEach((s, i) => {
    const el = document.createElement('article'); el.className = 'card scene';
    el.innerHTML = `<header><button type="button" class="ghost go">${icon('play')} Cena ${i+1}</button><span></span><button type="button" class="icon dup" aria-label="Duplicar cena">${icon('copy')}</button><button type="button" class="icon del" aria-label="Apagar cena">${icon('trash')}</button></header>
      <textarea rows="2" aria-label="Narração"></textarea>
      <div class="two"><label>Pose<select class="pose">${opts(POSES,s.pose)}</select></label><label>Cenário<select class="cen">${opts(BGS,s.cenario)}</select></label></div>
      <div class="two"><button type="button" class="pick">${s.iconImg ? `<img alt="" src="${s.iconImg.src}">` : icon('sticker')} Ícone</button>
        <label class="btn">${icon('image')} ${s.customBg ? 'Trocar imagem' : 'Minha imagem'}<input type="file" accept="image/*" hidden></label></div>
      <div class="row bgrow"><input class="busca" aria-label="Busca do fundo" placeholder="Fundo (em inglês): ${BG_QUERY[s.cenario]}"><button type="button" class="icon next" aria-label="Outro fundo">${icon('refresh')}</button></div>`;
    const ta = el.querySelector('textarea'); ta.value = s.texto; ta.oninput = () => { s.texto = ta.value; };
    el.querySelector('.busca').value = s.busca;
    el.querySelector('.pose').onchange = (e) => { s.pose = e.target.value; seek(s.start + .05); };
    el.querySelector('.cen').onchange = (e) => { s.cenario = e.target.value; s.customBg = null; s.busca = ''; seek(s.start + .05); refreshMedia(); };
    el.querySelector('.busca').onchange = (e) => { s.busca = e.target.value.trim(); s.customBg = null; seek(s.start + .05); refreshMedia(); };
    el.querySelector('.next').onclick = () => { if (state.bgSource === 'desenho') { s.cenario = BGS[(BGS.indexOf(s.cenario)+1) % BGS.length]; } else s.variante++; s.customBg = null; seek(s.start + .05); refreshMedia(); };
    el.querySelector('input[type=file]').onchange = async (e) => { const f = e.target.files[0]; if (!f) return; try { s.customBg = await createImageBitmap(f); s.bgImg = s.customBg; s.bgKey = null; seek(s.start + .05); showScenes(); } catch (err) { status('Não consegui abrir essa imagem.'); } };
    el.querySelector('.pick').onclick = () => openPicker(s);
    el.querySelector('.go').onclick = () => { stop(); seek(s.start + .05); };
    el.querySelector('.dup').onclick = () => { scenes.splice(i+1, 0, { ...s }); showScenes(); status('Cena duplicada. Toque em Atualizar vídeo.'); };
    el.querySelector('.del').onclick = () => { if (scenes.length < 2) return status('O vídeo precisa de pelo menos uma cena.'); scenes.splice(i,1); showScenes(); status('Cena apagada. Toque em Atualizar vídeo.'); };
    root.append(el);
  });
}

let pickScene = null, pickSeq = 0;
function openPicker(s) {
  pickScene = s; $('#q').value = s.busIcone || ''; $('#grid').innerHTML = ''; $('#picker').showModal();
  if (s.busIcone) searchPicker();
}
async function searchPicker() {
  const q = $('#q').value.trim(), mine = ++pickSeq; if (!q) return;
  $('#gridmsg').textContent = 'Buscando...';
  try {
    const list = await searchIcons(q, state.iconSet, 48);
    if (mine !== pickSeq) return;
    $('#gridmsg').textContent = list.length ? '' : 'Nada encontrado. Tente outra palavra em inglês.';
    $('#grid').innerHTML = list.map((id) => { const [p,n] = id.split(':'); return `<button type="button" data-id="${id}" aria-label="${n}"><img loading="lazy" alt="" src="${ICONIFY}/${p}/${n}.svg?height=64&color=%23ffffff"></button>`; }).join('');
  } catch (e) { $('#gridmsg').textContent = 'A API de ícones não respondeu. Confira sua internet.'; }
}
async function choose(id) {
  const s = pickScene; $('#picker').close();
  s.iconId = id; s.busIcone = id ? s.busIcone : ''; s.iconImg = null;
  if (id) try { s.iconImg = await loadIcon(id); state.iconOn = 'sim'; $('#iconOn').value = 'sim'; } catch (e) { status('Não consegui baixar esse ícone.'); }
  seek(s.start + .05); showScenes();
}

async function run(getList, btn) {
  btn.disabled = true;
  try { const list = await getList(); if (!list.length) throw new Error('Escreva o pedido ou o roteiro primeiro.'); await build(list); }
  catch (e) { status(e.message); }
  btn.disabled = false;
}

function init() {
  try {
    const saved = JSON.parse(localStorage.getItem('vidmaker.v2') || '{}');
    const look = { ...LOOK_DEFAULT, ...saved.look }; Object.assign(state, saved, { look });
    Object.assign(state.apiKeys, JSON.parse(localStorage.getItem('vidmaker.apiKeys') || '{}')); state.activeProvider = localStorage.getItem('vidmaker.provider') || 'groq';
  } catch (e) {}
  if (!API_PROVIDERS[state.activeProvider]) state.activeProvider = 'groq';

  $('#voice').innerHTML = BASE_VOICES.map((v) => `<option value="${v.path}">${v.label}</option>`).join('');
  $('#iconSet').innerHTML = Object.entries(ICON_SETS).map(([k,n]) => `<option value="${k}">${n}</option>`).join('');
  $('#models').innerHTML = MODELS.map(([k,n]) => `<button type="button" data-v="${k}">${n}</button>`).join('');
  $('#presets').innerHTML = Object.keys(PRESETS).map((n) => `<button type="button" data-v="${n}">${n}</button>`).join('') + `<button type="button" data-v="?">${icon('dice')} Sortear</button>`;

  const seg = (id, key, fn) => { const bs = $$(`#${id} button`), mark = () => bs.forEach((b) => b.classList.toggle('on', b.dataset.v === state[key]));
    bs.forEach((b) => b.onclick = () => { state[key] = b.dataset.v; mark(); save(); fn(b.dataset.v); }); mark(); };
  seg('mode', 'mode', (v) => { $('#prompt').hidden = v !== 'ia'; $('#script').hidden = v === 'ia'; });
  seg('aspect', 'aspect', () => { resize(); refreshMedia(); });
  seg('models', 'style', () => { buildLook(); draw(offset); });
  $('#presets').onclick = (e) => {
    const b = e.target.closest('button'); if (!b) return;
    const pick = (a) => a[Math.random()*a.length|0];
    if (b.dataset.v === '?') for (const [, fields] of FIELDS) for (const [key, , opt] of fields) { if (SWATCH[key]) state.look[key] = pick(SWATCH[key]); else if (opt && !Array.isArray(opt) && key !== 'sombra') state.look[key] = pick(Object.keys(opt)); }
    else Object.assign(state.look, PRESETS[b.dataset.v]);
    save(); buildLook(); draw(offset);
  };

  $$('#nav button').forEach((b) => b.onclick = () => { $$('#nav button').forEach((x) => x.classList.toggle('on', x === b)); $$('.tab').forEach((x) => x.classList.toggle('on', x.id === 't-'+b.dataset.t)); $('main').scrollTop = 0; });

  const keys = () => { $('#pixrow').hidden = state.bgSource !== 'pixabay'; $('#polrow').hidden = state.bgSource !== 'pollinations'; };
  ['cap','hl','wm','res','voice','music','speed','pitch','legenda','bgSource','iconSet','iconOn','pixabayKey','polliKey'].forEach((k) => {
    const el = $('#'+k); el.value = state[k];
    el.addEventListener('input', () => { state[k] = ['res','speed','pitch'].includes(k) ? +el.value : el.value.trim(); save(); if (k === 'res') resize(); else draw(offset); });
  });
  ['bgSource','iconSet','iconOn','pixabayKey','polliKey'].forEach((k) => $('#'+k).addEventListener('change', () => { keys(); if (k === 'iconSet') scenes.forEach((s) => { if (s.busIcone) s.iconId = null; }); refreshMedia(); }));

  const form = () => { const p = API_PROVIDERS[state.activeProvider]; $('#prov').value = state.activeProvider; $('#model').innerHTML = p.models.map((m) => `<option value="${m.id}">${m.name}</option>`).join(''); $('#model').value = state.selectedModels[state.activeProvider] || p.defaultModel; $('#key').value = state.apiKeys[state.activeProvider] || ''; $('#hint').textContent = p.hint + '. A chave fica salva só neste aparelho.'; };
  $('#prov').innerHTML = Object.entries(API_PROVIDERS).map(([k,p]) => `<option value="${k}">${p.name}</option>`).join('');
  $('#prov').onchange = (e) => { state.activeProvider = e.target.value; form(); save(); };
  $('#model').onchange = (e) => { state.selectedModels[state.activeProvider] = e.target.value; save(); };
  $('#key').oninput = (e) => { state.apiKeys[state.activeProvider] = e.target.value.trim(); save(); };

  $('#make').onclick = () => run(async () => {
    if (state.mode === 'texto') return localScenes($('#script').value);
    const prompt = $('#prompt').value.trim();
    if (!prompt) return [];
    status('A IA está montando as cenas...');
    return aiScenes(prompt);
  }, $('#make'));
  $('#redo').onclick = () => run(async () => scenes.map((s) => ({ ...s, texto:s.texto.trim() })).filter((s) => s.texto), $('#redo'));
  $('#play').onclick = () => { if (playing) { stop(); draw(offset); } else play(); };
  $('#seek').oninput = (e) => { stop(); seek(e.target.value/1000*total()); };
  $('#export').onclick = exportVideo;
  $('#close').onclick = () => { status(''); };
  $('#q').onkeydown = (e) => { if (e.key === 'Enter') { e.preventDefault(); searchPicker(); } };
  $('#qgo').onclick = searchPicker;
  $('#grid').onclick = (e) => { const b = e.target.closest('button'); if (b) choose(b.dataset.id); };
  $('#noicon').onclick = () => choose(null);
  $('#qclose').onclick = () => $('#picker').close();

  /* arrastar no vídeo gira o boneco 3D */
  let drag = null;
  cv.onpointerdown = (e) => { if (state.style === 'r6') { drag = { x:e.clientX, a:state.look.giro }; cv.setPointerCapture(e.pointerId); } };
  cv.onpointermove = (e) => { if (drag) { state.look.giro = Math.max(-45, Math.min(45, drag.a + (e.clientX - drag.x)*.4)); if (!playing) draw(offset); } };
  cv.onpointerup = cv.onpointercancel = () => { if (drag) { drag = null; save(); buildLook(); } };

  form(); keys(); buildLook(); playButton(); resize();
  document.fonts?.ready.then(() => draw(offset));
  (function idle() { if (!scenes.length) draw(performance.now()/1000 % 1000); requestAnimationFrame(idle); })();
}
/* ---------- balão de pensamento (Wikipédia: grátis, sem chave) ---------- */
const STOP = new Set('a o as os um uma de do da dos das em no na nos nas por para pra com sem que quem como quando onde porque mais muito muita muitos pouco já não sim se ele ela eles elas você vocês eu nós isso isto esse essa este esta aquele ser são está estão estava foi era tem têm ter pode podem vai vão fazer faz sobre entre até também só mas ou e é ao aos seu sua seus suas cada todo toda todos todas hoje agora então aqui ali vamos veja olha sabia imagine existe funciona'.split(' '));
function loadThought(sc) {
  const word = sc.pensa || (sc.texto.toLowerCase().match(/\p{L}+/gu) || []).find((w) => w.length > 2 && !STOP.has(w));
  if (sc.thoughtKey === word) return sc.thoughtJob;
  sc.thoughtKey = word; sc.thought = null;
  return sc.thoughtJob = !word ? null : (async () => {
    const r = await fetchTimeout('https://pt.wikipedia.org/w/api.php?action=query&format=json&origin=*&generator=search&gsrlimit=4&prop=pageimages&piprop=thumbnail&pithumbsize=400&gsrsearch=' + encodeURIComponent(word));
    const hit = Object.values((await r.json()).query?.pages || {}).sort((a,b) => a.index - b.index).find((p) => p.thumbnail);
    if (hit) { sc.thought = await toBitmap(hit.thumbnail.source); if (!playing) draw(offset); }
  })().catch(() => {});
}
function thought(sc, W, H) {
  loadThought(sc);
  const img = sc.thought; if (!img) return;
  const r = Math.min(W,H)*.16, x = W*.23, y = H*(state.aspect === '9:16' ? .2 : .27);
  [[1.05,1.15,.14],[1.3,1.5,.09]].forEach(([a,b,c]) => dot(x+r*a, y+r*b, r*c, '#fff'));
  for (let i = 0; i < 10; i++) { const a = i/10*6.283; dot(x+Math.cos(a)*r*.9, y+Math.sin(a)*r*.9, r*.38, '#fff'); }
  ctx.save(); ctx.beginPath(); ctx.arc(x,y,r,0,7); ctx.fillStyle = '#fff'; ctx.fill(); ctx.clip();
  const k = Math.max(2*r/img.width, 2*r/img.height); ctx.drawImage(img, x-img.width*k/2, y-img.height*k/2, img.width*k, img.height*k); ctx.restore();
}

/* ---------- banco local: galeria e fundo enviado ---------- */
function db(store, op, val, key) {
  return new Promise((ok, fail) => {
    const o = indexedDB.open('vidmaker', 1);
    o.onupgradeneeded = () => { o.result.createObjectStore('videos', { autoIncrement:true }); o.result.createObjectStore('kv'); };
    o.onerror = () => fail(o.error);
    o.onsuccess = () => {
      const tx = o.result.transaction(store, 'readwrite'), st = tx.objectStore(store);
      const q = op === 'keys' ? st.getAllKeys() : op === 'put' ? st.put(val, key) : st[op](val);
      tx.oncomplete = () => ok(q.result); tx.onerror = tx.onabort = () => fail(tx.error);
    };
  });
}
async function gallery() {
  const [list, keys] = [await db('videos','getAll'), await db('videos','keys')], root = $('#gallery');
  root.innerHTML = list.length ? '' : '<p class="empty">Os vídeos que você baixar aparecem aqui.</p>';
  list.forEach((v,i) => {
    const el = document.createElement('article'); el.className = 'card'; const url = URL.createObjectURL(v.blob);
    el.innerHTML = `<video controls playsinline src="${url}"></video><span></span><div class="two"><a class="btn" download="vidmaker-${v.data}.${v.blob.type.includes('mp4') ? 'mp4' : 'webm'}" href="${url}">${icon('download')} Baixar</a><button type="button">${icon('trash')} Apagar</button></div>`;
    el.querySelector('span').textContent = v.nome;
    el.querySelector('button').onclick = async () => { await db('videos','delete',keys[i]); gallery(); };
    root.prepend(el);
  });
}
async function setBg(src, keep) {
  try { state.meuFundo = typeof src === 'string' ? await toBitmap(src) : await createImageBitmap(src); if (keep) await db('kv','put',src,'fundo'); draw(offset); }
  catch (e) { status('Não consegui abrir essa imagem. O site pode bloquear o uso por link; baixe e envie o arquivo.'); }
}
function extras() {
  for (const id of ['balao','capFont','capAnim']) { const el = $('#'+id); el.value = state[id] || el.value; el.onchange = async () => { state[id] = el.value; save(); await document.fonts.load(`20px "${state.capFont || 'Baloo 2'}"`); draw(offset); }; }
  $('#bgFile').onchange = (e) => e.target.files[0] && setBg(e.target.files[0], true);
  $('#bgUrl').onchange = (e) => { const u = e.target.value.trim(); if (u) setBg(u, true); };
  $('#bgClear').onclick = async () => { state.meuFundo = null; $('#bgUrl').value = ''; await db('kv','delete','fundo'); draw(offset); };
  db('kv','get','fundo').then((v) => v && setBg(v)).catch(() => {});
  gallery().catch(() => {});
}
init();
extras();

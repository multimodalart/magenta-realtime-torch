(() => {
  const FRAME = 1920;
  const SR = 48000;
  const LEAD = 6;
  const SPACE = window.MRT3_SPACE || location.origin;
  const P = {
    Temperature: 0, TopK: 1, CfgMusicCoCa: 3, CfgAudio: 49, CfgRole: 50, IoOffsetFrames: 51,
    Loopback: 52, LoopbackModelGain: 53, InputChannelMode: 54, LoopbackInputGain: 55, DadAlpha: 56,
    TargetRole: 57, ForceSilence: 58, StyleVariant: 59, StyleSubVariant: 60, StyleSubSubVariant: 61,
    StyleResolution: 62, Volume: 63, UseMusicCoCaMapper: 65, SilenceCountdownSec: 66, InputGainDb: 67,
    OutputGainDb: 68, AutoIncrementVariant: 69, AutoIncrementSubVariant: 70, AutoIncrementSubSubVariant: 71,
    AutoIncrementIntervalSec: 72, LiveInputStyle: 73, CoarseStyle: 74, FineStyle: 75, CoarseFineCutoff: 76,
    MirrorObeysRole: 78, MirrorMode: 79, StyleLinked: 80,
  };
  const SPECS = [
    [P.Temperature, 0, 3, 0.01, 1.0], [P.TopK, 1, 1024, 1, 30], [P.DadAlpha, 0.8, 1, 0.001, 1.0],
    [P.CfgMusicCoCa, -1, 4, 0.1, 1.4], [P.CfgAudio, 0, 2, 0.1, 0.6], [P.CfgRole, -1, 4, 0.1, 3.6],
    [P.LiveInputStyle, 0, 1, 0.01, 0.1], [P.CoarseStyle, -1, 1, 0.01, -0.7], [P.FineStyle, -1, 1, 0.01, -0.7],
    [P.CoarseFineCutoff, 0, 12, 1, 3], [P.InputGainDb, -24, 24, 0.5, 0], [P.OutputGainDb, -24, 24, 0.5, 0],
    [P.IoOffsetFrames, 0, 6, 1 / 40, 0], [P.StyleResolution, 0, 12, 1, 4],
    [P.LoopbackModelGain, 0, 1.25, 0.01, 1], [P.LoopbackInputGain, 0, 1.25, 0.01, 1],
  ];
  const ROLE_NAMES = ['bass', 'drums', 'other'];
  const ROLE_FOR_MASK = [-1, 0, 1, 3, 2, 4, 5, 6];
  const roleFor = roles => {
    let m = 0;
    for (const r of roles || []) { const i = ROLE_NAMES.indexOf(r); if (i >= 0) m |= 1 << i; }
    return ROLE_FOR_MASK[m];
  };
  const rolesOf = v => {
    const m = ROLE_FOR_MASK.indexOf(v);
    return ROLE_NAMES.filter((_, i) => m > 0 && m & (1 << i));
  };

  const params = {};
  const paramSpecs = {};
  const defaults = {};
  for (const [i, min, max, step, def] of SPECS) {
    paramSpecs[i] = {min, max, step, default: def};
    params[i] = def;
    defaults[i] = def;
  }
  Object.assign(params, {
    [P.Loopback]: 0, [P.InputChannelMode]: 0, [P.TargetRole]: 6, [P.ForceSilence]: 1,
    [P.StyleVariant]: 0, [P.StyleSubVariant]: 0, [P.StyleSubSubVariant]: 0, [P.Volume]: 1,
    [P.UseMusicCoCaMapper]: 1, [P.SilenceCountdownSec]: 10, [P.AutoIncrementVariant]: 0,
    [P.AutoIncrementSubVariant]: 0, [P.AutoIncrementSubSubVariant]: 1, [P.AutoIncrementIntervalSec]: 1,
    [P.MirrorObeysRole]: 0, [P.MirrorMode]: 1, [P.StyleLinked]: 0,
  });
  defaults[P.TargetRole] = 6;
  try {
    const saved = JSON.parse(localStorage.getItem('mrt3.params') || '{}');
    for (const k of [P.SilenceCountdownSec, P.MirrorMode, P.StyleLinked, P.InputChannelMode, P.Volume]) {
      if (saved[k] !== undefined) params[k] = saved[k];
    }
  } catch (e) {}

  const S = {
    isPlaying: false, isLoading: false, encoderStatus: 0, baseTokens: null, currentPrompt: null,
    inputFile: '', demo: null, error: '', errors: {}, silenceRemaining: params[P.SilenceCountdownSec],
    silenceStarted: false, savedCoarse: -0.7, savedFine: -0.7, classicMirror: 0.1,
    lastRoles: null, liveTokens: null, liveAgeFrames: -1, previewing: null, inputDevices: [],
    inputDeviceId: 0, lastRtt: 0, frameMs: 0, backlog: 0, resync: 0, stale: 0, sessionLeft: null,
  };
  let presetGroups = [];
  let factoryPresets = [];
  let userPresets = [];
  try { userPresets = JSON.parse(localStorage.getItem('mrt3.userPresets') || '[]'); } catch (e) {}
  let uiPrefs = {};
  try { uiPrefs = JSON.parse(localStorage.getItem('mrt3.uiPrefs') || '{}'); } catch (e) {}

  const push = state => window.updateState && window.updateState(state);
  const event = (name, value) => window.handleNativeEvent && window.handleNativeEvent({name, value});

  const mirrorGuided = () => params[P.MirrorMode] === 1;

  function styleTokens() {
    const base = S.baseTokens;
    const res = Math.round(params[P.StyleResolution]);
    const v1 = params[P.StyleVariant], v2 = params[P.StyleSubVariant], v3 = params[P.StyleSubSubVariant];
    const tweaked = [], preset = [];
    for (let i = 0; i < 12; i++) {
      if (!base || base[i] < 0) { tweaked.push(-1); preset.push(-1); continue; }
      let o = 0;
      if (i >= 1) o += v1;
      if (i >= 2) o += v2;
      preset.push(((base[i] + o) % 1024 + 1024) % 1024);
      if (i >= 3) o += v3;
      tweaked.push(((base[i] + o) % 1024 + 1024) % 1024);
    }
    let mixed = tweaked;
    if (!mirrorGuided() && S.liveTokens) {
      const w = params[P.LiveInputStyle];
      if (!base || w >= 0.5) mixed = S.liveTokens.slice();
    }
    const use = mixed.map((t, i) => (i < res ? t : -1));
    return {use, preset};
  }

  function controls() {
    const {use} = styleTokens();
    const guided = mirrorGuided();
    const role = params[P.TargetRole];
    return {
      style: use,
      role: role < 0 ? null : role,
      mirror_obeys_role: !!params[P.MirrorObeysRole],
      cfg_musiccoca: params[P.CfgMusicCoCa], cfg_audio: params[P.CfgAudio], cfg_role: params[P.CfgRole],
      temperature: params[P.Temperature], top_k: Math.round(params[P.TopK]), dad_alpha: params[P.DadAlpha],
      logit_guidance: guided, coarse_style: guided ? params[P.CoarseStyle] : 0,
      fine_style: guided ? params[P.FineStyle] : 0, cutoff: params[P.CoarseFineCutoff],
      force_silence: !!params[P.ForceSilence],
      style_resolution: Math.round(params[P.StyleResolution]),
    };
  }
  let ctlTimer = null;
  function sendControls() {
    if (ctlTimer) return;
    ctlTimer = setTimeout(() => {
      ctlTimer = null;
      if (sess && sess.ws && sess.ws.readyState === 1) sess.ws.send(JSON.stringify({type: 'controls', ...controls()}));
    }, 20);
  }

  function slowState() {
    const {use, preset} = styleTokens();
    const exportSec = Math.floor(rec.frames / 25);
    return {
      params: {...params}, paramSpecs, isPlaying: S.isPlaying, isLoading: S.isLoading,
      mirrorGuided: mirrorGuided(), isCalibrating: false, ioOffsetEstimated: false,
      previewingPreset: S.previewing, encoderStatus: S.encoderStatus,
      mulanTokens: use, mulanModelTokens: use.map(t => (t < 0 ? 6 : t + 7)),
      settings: {modelName: 'magenta-realtime-3', inputFile: S.inputFile, demo: S.demo, virtualCapacity: 0,
        loopbackGain: 0, loopbackTokens: false, bufferSize: 128},
      capabilities: {hasCfg: true, hasDadAlpha: true, roleConditioning: true, supportsTokenOutput: false,
        tokenLoopbackActive: false, logitGuidance: true},
      latency: {inLatencyMs: Math.round(S.lastRtt), outLatencyMs: Math.round(((audio.ctx && (audio.ctx.outputLatency || 0) + audio.ctx.baseLatency) || 0) * 1000)},
      error: S.error, errors: S.errors, currentPrompt: S.currentPrompt,
      silenceCountdown: S.silenceRemaining >= 0 ? Math.ceil(S.silenceRemaining) : null,
      silenceCountdownStarted: S.silenceStarted, roles: rolesOf(params[P.TargetRole]),
      presetSaveable: preset.some(t => t >= 0) && S.encoderStatus !== 1, exportSeconds: exportSec,
      canSave: rec.frames > 0, resourcesMissing: false, localModels: ['magenta-realtime-3'],
      remoteModels: [], newModels: [], inputDevices: S.inputDevices,
      outputDevices: [{id: 0, name: 'Default output', channels: 2, selected: true}],
    };
  }
  let lastSlow = '';
  function sendSlow(force) {
    const st = slowState();
    const j = JSON.stringify(st);
    if (!force && j === lastSlow) return;
    lastSlow = j;
    push(st);
  }

  function setParam(i, v) {
    i = Number(i);
    const spec = paramSpecs[i];
    if (spec) v = Math.min(spec.max, Math.max(spec.min, v));
    if (i === P.StyleVariant || i === P.StyleSubVariant || i === P.StyleSubSubVariant) v = ((Math.round(v) % 1024) + 1024) % 1024;
    params[i] = v;
    if (i === P.SilenceCountdownSec && !S.silenceStarted) {
      S.silenceRemaining = v;
      params[P.ForceSilence] = v > 0 ? 1 : 0;
    }
    if (i === P.MirrorMode) {
      if (v === 1) { S.classicMirror = params[P.LiveInputStyle]; params[P.CoarseStyle] = S.savedCoarse; params[P.FineStyle] = S.savedFine; params[P.LiveInputStyle] = 0; }
      else { S.savedCoarse = params[P.CoarseStyle]; S.savedFine = params[P.FineStyle]; params[P.LiveInputStyle] = S.classicMirror; params[P.CoarseStyle] = 0; params[P.FineStyle] = 0; }
    }
    if (i === P.TargetRole) { const r = rolesOf(v); if (r.length) S.lastRoles = r; }
    if (i === P.Volume || i === P.OutputGainDb || i === P.InputGainDb) audio.applyGains();
    try {
      localStorage.setItem('mrt3.params', JSON.stringify({
        [P.SilenceCountdownSec]: params[P.SilenceCountdownSec], [P.MirrorMode]: params[P.MirrorMode],
        [P.StyleLinked]: params[P.StyleLinked], [P.InputChannelMode]: params[P.InputChannelMode], [P.Volume]: params[P.Volume]}));
    } catch (e) {}
    sendControls();
  }

  function setStyle(coarse, fine) {
    coarse = Math.max(-1, Math.min(1, coarse));
    fine = Math.max(-1, Math.min(1, fine));
    if (mirrorGuided()) { setParam(P.CoarseStyle, coarse); setParam(P.FineStyle, fine); }
    else { S.savedCoarse = coarse; S.savedFine = fine; }
  }
  const coarseNow = () => (mirrorGuided() ? params[P.CoarseStyle] : S.savedCoarse);
  const fineNow = () => (mirrorGuided() ? params[P.FineStyle] : S.savedFine);

  function resetStyleTweaks() {
    setParam(P.StyleVariant, 0); setParam(P.StyleSubVariant, 0); setParam(P.StyleSubSubVariant, 0);
  }

  function setPrompt(tokens, current) {
    S.baseTokens = tokens;
    S.currentPrompt = current;
    resetStyleTweaks();
    sendControls();
    sendSlow();
  }

  async function postJson(path, body) {
    const r = await fetch(SPACE + path, {method: 'POST', headers: {'content-type': 'application/json'}, body: JSON.stringify(body)});
    const j = await r.json();
    if (!r.ok) throw new Error(j.error || r.statusText);
    return j;
  }

  async function textPrompt(text) {
    if (!text) { setPrompt(null, null); return; }
    S.encoderStatus = 1; sendSlow();
    try {
      const {tokens} = await postJson('/embed_text', {text, mapper: !!params[P.UseMusicCoCaMapper]});
      S.encoderStatus = 2;
      setPrompt(tokens, {kind: 'text', name: text});
    } catch (e) {
      S.encoderStatus = 3; S.error = String(e.message || e); sendSlow();
    }
  }

  function pickFile() {
    return new Promise(resolve => {
      const inp = document.createElement('input');
      inp.type = 'file';
      inp.accept = 'audio/*,video/*';
      inp.onchange = () => resolve(inp.files && inp.files[0]);
      inp.click();
    });
  }

  async function decodeTo48k(buf) {
    const tmp = new OfflineAudioContext(2, SR, SR);
    const decoded = await tmp.decodeAudioData(buf);
    if (decoded.sampleRate === SR && decoded.numberOfChannels === 2) return decoded;
    const off = new OfflineAudioContext(2, Math.ceil(decoded.duration * SR), SR);
    const src = off.createBufferSource();
    src.buffer = decoded;
    src.connect(off.destination);
    src.start();
    return off.startRendering();
  }

  async function audioPrompt() {
    const f = await pickFile();
    if (!f) return;
    S.encoderStatus = 1; sendSlow();
    try {
      const ab = await decodeTo48k(await f.arrayBuffer());
      const n = Math.min(ab.length, SR * 10);
      const start = Math.max(0, Math.floor((ab.length - n) / 2));
      const mono = new Float32Array(n);
      const l = ab.getChannelData(0), r = ab.getChannelData(ab.numberOfChannels > 1 ? 1 : 0);
      for (let i = 0; i < n; i++) mono[i] = 0.5 * (l[start + i] + r[start + i]);
      const res = await fetch(SPACE + '/embed_audio', {method: 'POST', headers: {'x-sample-rate': String(SR)}, body: mono.buffer});
      const j = await res.json();
      if (!res.ok) throw new Error(j.error || res.statusText);
      S.encoderStatus = 2;
      setPrompt(j.tokens, {kind: 'audio', name: f.name.replace(/\.[^.]+$/, ''), filename: f.name});
    } catch (e) {
      S.encoderStatus = 3; S.error = String(e.message || e); sendSlow();
    }
  }

  function sendPresets() {
    presetGroups = [
      ...factoryPresets.map(g => ({user: false, name: g.name, presets: g.presets.map(p => ({id: p.id, title: p.title, hasPreview: true, roles: p.roles || []}))})),
      {user: true, presets: userPresets.map(p => ({id: p.id, title: p.title, hasPreview: false, roles: p.roles || []}))},
    ];
    push({promptPresets: presetGroups});
  }
  const presetById = id => factoryPresets.flatMap(g => g.presets).concat(userPresets).find(p => p.id === id);
  const saveUserPresets = () => { try { localStorage.setItem('mrt3.userPresets', JSON.stringify(userPresets)); } catch (e) {} };

  function selectPreset(id) {
    const p = presetById(id);
    if (!p) return;
    const roles = p.roles || [];
    S.baseTokens = p.tokens.slice();
    resetStyleTweaks();
    setParam(P.TargetRole, roleFor(roles));
    S.currentPrompt = {kind: 'preset', name: p.title, id, roles};
    S.encoderStatus = 2;
    sendControls();
    sendSlow();
  }

  const previewAudio = new Audio();
  previewAudio.onended = () => { S.previewing = null; sendSlow(); };
  function playPreview(id) {
    previewAudio.src = `${SPACE}/assets/presets/${encodeURIComponent(id)}.m4a`;
    previewAudio.play().catch(() => {});
    S.previewing = id;
    sendSlow();
  }
  function stopPreview() { previewAudio.pause(); S.previewing = null; sendSlow(); }

  const WORKLET = `
class Io extends AudioWorkletProcessor {
  constructor() {
    super();
    this.N = 48000 * 8;
    this.ring = [new Float32Array(this.N), new Float32Array(this.N)];
    this.pos = 0; this.cap = [new Float32Array(1920), new Float32Array(1920)]; this.capN = 0; this.capStart = 0;
    this.capture = false;
    this.port.onmessage = e => {
      const d = e.data;
      if (d.t === 'w') {
        const L = d.l, R = d.r, n = L.length;
        for (let i = 0; i < n; i++) { const p = d.pos + i; if (p < this.pos) continue; const k = p % this.N; this.ring[0][k] += L[i]; this.ring[1][k] += R[i]; }
      } else if (d.t === 'cap') { this.capture = d.on; this.capN = 0; }
      else if (d.t === 'clear') { this.ring[0].fill(0); this.ring[1].fill(0); }
    };
  }
  process(inputs, outputs) {
    const inp = inputs[0], out = outputs[0], n = out[0].length;
    for (let i = 0; i < n; i++) {
      const k = (this.pos + i) % this.N;
      out[0][i] = this.ring[0][k]; if (out[1]) out[1][i] = this.ring[1][k];
      this.ring[0][k] = 0; this.ring[1][k] = 0;
    }
    if (this.capture) {
      const l = inp && inp[0], r = inp && (inp[1] || inp[0]);
      for (let i = 0; i < n; i++) {
        if (this.capN === 0) this.capStart = this.pos + i;
        this.cap[0][this.capN] = l ? l[i] : 0; this.cap[1][this.capN] = r ? r[i] : 0;
        if (++this.capN === 1920) {
          this.port.postMessage({t: 'in', pos: this.capStart, l: this.cap[0].slice(), r: this.cap[1].slice()});
          this.capN = 0;
        }
      }
    }
    this.pos += n;
    if ((this.pos & 1023) < n) this.port.postMessage({t: 'pos', pos: this.pos, time: currentTime});
    return true;
  }
}
registerProcessor('mrt3-io', Io);`;

  const audio = {
    ctx: null, node: null, gain: null, mic: null, micSrc: null, pos: 0, fileBuf: null, fileFrame: 0,
    async ensure() {
      if (this.ctx) { if (this.ctx.state !== 'running') await this.ctx.resume(); return; }
      this.ctx = new AudioContext({sampleRate: SR, latencyHint: 'interactive'});
      const url = URL.createObjectURL(new Blob([WORKLET], {type: 'text/javascript'}));
      await this.ctx.audioWorklet.addModule(url);
      this.node = new AudioWorkletNode(this.ctx, 'mrt3-io', {numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [2], channelCount: 2, channelCountMode: 'explicit'});
      this.gain = this.ctx.createGain();
      this.node.connect(this.gain).connect(this.ctx.destination);
      this.node.port.onmessage = e => this.onMsg(e.data);
      this.applyGains();
    },
    applyGains() {
      if (!this.gain) return;
      this.gain.gain.value = params[P.Volume];
    },
    async openMic() {
      if (this.micSrc) return;
      const id = S.inputDevices.find(d => d.id === S.inputDeviceId);
      this.mic = await navigator.mediaDevices.getUserMedia({audio: {
        deviceId: id && id.deviceId ? {exact: id.deviceId} : undefined,
        echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: 2}});
      this.micSrc = this.ctx.createMediaStreamSource(this.mic);
      this.micSrc.connect(this.node);
      listDevices();
    },
    closeMic() {
      if (this.micSrc) { this.micSrc.disconnect(); this.micSrc = null; }
      if (this.mic) { this.mic.getTracks().forEach(t => t.stop()); this.mic = null; }
    },
    write(pos, l, r) { this.node.port.postMessage({t: 'w', pos, l, r}); },
    onMsg(d) {
      if (d.t === 'pos') { this.pos = d.pos; pumpFile(); flushFrames(); }
      else if (d.t === 'in' && sess && !S.inputFile) onInputFrame(d.pos, d.l, d.r);
    },
  };

  const rec = {inL: [], inR: [], outL: [], outR: [], frames: 0, max: 25 * 60 * 30,
    reset() { this.inL = []; this.inR = []; this.outL = []; this.outR = []; this.frames = 0; }};

  let sess = null;
  let frameIdx = 0;
  const inMeta = new Map();
  let extraDelay = 0;

  function peaks(l, r) {
    const out = new Array(16).fill(0);
    const b = FRAME / 8;
    for (let k = 0; k < 8; k++) {
      let a = 0, c = 0;
      for (let i = k * b; i < (k + 1) * b; i++) { const x = Math.abs(l[i]), y = Math.abs(r[i]); if (x > a) a = x; if (y > c) c = y; }
      out[k] = a; out[8 + k] = c;
    }
    return out;
  }

  function onInputFrame(pos, l, r) {
    const g = Math.pow(10, params[P.InputGainDb] / 20);
    const mode = params[P.InputChannelMode];
    const L = new Float32Array(FRAME), R = new Float32Array(FRAME);
    for (let i = 0; i < FRAME; i++) {
      let a = l[i] * g, b = r[i] * g;
      if (mode === 1) b = a; else if (mode === 2) a = b;
      L[i] = a; R[i] = b;
    }
    const idx = frameIdx++;
    const pcm = new ArrayBuffer(4 + FRAME * 4);
    const dv = new DataView(pcm);
    dv.setUint32(0, idx, true);
    const s16 = new Int16Array(pcm, 4);
    for (let i = 0; i < FRAME; i++) {
      s16[2 * i] = Math.max(-32768, Math.min(32767, Math.round(L[i] * 32767)));
      s16[2 * i + 1] = Math.max(-32768, Math.min(32767, Math.round(R[i] * 32767)));
    }
    inMeta.set(idx, {pos, sent: performance.now(), wave: peaks(L, R)});
    if (sess.ws && sess.ws.readyState === 1) sess.ws.send(pcm);
    if (rec.frames < rec.max) { rec.inL.push(L); rec.inR.push(R); }
    const comp = S.inputFile ? 0 : Math.round(params[P.IoOffsetFrames] * FRAME);
    pending.push({idx, at: pos - comp, raw: peaks(l, r)});
    for (const k of inMeta.keys()) { if (k < idx - 200) inMeta.delete(k); else break; }
  }

  const outByContent = new Map();
  const pending = [];
  function flushFrames() {
    while (pending.length && pending[0].at + extraDelay <= audio.pos) {
      const f = pending.shift();
      const m = inMeta.get(f.idx);
      if (!m) continue;
      const o = outByContent.get(f.idx);
      outByContent.delete(f.idx);
      const wo = o ? o.wave : new Array(16).fill(0);
      const mx = (a, k) => Math.max(...a.slice(k, k + 8));
      event('frame', {
        rawInPeakL: mx(f.raw, 0), rawInPeakR: mx(f.raw, 8), modelInPeakL: mx(m.wave, 0), modelInPeakR: mx(m.wave, 8),
        outPeakL: mx(wo, 0), outPeakR: mx(wo, 8), waveIn: m.wave, waveOut: wo,
        frameMs: S.frameMs, micBacklogMs: S.backlog * 40, outQueueMs: S.lastRtt, resyncEvents: S.resync,
        staleSteps: S.stale, busyMs: S.frameMs, liveStyleAgeFrames: S.liveAgeFrames < 0 ? -1 : f.idx - S.liveAt,
      });
    }
    if (pending.length > 500) pending.splice(0, pending.length - 500);
  }
  function onOutput(buf) {
    const dv = new DataView(buf);
    const idx = dv.getUint32(0, true);
    S.frameMs = dv.getFloat32(4, true);
    S.backlog = dv.getFloat32(8, true);
    const s16 = new Int16Array(buf, 12);
    const meta = inMeta.get(idx);
    if (!meta) return;
    S.lastRtt = 0.9 * S.lastRtt + 0.1 * (performance.now() - meta.sent);
    const g = Math.pow(10, params[P.OutputGainDb] / 20);
    const L = new Float32Array(FRAME), R = new Float32Array(FRAME);
    for (let i = 0; i < FRAME; i++) { L[i] = (s16[2 * i] / 32768) * g; R[i] = (s16[2 * i + 1] / 32768) * g; }
    const comp = S.inputFile ? 0 : Math.round(params[P.IoOffsetFrames] * FRAME);
    let pos = meta.pos + LEAD * FRAME - comp + extraDelay;
    const margin = Math.round(0.02 * SR);
    if (pos < audio.pos + margin) {
      const add = audio.pos + margin - pos + Math.round(0.04 * SR);
      if (extraDelay + add > SR * 2) { S.stale++; return; }
      extraDelay += add;
      pos += add;
      S.resync++;
    }
    audio.write(pos, L, R);
    outByContent.set(idx + LEAD, {wave: peaks(L, R)});
    if (rec.frames < rec.max) { rec.outL.push(L); rec.outR.push(R); rec.frames++; }
  }

  function pumpFile() {
    if (!sess || !S.inputFile || !audio.fileBuf || !sess.ready) return;
    const ahead = Math.round(1.0 * SR);
    while (sess.fileNextPos <= audio.pos + ahead) {
      const b = audio.fileBuf;
      const L = new Float32Array(FRAME), R = new Float32Array(FRAME);
      const l = b.getChannelData(0), r = b.getChannelData(b.numberOfChannels > 1 ? 1 : 0);
      for (let i = 0; i < FRAME; i++) { const k = (audio.fileFrame * FRAME + i) % b.length; L[i] = l[k]; R[i] = r[k]; }
      audio.fileFrame++;
      const pos = sess.fileNextPos;
      sess.fileNextPos += FRAME;
      const ig = Math.pow(10, params[P.InputGainDb] / 20);
      const mL = L.map(x => x * ig), mR = R.map(x => x * ig);
      audio.write(pos + extraDelay, mL, mR);
      onInputFrame(pos, L, R);
    }
  }

  let clientPromise = null;
  function getClient() {
    if (!clientPromise) {
      clientPromise = import('https://cdn.jsdelivr.net/npm/@gradio/client/dist/index.min.js')
        .then(({Client}) => Client.connect(SPACE, {events: ['data', 'status']}))
        .catch(e => { clientPromise = null; throw e; });
    }
    return clientPromise;
  }
  getClient().catch(() => {});
  const inIframe = window.parent !== window;
  async function zeroGpuReady() {
    if (!inIframe) return;
    for (let i = 0; i < 40 && !window.supports_zerogpu_headers; i++) await new Promise(r => setTimeout(r, 50));
  }

  async function startSession() {
    S.isLoading = true; S.error = ''; delete S.errors.model; sendSlow();
    await audio.ensure();
    if (!S.inputFile) {
      try { await audio.openMic(); } catch (e) {
        S.isLoading = false; S.errors = {...S.errors, audioDevice: 'Microphone access was denied. Allow it, or pick a demo or file input.'}; sendSlow(); return;
      }
      delete S.errors.audioDevice;
    }
    const my = {ready: false, ws: null, job: null, ended: false, fileNextPos: 0};
    sess = my;
    frameIdx = 0; inMeta.clear(); outByContent.clear(); pending.length = 0; extraDelay = 0;
    try {
      const client = await getClient();
      await zeroGpuReady();
      const job = client.submit('/run_session', {controls: JSON.stringify(controls())});
      my.job = job;
      let lastStatus = '';
      for await (const msg of job) {
        if (sess !== my) { try { job.cancel(); } catch (e) {} return; }
        if (msg.type === 'status' && msg.message) lastStatus = msg.message;
        if (msg.type === 'status' && msg.stage === 'error') throw new Error(msg.message || 'GPU session failed');
        if (msg.type !== 'data') continue;
        const d = JSON.parse(msg.data[0]);
        if (d.type === 'busy') throw new Error('All GPU slots are busy. Try again in a minute.');
        if (d.type === 'ready') {
          await openSocket(my, d.token);
          my.until = performance.now() + d.seconds * 1000;
        }
        if (d.type === 'ended') break;
      }
      if (!my.ready) {
        let reason = lastStatus;
        if (!reason) {
          try { await client.predict('/run_session', {controls: '{}'}); } catch (e) { reason = String((e && e.message) || ''); }
        }
        throw new Error(reason || 'Could not start a GPU session. Try again in a moment.');
      }
    } catch (e) {
      if (sess === my) { S.errors = {...S.errors, model: String(e.message || e)}; }
    }
    if (sess === my) {
      const wasPlaying = S.isPlaying && my.ready;
      teardown();
      if (wasPlaying && !S.errors.model) startSession();
      else { S.isPlaying = false; S.isLoading = false; sendSlow(); }
    }
  }

  function openSocket(my, token) {
    return new Promise((resolve, reject) => {
      const u = new URL(SPACE);
      u.protocol = u.protocol === 'https:' ? 'wss:' : 'ws:';
      u.pathname = '/ws';
      u.search = '?token=' + token;
      const ws = new WebSocket(u.toString());
      ws.binaryType = 'arraybuffer';
      my.ws = ws;
      ws.onopen = () => {
        ws.send(JSON.stringify({type: 'controls', ...controls()}));
        my.ready = true;
        S.isLoading = false; S.isPlaying = true;
        my.fileNextPos = audio.pos + Math.round(0.05 * SR);
        audio.node.port.postMessage({t: 'cap', on: !S.inputFile});
        sendSlow();
        resolve();
      };
      ws.onerror = () => reject(new Error('Audio connection failed'));
      ws.onmessage = e => {
        if (typeof e.data !== 'string') { if (sess === my) onOutput(e.data); return; }
        const d = JSON.parse(e.data);
        if (d.type === 'liveStyle') {
          S.liveTokens = d.tokens; S.liveAgeFrames = 0; S.liveAt = frameIdx;
          if (!mirrorGuided()) sendControls();
        } else if (d.type === 'error') reject(new Error(d.message));
      };
      ws.onclose = () => { my.ended = true; };
    });
  }

  function teardown() {
    const my = sess;
    sess = null;
    if (audio.node) { audio.node.port.postMessage({t: 'cap', on: false}); audio.node.port.postMessage({t: 'clear'}); }
    if (my) {
      try { if (my.ws && my.ws.readyState === 1) my.ws.send(JSON.stringify({type: 'stop'})); } catch (e) {}
      try { my.ws && my.ws.close(); } catch (e) {}
      try { my.job && my.job.cancel(); } catch (e) {}
    }
  }

  function setPlaying(on) {
    if (on && !S.isPlaying && !S.isLoading) {
      startSession();
    } else if (!on) {
      teardown();
      S.isPlaying = false; S.isLoading = false;
      if (!S.inputFile) audio.closeMic();
      sendSlow();
    }
  }

  function startSilenceCountdown() {
    S.silenceRemaining = params[P.SilenceCountdownSec];
    S.silenceStarted = false;
    params[P.ForceSilence] = S.silenceRemaining > 0 ? 1 : 0;
    sendControls();
  }

  function resetModel() {
    rec.reset();
    startSilenceCountdown();
    event('timelineReset', null);
    if (sess && sess.ws && sess.ws.readyState === 1) {
      sess.ws.send(JSON.stringify({type: 'controls', reset: true, ...controls()}));
      sess.ws.send(JSON.stringify({type: 'resetLive'}));
      S.liveTokens = null; S.liveAgeFrames = -1;
      extraDelay = 0;
    }
    sendSlow();
  }

  async function useFile(url, name, demo) {
    S.isLoading = true; sendSlow();
    try {
      const buf = typeof url === 'string' ? await (await fetch(url)).arrayBuffer() : await url.arrayBuffer();
      audio.fileBuf = await decodeTo48k(buf);
      audio.fileFrame = 0;
    } catch (e) {
      S.isLoading = false; S.errors = {...S.errors, inputFile: "Couldn't read that audio file."}; sendSlow(); return;
    }
    delete S.errors.inputFile;
    const was = S.isPlaying;
    if (was) setPlaying(false);
    audio.closeMic();
    S.inputFile = name; S.demo = demo; S.isLoading = false;
    resetModel();
    setPlaying(true);
  }

  function useLive() {
    if (!S.inputFile) return;
    setPlaying(false);
    S.inputFile = ''; S.demo = null; audio.fileBuf = null;
    sendSlow();
  }

  async function listDevices() {
    try {
      const devs = (await navigator.mediaDevices.enumerateDevices()).filter(d => d.kind === 'audioinput');
      S.inputDevices = devs.map((d, i) => ({id: i, name: d.label || `Input ${i + 1}`, channels: 2, selected: i === S.inputDeviceId, deviceId: d.deviceId}));
      push({inputDevices: S.inputDevices.map(({deviceId, ...d}) => d)});
    } catch (e) {}
  }

  function wav(Ls, Rs) {
    const n = Ls.length * FRAME;
    const b = new ArrayBuffer(44 + n * 4);
    const v = new DataView(b);
    const w = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
    w(0, 'RIFF'); v.setUint32(4, 36 + n * 4, true); w(8, 'WAVE'); w(12, 'fmt ');
    v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 2, true); v.setUint32(24, SR, true);
    v.setUint32(28, SR * 4, true); v.setUint16(32, 4, true); v.setUint16(34, 16, true); w(36, 'data'); v.setUint32(40, n * 4, true);
    let o = 44;
    for (let f = 0; f < Ls.length; f++) for (let i = 0; i < FRAME; i++) {
      v.setInt16(o, Math.max(-32768, Math.min(32767, Ls[f][i] * 32767)), true);
      v.setInt16(o + 2, Math.max(-32768, Math.min(32767, Rs[f][i] * 32767)), true);
      o += 4;
    }
    return new Blob([b], {type: 'audio/wav'});
  }
  function saveAudio() {
    const n = rec.outL.length;
    const Ls = [], Rs = [];
    for (let f = 0; f < n + LEAD; f++) {
      const L = new Float32Array(FRAME), R = new Float32Array(FRAME);
      const o = f - LEAD;
      if (o >= 0 && o < n) for (let i = 0; i < FRAME; i++) { L[i] += rec.outL[o][i]; R[i] += rec.outR[o][i]; }
      if (f < rec.inL.length) for (let i = 0; i < FRAME; i++) { L[i] += rec.inL[f][i]; R[i] += rec.inR[f][i]; }
      Ls.push(L); Rs.push(R);
    }
    const a = document.createElement('a');
    a.href = URL.createObjectURL(wav(Ls, Rs));
    a.download = `magenta-rt3-${new Date().toISOString().replace(/[:.]/g, '-')}.wav`;
    a.click();
  }

  function handle(msg) {
    const t = msg.type;
    if (t === 'uiReady') {
      sendSlow(true); sendPresets(); push({uiPrefs}); listDevices();
    } else if (t === 'param') setParam(msg.index, msg.value);
    else if (t === 'resetGenerationParams') {
      for (const i of [P.Temperature, P.TopK, P.CfgMusicCoCa, P.CfgAudio, P.DadAlpha, P.CfgRole, P.StyleResolution, P.CoarseFineCutoff, P.StyleVariant, P.StyleSubVariant, P.StyleSubSubVariant]) setParam(i, defaults[i] ?? 0);
      S.classicMirror = defaults[P.LiveInputStyle]; S.savedCoarse = defaults[P.CoarseStyle]; S.savedFine = defaults[P.FineStyle];
      if (mirrorGuided()) { setParam(P.CoarseStyle, S.savedCoarse); setParam(P.FineStyle, S.savedFine); setParam(P.LiveInputStyle, 0); }
      else { setParam(P.LiveInputStyle, S.classicMirror); setParam(P.CoarseStyle, 0); setParam(P.FineStyle, 0); }
      const roles = S.currentPrompt && S.currentPrompt.roles;
      setParam(P.TargetRole, roles ? roleFor(roles) : defaults[P.TargetRole]);
    } else if (t === 'textPrompt') textPrompt((msg.value || '').trim());
    else if (t === 'clearPrompt') setPrompt(null, null);
    else if (t === 'loadAudioPrompt') audioPrompt();
    else if (t === 'setRoles') setParam(P.TargetRole, roleFor(msg.roles));
    else if (t === 'toggleRole') {
      const r = rolesOf(params[P.TargetRole]);
      const i = r.indexOf(msg.role);
      if (i >= 0) r.splice(i, 1); else r.push(msg.role);
      setParam(P.TargetRole, roleFor(r));
    } else if (t === 'toggleAutoRole') {
      const autoOn = rolesOf(params[P.TargetRole]).length === 0;
      setParam(P.TargetRole, roleFor(autoOn ? (S.lastRoles || ROLE_NAMES) : []));
    } else if (t === 'setMirror') {
      const p = Math.max(0, Math.min(1, msg.value));
      if (mirrorGuided()) setStyle(2 * p - 1, 2 * p - 1); else setParam(P.LiveInputStyle, p);
    } else if (t === 'setCoarseStyle' || t === 'setFineStyle') {
      if (params[P.StyleLinked]) setStyle(msg.value, msg.value);
      else if (t === 'setCoarseStyle') setStyle(msg.value, fineNow());
      else setStyle(coarseNow(), msg.value);
    } else if (t === 'toggleStyleLink') {
      const on = !params[P.StyleLinked];
      setParam(P.StyleLinked, on ? 1 : 0);
      if (on) { const a = (coarseNow() + fineNow()) / 2; setStyle(a, a); }
    } else if (t === 'selectPreset') selectPreset(msg.id);
    else if (t === 'savePreset') {
      const {preset} = styleTokens();
      if (!preset.some(x => x >= 0)) return;
      const id = 'u' + Math.random().toString(36).slice(2, 10);
      userPresets.push({id, title: msg.title, tokens: preset, roles: rolesOf(params[P.TargetRole])});
      saveUserPresets(); sendPresets(); selectPreset(id); event('presetSaved', id);
    } else if (t === 'renamePreset') {
      const p = userPresets.find(x => x.id === msg.id);
      if (p) { p.title = msg.title; saveUserPresets(); sendPresets(); }
    } else if (t === 'deletePreset') {
      userPresets = userPresets.filter(x => x.id !== msg.id);
      saveUserPresets(); sendPresets();
      if (S.currentPrompt && S.currentPrompt.id === msg.id) { S.currentPrompt = {...S.currentPrompt, kind: 'unsaved'}; delete S.currentPrompt.id; }
    } else if (t === 'reorderPresets') {
      userPresets = msg.ids.map(id => userPresets.find(p => p.id === id)).filter(Boolean);
      saveUserPresets(); sendPresets();
    } else if (t === 'playPreview') playPreview(msg.id);
    else if (t === 'stopPreview') stopPreview();
    else if (t === 'pickInputFile') pickFile().then(f => f && useFile(f, f.name, null));
    else if (t === 'clearInputFile') useLive();
    else if (t === 'startDemo') useFile(`${SPACE}/assets/demo/demo${msg.index}.m4a`, `demo${msg.index}.m4a`, msg.index);
    else if (t === 'togglePlay') setPlaying(msg.value === undefined ? !S.isPlaying : !!msg.value);
    else if (t === 'resetModel') resetModel();
    else if (t === 'listDevices') listDevices();
    else if (t === 'setInputDevice') {
      S.inputDeviceId = msg.id;
      if (audio.micSrc) { audio.closeMic(); audio.openMic(); }
      listDevices();
    } else if (t === 'saveAudio') saveAudio();
    else if (t === 'startCalibration') {
      push({calibrationResult: {success: false, error: 'Calibration needs the desktop app. Use the offset stepper to line the output up by ear.'}});
    } else if (t === 'setUiPref') {
      uiPrefs = {...uiPrefs, [msg.key]: msg.value};
      try { localStorage.setItem('mrt3.uiPrefs', JSON.stringify(uiPrefs)); } catch (e) {}
    }
    sendSlow();
  }

  function badge() {
    const el = document.createElement('div');
    el.id = 'mrt3-badge';
    el.style.cssText = 'position:fixed;left:50%;bottom:10px;transform:translateX(-50%);z-index:9999;font:12px/1.4 system-ui,sans-serif;background:rgba(20,20,20,.82);color:#fff;padding:6px 12px;border-radius:999px;pointer-events:none;white-space:nowrap';
    document.body.appendChild(el);
    const render = () => {
      let t;
      const err = S.errors.model || S.errors.audioDevice || S.errors.inputFile;
      if (err && !S.isPlaying && !S.isLoading) t = err;
      else if (S.isLoading) t = 'Starting a ZeroGPU session...';
      else if (S.isPlaying) t = `Live on ZeroGPU \u00b7 ${S.sessionLeft ?? ''}s left in this session (renews automatically) \u00b7 ${Math.round(S.frameMs)} ms/frame \u00b7 ${Math.round(S.lastRtt)} ms round trip`;
      else t = 'Magenta RealTime 3 \u00b7 PyTorch on ZeroGPU \u00b7 press Play, or try a Demo. Use headphones with a mic.';
      if (el.textContent !== t) el.textContent = t;
    };
    setInterval(render, 250);
    render();
  }
  if (document.body) badge(); else document.addEventListener('DOMContentLoaded', badge);

  window.__mrt3 = {S, rec, params, get extraDelay() { return extraDelay; }};

  window.webkit = {messageHandlers: {auHost: {postMessage: msg => {
    try { handle(msg); } catch (e) { console.error('[host]', e); }
  }}}};

  fetch(`${SPACE}/assets/presets/presets.json`).then(r => r.json()).then(g => { factoryPresets = g; sendPresets(); }).catch(() => {});

  let lastTick = performance.now();
  let autoElapsed = 0;
  setInterval(() => {
    const now = performance.now();
    const dt = (now - lastTick) / 1000;
    lastTick = now;
    if (S.isPlaying && !S.isLoading) {
      if (S.silenceRemaining >= 0) {
        S.silenceStarted = true;
        S.silenceRemaining -= dt;
        if (S.silenceRemaining <= 0) { S.silenceRemaining = -1; params[P.ForceSilence] = 0; sendControls(); }
      }
      const on = [[P.AutoIncrementVariant, P.StyleVariant], [P.AutoIncrementSubVariant, P.StyleSubVariant], [P.AutoIncrementSubSubVariant, P.StyleSubSubVariant]].filter(([a]) => params[a]);
      if (on.length) {
        autoElapsed += dt;
        if (autoElapsed >= params[P.AutoIncrementIntervalSec]) {
          autoElapsed = 0;
          for (const [, v] of on) setParam(v, (params[v] + 1) % 1024);
        }
      }
      if (sess && sess.until) {
        const left = Math.max(0, Math.round((sess.until - now) / 1000));
        if (left !== S.sessionLeft) { S.sessionLeft = left; window.dispatchEvent(new CustomEvent('mrt3-session', {detail: left})); }
      }
    }
    sendSlow();
  }, 40);
})();

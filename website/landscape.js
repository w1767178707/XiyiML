(() => {
  'use strict';

  const canvas = document.getElementById('surface');
  const slider = document.getElementById('step');
  const play = document.getElementById('play');
  if (!canvas || !slider || !play) return;

  const states = [];
  let w = -0.6;
  let b = -0.6;
  for (let step = 0; step <= 30; step++) {
    const loss = (2 / 3) * (w - 2) ** 2 + (b - 1) ** 2;
    states.push({ w, b, loss });
    w -= 0.1 * (4 / 3) * (w - 2);
    b -= 0.1 * 2 * (b - 1);
  }

  const context = canvas.getContext('2d');
  const background = document.createElement('canvas');
  const maxLoss = 10;
  const wRadius = Math.sqrt(1.5 * maxLoss);
  const bRadius = Math.sqrt(maxLoss);
  const yaw = 0.49;
  const cos = Math.cos(yaw);
  const sin = Math.sin(yaw);
  const tau = 2 * Math.PI;
  const mono = 'ui-monospace, Consolas, monospace';
  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)');
  const nodes = Object.fromEntries(['metric-loss', 'metric-w', 'metric-b', 'epoch'].map(id =>
    [id, document.getElementById(id)]));
  let width = 0;
  let height = 0;
  let dpr = 1;
  let project;
  let step = Math.min(30, Math.max(0, Math.round(Number(slider.value) || 0)));
  let timer;

  function line(ctx, points, color, weight = 1) {
    ctx.strokeStyle = color;
    ctx.lineWidth = weight;
    ctx.beginPath();
    points.forEach(([x, y], index) => {
      if (index === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  }

  function projection(u, v, loss) {
    const across = cos * u + sin * v;
    const depth = -sin * u + cos * v;
    return [across, 0.52 * depth - 1.08 * loss - 0.22 * across];
  }

  function ring(radius, pointCount) {
    return Array.from({ length: pointCount + 1 }, (_, i) => {
      const angle = tau * i / pointCount;
      return project(radius * Math.cos(angle), radius * Math.sin(angle), radius ** 2);
    });
  }

  function drawAxes(ctx) {
    const edge = 0.88;
    const ground = (u, v) => project(u, v, -0.08);
    ctx.lineCap = 'round';
    ctx.setLineDash([2, 5]);
    for (const t of [-edge, -edge / 2, 0, edge / 2, edge]) {
      line(ctx, [ground(t, -edge), ground(t, edge)], '#a8b2c32e', 0.7);
      line(ctx, [ground(-edge, t), ground(edge, t)], '#a8b2c32e', 0.7);
    }
    ctx.setLineDash([]);
    const axisColor = '#a5afbe85';
    line(ctx, [ground(-edge, edge), ground(1.03, edge)], axisColor, 0.75);
    line(ctx, [ground(-edge, -edge), ground(-edge, 1.04)], axisColor, 0.75);
    const axisW = -1.06, axisB = -0.45;
    const zAxis = loss => project(axisW, axisB, loss);
    line(ctx, [zAxis(-0.08), zAxis(1.04)], axisColor, 0.75);
    const label = (value, [x, y], dx, dy, color = '#aab2bf') => {
      ctx.fillStyle = color;
      ctx.fillText(value, x + dx, y + dy);
    };
    ctx.font = `10px ${mono}`;
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'center';
    for (const value of [0, 2, 4]) {
      const u = (value - 2) / wRadius;
      const point = ground(u, edge);
      line(ctx, [point, ground(u, edge + 0.038)], axisColor, 0.8);
      label(value, point, 1, 10);
    }
    for (const value of [-1, 1, 3]) {
      const v = (value - 1) / bRadius;
      const point = ground(-edge, v);
      line(ctx, [point, ground(-edge - 0.026, v)], axisColor, 0.8);
      label(value, point, -8, 5);
    }
    ctx.textAlign = 'right';
    for (const value of [0, 5, 10]) {
      const point = zAxis(value / maxLoss);
      line(ctx, [point, [point[0] - 3, point[1]]], axisColor, 0.8);
      label(value, point, -6, 0);
    }
    ctx.font = `11px ${mono}`;
    ctx.textAlign = 'center';
    label('w', ground(1.03, edge), 6, 0, '#dce1e7');
    label('b', ground(-edge, 1.04), 3, 7, '#dce1e7');
    label('MSE', zAxis(1.04), 0, -9, '#dce1e7');
  }

  function drawSurface(ctx) {
    const outline = ring(1, 160);
    // A ruled mesh samples constant w and b over an equal-loss boundary.
    const tint = ctx.createLinearGradient(width * 0.16, 0, width * 0.86, height * 0.65);
    tint.addColorStop(0, 'rgba(80,212,250,.16)');
    tint.addColorStop(0.35, 'rgba(56,132,252,.30)');
    tint.addColorStop(0.65, 'rgba(83,75,242,.30)');
    tint.addColorStop(1, 'rgba(158,141,254,.17)');
    for (let i = 1; i < 64; i++) {
      const r0 = (i - 1) / 64, r1 = i / 64;
      ctx.beginPath();
      ring(r0, 100).forEach(([x, y], j) => j ? ctx.lineTo(x, y) : ctx.moveTo(x, y));
      ctx.closePath();
      ring(r1, 100).forEach(([x, y], j) => j ? ctx.lineTo(x, y) : ctx.moveTo(x, y));
      ctx.closePath();
      ctx.fillStyle = tint;
      ctx.fill('evenodd');
    }
    const wire = ctx.createLinearGradient(width * 0.13, height * 0.65, width * 0.85, height * 0.2);
    wire.addColorStop(0, '#c1fcffde');
    wire.addColorStop(0.26, '#6ee6ffe8');
    wire.addColorStop(0.54, '#65a6ffec');
    wire.addColorStop(0.77, '#978bfbd4');
    wire.addColorStop(1, '#c8c1ffdd');
    for (let strip = -21; strip <= 21; strip++) {
      const value = strip / 21.5;
      const extent = Math.sqrt(1 - value ** 2);
      const wLine = [], bLine = [];
      for (let j = 0; j <= 50; j++) {
        const other = extent * (2 * j / 50 - 1);
        const normalizedLoss = value ** 2 + other ** 2;
        wLine.push(project(value, other, normalizedLoss));
        bLine.push(project(other, value, normalizedLoss));
      }
      ctx.globalAlpha = strip % 4 === 0 ? 0.97 : 0.72;
      line(ctx, wLine, wire, strip % 4 === 0 ? 0.88 : 0.64);
      ctx.globalAlpha *= 0.8;
      line(ctx, bLine, wire, strip % 4 === 0 ? 0.85 : 0.62);
    }
    ctx.globalAlpha = 1;
    line(ctx, outline, '#a5dfff', 1.1);
    ctx.setLineDash([2, 4]);
    line(ctx, ring(Math.sqrt(0.5), 100), '#b5e3ff85', 0.9);
    ctx.setLineDash([]);
  }

  function resize() {
    if (!context) return;
    const box = canvas.getBoundingClientRect();
    if (!box.width || !box.height) return;
    const ratio = Math.min(3, window.devicePixelRatio || 1);
    const newWidth = Math.round(box.width), newHeight = Math.round(box.height);
    if (newWidth === width && newHeight === height && ratio === dpr) return;
    width = newWidth;
    height = newHeight;
    dpr = ratio;
    canvas.width = background.width = Math.round(width * dpr);
    canvas.height = background.height = Math.round(height * dpr);
    const scaleX = (width - 32) / 2.72;
    const scaleY = (height - 34) / 2.56;
    project = (u, v, z) => {
      const [x, y] = projection(u, v, z);
      return [width * 0.5 + x * scaleX, 8 + (y + 1.70) * scaleY];
    };
    const ctx = background.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    drawAxes(ctx);
    drawSurface(ctx);
    drawState();
  }

  function drawState() {
    if (!project || !context) return;
    const ctx = context;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(background, 0, 0);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const path = states.map(s => project((s.w - 2) / wRadius, (s.b - 1) / bRadius, s.loss / maxLoss));
    ctx.lineJoin = ctx.lineCap = 'round';
    ctx.setLineDash([2, 4]);
    line(ctx, path, '#dcfbffb8', 1.3);
    ctx.setLineDash([]);
    line(ctx, path.slice(0, step + 1), '#102240dd', 4);
    line(ctx, path.slice(0, step + 1), '#dfffff', 2);
    for (let i = 0; i < step; i += 3) {
      ctx.fillStyle = '#b2f8ff';
      ctx.beginPath();
      ctx.arc(...path[i], 1.7, 0, tau);
      ctx.fill();
    }
    const [x, y] = path[step];
    const glow = ctx.createRadialGradient(x, y, 0, x, y, 15);
    glow.addColorStop(0, '#b4ffffaa');
    glow.addColorStop(1, '#5befff00');
    ctx.fillStyle = glow;
    ctx.fillRect(x - 15, y - 15, 30, 30);
    ctx.beginPath();
    ctx.arc(x, y, 7, 0, tau);
    ctx.strokeStyle = '#c9fdffd9';
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(x, y, 3.6, 0, tau);
    ctx.fillStyle = '#e7ffff';
    ctx.fill();
  }

  function controls() {
    const en = document.documentElement.lang.startsWith('en');
    const label = timer !== undefined ? (en ? 'Pause' : '暂停') : (en ? 'Play' : '播放');
    play.setAttribute('aria-pressed', String(timer !== undefined));
    play.setAttribute('aria-label', label);
    const icon = play.querySelector('[data-play-icon]');
    const text = play.querySelector('[data-play-label]');
    if (text) text.textContent = label;
    if (icon) icon.textContent = timer !== undefined ? 'Ⅱ' : '▶';
    slider.setAttribute('aria-valuetext', en ? `Step ${step} of 30` : `第 ${step} 步，共 30 步`);
  }

  function update(value) {
    step = value;
    slider.value = String(value);
    const state = states[step];
    if (nodes['metric-w']) nodes['metric-w'].textContent = state.w.toFixed(3);
    if (nodes['metric-b']) nodes['metric-b'].textContent = state.b.toFixed(3);
    if (nodes['metric-loss']) nodes['metric-loss'].textContent = state.loss.toFixed(4);
    if (nodes.epoch) nodes.epoch.textContent = String(step).padStart(2, '0');
    controls();
    drawState();
  }

  function stop() {
    clearInterval(timer);
    timer = undefined;
    controls();
  }

  slider.min = '0';
  slider.max = '30';
  slider.step = '1';
  slider.addEventListener('input', () => { stop(); update(Number(slider.value)); });
  play.addEventListener('click', () => {
    if (timer !== undefined) { stop(); return; }
    if (step === 30) update(0);
    timer = setInterval(() => {
      update(step + 1);
      if (step === 30) stop();
    }, reduced.matches ? 580 : 220);
    controls();
  });
  document.addEventListener('visibilitychange', () => { if (document.hidden) stop(); });
  document.addEventListener('xiyi-language', controls);
  window.addEventListener('xiyi-language', controls);
  window.addEventListener('resize', resize);
  if (window.ResizeObserver) new ResizeObserver(resize).observe(canvas);
  update(step);
  resize();
})();

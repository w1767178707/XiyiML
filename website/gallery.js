(() => {
  "use strict";

  const mono = '"IBM Plex Mono", "Cascadia Code", Consolas, monospace';

  function label(ctx, text, x, y, color, align = "left") {
    ctx.fillStyle = color;
    ctx.textAlign = align;
    ctx.fillText(text, x, y);
  }

  function line(ctx, x1, y1, x2, y2) {
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();
  }

  function model(ctx) {
    const columns = [
      { x: 62, rows: [46, 91], color: "#1461cd" },
      { x: 184, rows: Array.from({ length: 8 }, (_, i) => 18 + 14 * i), color: "#1589af" },
      { x: 306, rows: [46, 91], color: "#154f9c" },
    ];
    for (let i = 1; i < columns.length; i++) {
      const prev = columns[i - 1];
      const next = columns[i];
      const ink = ctx.createLinearGradient(prev.x, 0, next.x, 0);
      ink.addColorStop(0, i === 1 ? "#307edc92" : "#269bbd8c");
      ink.addColorStop(1, i === 1 ? "#2ca9c688" : "#2369c190");
      ctx.strokeStyle = ink;
      ctx.lineWidth = 1.15;
      for (const y1 of prev.rows) {
        for (const y2 of next.rows) line(ctx, prev.x, y1, next.x, y2);
      }
    }
    for (const [i, { x, rows, color }] of columns.entries()) {
      for (const [j, y] of rows.entries()) {
        const radius = i === 1 ? 4.2 : 8;
        ctx.beginPath();
        ctx.arc(x, y, radius, 0, 2 * Math.PI);
        ctx.fillStyle = i === 1 ? "#d1f8fc" : "#ffffff";
        ctx.fill();
        ctx.lineWidth = 1.8;
        ctx.strokeStyle = color;
        ctx.stroke();
        if (i !== 1) {
          ctx.beginPath();
          ctx.arc(x, y, 3.1, 0, 2 * Math.PI);
          ctx.fillStyle = color;
          ctx.fill();
          ctx.font = `12px ${mono}`;
          label(ctx, `${i === 0 ? "x" : "y"}${j + 1}`, x + (i === 0 ? -15 : 15), y + 4,
            "#235280", i === 0 ? "right" : "left");
        }
      }
    }
  }

  function gradient(ctx) {
    const xAt = x => 186 + x * 43;
    const yAt = y => 67 - y * 40;
    ctx.strokeStyle = "#a79ac7";
    ctx.lineWidth = 1;
    line(ctx, 28, yAt(0), 345, yAt(0));
    line(ctx, xAt(0), 14, xAt(0), 120);
    ctx.font = `10px ${mono}`;
    for (const x of [-3, -2, -1, 1, 2, 3]) {
      line(ctx, xAt(x), 64, xAt(x), 70);
    }
    for (const y of [-1, 1]) line(ctx, 182, yAt(y), 190, yAt(y));
    for (const [fn, ink, dash] of [
      [Math.tanh, "#5c38af", []],
      [x => 1 - Math.tanh(x) ** 2, "#884bbc", [5, 4]],
    ]) {
      ctx.beginPath();
      for (let i = 0; i <= 180; i++) {
        const x = -3.5 + (7 * i) / 180;
        const px = xAt(x);
        const py = yAt(fn(x));
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.strokeStyle = ink;
      ctx.lineWidth = dash.length ? 2.2 : 3;
      ctx.lineJoin = "round";
      ctx.lineCap = "round";
      ctx.setLineDash(dash);
      ctx.stroke();
    }
    ctx.setLineDash([]);
    ctx.font = "italic 17px Georgia, serif";
    label(ctx, "f", 324, 21, "#46298e");
    label(ctx, "f′", 208, 27, "#783d9f");
    ctx.font = `11px ${mono}`;
    label(ctx, "x", 345, 82, "#73618a");
  }

  function weights(ctx) {
    const cells = [
      ["0.5", "−0.25", "0.125", "0.25"],
      ["−1", "0.5", "0.25", "−0.125"],
    ];
    const xs = [40, 95, 150, 258];
    ctx.font = `600 13px ${mono}`;
    label(ctx, "weight", 40, 28, "#13635a");
    label(ctx, "bias", 258, 28, "#13635a");
    for (const [index, values] of cells.entries()) {
      for (const [col, val] of values.entries()) {
        const x = xs[col];
        const y = 39 + index * 34;
        const width = col === 3 ? 69 : 49;
        ctx.beginPath();
        ctx.roundRect(x, y, width, 27, 3.5);
        ctx.fillStyle = val.startsWith("−") ? "#dcf5f0" : "#bcf0df";
        ctx.fill();
        ctx.strokeStyle = "#459e8b";
        ctx.lineWidth = 1;
        ctx.stroke();
        ctx.font = `13px ${mono}`;
        label(ctx, val, x + width / 2, y + 18, "#165449", "center");
      }
    }
    ctx.font = `11px ${mono}`;
    label(ctx, "F32  [2, 3]", 40, 118, "#367267");
    label(ctx, "F32  [2]", 258, 118, "#367267");
  }

  const diagrams = {
    model: { draw: model, colors: ["#eaf1ff", "#cfe7fc", "#ddf9fa"], grid: "#3576ae21" },
    gradient: { draw: gradient, colors: ["#eae5ff", "#f3edfc", "#e3def7"], grid: "#8272ad29" },
    weights: { draw: weights, colors: ["#def4e9", "#d0f1e6", "#e3f8f3"], grid: "#36856c23" },
  };

  function draw(canvas) {
    const diagram = diagrams[canvas.dataset.diagram];
    const { width, height } = canvas.getBoundingClientRect();
    if (!diagram || !width || !height) return;
    const scale = Math.min(window.devicePixelRatio || 1, 3);
    const w = Math.round(width * scale);
    const h = Math.round(height * scale);
    if (canvas.width !== w) canvas.width = w;
    if (canvas.height !== h) canvas.height = h;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(scale, 0, 0, scale, 0, 0);
    const fill = ctx.createLinearGradient(0, 0, width, height);
    diagram.colors.forEach((color, i) => fill.addColorStop(i / 2, color));
    ctx.fillStyle = fill;
    ctx.fillRect(0, 0, width, height);
    ctx.fillStyle = diagram.grid;
    for (let x = width / 2 % 13; x < width; x += 13) {
      for (let y = height / 2 % 13; y < height; y += 13) ctx.fillRect(x, y, 1, 1);
    }
    const fit = Math.min(width / 370, height / 134);
    ctx.save();
    ctx.translate((width - fit * 370) / 2, (height - fit * 134) / 2);
    ctx.scale(fit, fit);
    diagram.draw(ctx);
    ctx.restore();
  }

  const canvases = document.querySelectorAll("canvas[data-diagram]");
  const redraw = () => canvases.forEach(draw);
  if ("ResizeObserver" in window) {
    const observer = new ResizeObserver(entries => entries.forEach(entry => draw(entry.target)));
    canvases.forEach(canvas => observer.observe(canvas));
  }
  window.addEventListener("resize", redraw, { passive: true });
  redraw();
})();

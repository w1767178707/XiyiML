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

  function sequence(ctx) {
    ctx.font = `13px ${mono}`;
    ctx.strokeStyle = "#775ab0";
    ctx.lineWidth = 1.6;
    for (let i = 0; i < 4; i++) {
      const x = 62 + 82 * i;
      label(ctx, "x" + (i + 1), x, 121, "#472689", "center");
      label(ctx, "y" + (i + 1), x, 23, "#472689", "center");
      line(ctx, x, 105, x, 30);
      line(ctx, x - 4, 35, x, 30);
      line(ctx, x + 4, 35, x, 30);
      if (i < 3) {
        line(ctx, x + 20, 66, x + 59, 66);
        line(ctx, x + 53, 62, x + 59, 66);
        line(ctx, x + 53, 70, x + 59, 66);
      }
      ctx.beginPath();
      ctx.roundRect(x - 21, 49, 42, 34, 7);
      ctx.fillStyle = "#fff";
      ctx.fill();
      ctx.stroke();
      label(ctx, "h" + (i + 1), x, 71, "#533098", "center");
    }
  }

  function spikes(ctx) {
    ctx.font = `11px ${mono}`;
    ctx.lineWidth = 1.3;
    ctx.strokeStyle = "#329782";
    line(ctx, 30, 112, 338, 112);
    line(ctx, 30, 32, 338, 32);
    ctx.setLineDash([4, 4]);
    line(ctx, 30, 62, 338, 62);
    ctx.setLineDash([]);
    label(ctx, "V", 17, 93, "#205e5c");
    label(ctx, "S", 17, 31, "#205e5c");
    ctx.lineWidth = 2.4;
    let v = 0;
    for (let t = 0; t < 24; t++) {
      const x = 30 + t * 12.8;
      const charged = v * 0.5 + 0.62 + Math.sin(t * 0.77) * 0.11;
      ctx.strokeStyle = "#136a6b";
      line(ctx, x, 112 - 50 * v, x + 12.8, 112 - 50 * charged);
      v = charged;
      if (v < 1) continue;
      line(ctx, x + 12.8, 112 - 50 * v, x + 12.8, 112);
      ctx.strokeStyle = "#007858";
      line(ctx, x + 12.8, 32, x + 12.8, 12);
      v = 0;
    }
  }
  // Five compartments and one graded synapse, as in fit_cable.rs.
  function cable(ctx) {
    ctx.font = `13px ${mono}`;
    ctx.lineCap = "round";
    ctx.strokeStyle = "#a94a2d";
    ctx.lineWidth = 1.8;
    for (const [y, input] of [[28, "I1"], [106, "I2"]]) {
      label(ctx, input, 14, y + 4, "#803916");
      line(ctx, 38, y, 58, y);
      line(ctx, 53, y - 4, 58, y);
      line(ctx, 53, y + 4, 58, y);
    }
    ctx.lineWidth = 7;
    line(ctx, 74, 28, 144, 67);
    line(ctx, 74, 106, 144, 67);
    line(ctx, 144, 67, 206, 67);
    ctx.lineWidth = 2;
    for (const [x, y, radius] of [[74, 28, 8], [74, 106, 8], [144, 67, 10], [206, 67, 21], [322, 67, 19]]) {
      ctx.beginPath();
      ctx.arc(x, y, radius, 0, Math.PI * 2);
      ctx.fillStyle = "#fff";
      ctx.fill();
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(x, y, radius * 0.4, 0, Math.PI * 2);
      ctx.fillStyle = "#db7140";
      ctx.fill();
    }
    line(ctx, 227, 67, 291, 67);
    line(ctx, 284, 61, 291, 67);
    line(ctx, 284, 73, 291, 67);
    label(ctx, "+", 260, 57, "#803916", "center");
  }

  const diagrams = {
    model: { draw: model, colors: ["#eaf1ff", "#cfe7fc", "#ddf9fa"], grid: "#3576ae21" },
    sequence: { draw: sequence, colors: ["#eae5ff", "#f3edfc", "#e3def7"], grid: "#8272ad29" },
    spikes: { draw: spikes, colors: ["#def4e9", "#d0f1e6", "#e3f8f3"], grid: "#36856c23" },
    cable: { draw: cable, colors: ["#ffefdb", "#ffebdf", "#ffe3d5"], grid: "#ae603523" },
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

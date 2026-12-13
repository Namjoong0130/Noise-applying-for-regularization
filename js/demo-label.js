// Demo 3: noise on the outputs (label smoothing).
(() => {
  const data = window.DATA.label;
  const K = data.classes;
  const { blue, muted } = Plot.COLOR;
  const CLASS_COLORS = ["#56B4E9", "#D55E00", "#FFFFFF"];
  const $ = (id) => document.getElementById(id);
  const last = data.steps.length - 1;
  const state = { level: data.levels.indexOf(0.1), step: last, seed: 0, pytorch: false };

  // The same targets in PyTorch's convention, (1 - r) * onehot + r / K, need
  // r = rho * K / (K - 1). Switching only renames the slider value.
  const shownRho = (rho) => (state.pytorch ? (rho * K) / (K - 1) : rho);

  const controls = $("label-controls");
  const rhoSlider = UI.slider(controls, "Label smoothing ρ =", data.levels, state.level,
    (v) => shownRho(v).toFixed(state.pytorch ? 3 : 2), (i) => { state.level = i; update(); });
  UI.buttons(controls, "Convention", ["Slide", "PyTorch"], 0, (i) => {
    state.pytorch = i === 1;
    rhoSlider.refresh();
    update();
  });
  UI.stepPlayer(controls, data.steps, (i) => { state.step = i; update(); }, { smooth: true, duration: 4000 });
  UI.buttons(controls, "Dataset", data.points.map((_, i) => String(i + 1)), 0, (i) => {
    state.seed = i;
    preloadSeed(i);
    update();
  });

  // ------------------------------------------------------------ confidence maps
  const images = {};
  function sheet(seed, step) {
    const name = `data/maps/seed${seed}_t${step}.png`;
    if (!images[name]) {
      images[name] = new Image();
      images[name].onload = update;
      images[name].src = name;
    }
    return images[name];
  }

  function preloadSeed(seed) {
    for (let t = 0; t < data.steps.length; t++) sheet(seed, t);
  }

  let hoverMap = null;   // { nx, ny } in [0, 1] shared across both confidence maps

  function drawMap(canvas, level) {
    const idx = Math.min(last, Math.max(0, Math.round(state.step)));
    const image = sheet(state.seed, idx);
    if (!image.complete || !image.naturalWidth) return;   // drawn again once loaded
    const size = canvas.width, side = data.mapSide, context = canvas.getContext("2d");
    context.drawImage(image, (level % data.mapColumns) * side, Math.floor(level / data.mapColumns) * side,
      side, side, 0, 0, size, size);
    const place = (v) => ((v + data.mapRange) / (2 * data.mapRange)) * size;
    data.points[state.seed].forEach(([x, y], i) => {
      const label = data.given[state.seed][i];
      const wrong = label !== data.true[state.seed][i];
      const px = place(x), py = size - place(y), r = wrong ? 11 : 7;
      context.beginPath();
      if (label === 0) context.arc(px, py, r, 0, 2 * Math.PI);
      else if (label === 1) context.rect(px - r * 0.9, py - r * 0.9, r * 1.8, r * 1.8);
      else {
        context.moveTo(px, py - r * 1.2);
        context.lineTo(px + r * 1.1, py + r * 0.8);
        context.lineTo(px - r * 1.1, py + r * 0.8);
        context.closePath();
      }
      context.fillStyle = CLASS_COLORS[label];
      context.strokeStyle = "#000";
      context.lineWidth = wrong ? 4 : 1.5;
      context.fill();
      context.stroke();
    });
    if (hoverMap) {
      const hx = hoverMap.nx * size, hy = hoverMap.ny * size;
      context.save();
      context.strokeStyle = "rgba(255, 255, 255, 0.85)";
      context.lineWidth = 2;
      context.setLineDash([6, 5]);
      context.beginPath();
      context.moveTo(hx, 0); context.lineTo(hx, size);
      context.moveTo(0, hy); context.lineTo(size, hy);
      context.stroke();
      context.setLineDash([]);
      context.beginPath();
      context.arc(hx, hy, 8, 0, 2 * Math.PI);
      context.strokeStyle = "#0b0f16";
      context.lineWidth = 4;
      context.stroke();
      context.strokeStyle = "#2ec492";
      context.lineWidth = 2.5;
      context.stroke();
      context.restore();
    }
  }

  for (const id of ["label-left", "label-right"]) {
    const canvas = $(id);
    canvas.addEventListener("pointermove", (e) => {
      const rect = canvas.getBoundingClientRect();
      hoverMap = {
        nx: Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width)),
        ny: Math.min(1, Math.max(0, (e.clientY - rect.top) / rect.height)),
      };
      drawMap($("label-left"), 0);
      drawMap($("label-right"), state.level);
    });
    canvas.addEventListener("pointerleave", () => {
      hoverMap = null;
      drawMap($("label-left"), 0);
      drawMap($("label-right"), state.level);
    });
  }

  // -------------------------------------------------------------------- charts
  const metricChart = (id, range, label) => Plot.create($(id), {
    x: [0, 0.4], y: range, height: 230, xLabel: "ρ (slide convention)", yLabel: label, description: `${label} against rho` });
  const entropy = metricChart("label-ce", [0, 1.6], "test cross-entropy");
  const accuracy = metricChart("label-acc", [0.7, 0.95], "test accuracy");
  const table = UI.table($("label-table"), ["ρ", "accuracy", "cross-entropy", "mean max prob.", "train logit gap"],
    () => data.levels.map((v, i) => [v.toFixed(2), ...["accuracy", "crossEntropy", "confidence", "gap"]
      .map((name) => UI.atStep(data[name].mean[i], state.step).toFixed(3))]));

  function update() {
    const { level, step, seed } = state;
    const rho = data.levels[level];
    drawMap($("label-left"), 0);
    drawMap($("label-right"), level);
    const baseCE = UI.atStep(data.crossEntropy.seeds[0][seed], step);
    const metrics = (i, showDiff) => {
      const value = (name) => UI.atStep(data[name].seeds[i][seed], step);
      const r = data.levels[i];
      const optimal = r > 0 ? Math.log(((1 - r) * (K - 1)) / r).toFixed(2) : "∞";
      const ce = value("crossEntropy");
      return [["test accuracy", (100 * value("accuracy")).toFixed(1) + "%"],
        ["test cross-entropy", ce.toFixed(3), showDiff && i > 0 ? UI.delta(ce, baseCE, true) : null],
        ["mean max probability", value("confidence").toFixed(3)],
        ["train logit gap", value("gap").toFixed(2)], ["optimal logit gap", optimal]];
    };
    UI.stats($("label-left-stats"), metrics(0, false));
    UI.stats($("label-right-stats"), metrics(level, true));
    $("label-targets").textContent = state.pytorch
      ? `PyTorch: the true class gets 1 − ρ + ρ/K = ${(1 - rho).toFixed(2)}, each other class gets ρ/K = ${(rho / (K - 1)).toFixed(3)}.`
      : `Slide: the true class gets 1 − ρ = ${(1 - rho).toFixed(2)}, each other class gets ρ/(K − 1) = ${(rho / (K - 1)).toFixed(3)}.`;

    for (const [chart, name] of [[entropy, "crossEntropy"], [accuracy, "accuracy"]]) {
      chart.draw([{ type: "rule", x: rho }, ...UI.meanBand(data.levels, data[name], step, blue, "mean of 10 seeds"),
        { type: "marker", x: [rho], y: [UI.atStep(data[name].mean[level], step)], color: blue }]);
    }
    table.refresh();
    flips.setRho(rho);
  }

  // --------------------------------------------- average of randomly flipped labels
  const flips = (() => {
    const TOTAL = 5000;
    const names = ["true class", "other class 1", "other class 2"];
    const colors = [Plot.COLOR.blue, Plot.COLOR.orange, Plot.COLOR.green];
    const dashes = ["", "7 4", "2 4"];
    const chart = Plot.create($("flips"), { x: [1, TOTAL], y: [0, 1], xLog: true, height: 230,
      xLabel: "number of random labels averaged", yLabel: "average target", description: "Average of randomly flipped labels" });
    UI.legend($("flips"), names.map((n, k) => [n, colors[k], dashes[k]]));
    let rho = null, seed = 1;

    // mulberry32: a small seeded generator of uniform numbers in [0, 1)
    function generator(state) {
      return () => {
        state = (state + 0x6d2b79f5) | 0;
        let t = Math.imul(state ^ (state >>> 15), 1 | state);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
      };
    }

    function draw() {
      const uniform = generator(seed);
      const counts = [0, 0, 0], x = [], y = [[], [], []];
      for (let n = 1; n <= TOTAL; n++) {
        // With probability rho, replace the true class by a random other class.
        counts[uniform() < rho ? 1 + Math.floor(uniform() * (K - 1)) : 0]++;
        if (n <= 20 || Math.floor(40 * Math.log10(n)) > Math.floor(40 * Math.log10(n - 1)) || n === TOTAL) {
          x.push(n);
          counts.forEach((c, k) => y[k].push(c / n));
        }
      }
      const targets = [1 - rho, rho / (K - 1)].map((t) => (
        { type: "line", x: [1, TOTAL], y: [t, t], color: muted, width: 1 }));
      chart.draw([...targets, ...y.map((v, k) => ({ type: "line", x, y: v, color: colors[k], dash: dashes[k], label: names[k] }))]);
    }
    UI.buttons($("flips-controls"), "", ["Draw new random labels"], -1, () => { seed++; draw(); });
    return { setRho(next) { if (next !== rho) { rho = next; draw(); } } };
  })();

  preloadSeed(state.seed);
  update();
})();

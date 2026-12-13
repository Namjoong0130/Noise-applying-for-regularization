// Demo 1: noise on the inputs.
(() => {
  const data = window.DATA.input;
  const { blue, orange, green, none, muted } = Plot.COLOR;
  const $ = (id) => document.getElementById(id);
  const noisy = UI.unpackCurves(data.noise.curves, data);
  const penalty = UI.unpackCurves(data.penalty.curves, data);
  const grid = Array.from({ length: data.points }, (_, i) => i / (data.points - 1));
  const truth = grid.map((x) => Math.sin(2 * Math.PI * x));
  const last = data.steps.length - 1;
  const state = { level: data.levels.indexOf(0.05), step: last, seed: 0, penalty: false, exact: false };

  // Average of the training targets, weighted by a Gaussian of width sigma
  // around each training point (Nadaraya-Watson). Subtracting the largest
  // exponent keeps the weights from all rounding to zero.
  function exactMinimizer(sigma, xs, ys) {
    return grid.map((x) => {
      const exponents = xs.map((xi) => -((x - xi) ** 2) / (2 * sigma * sigma));
      const largest = Math.max(...exponents);
      const weights = exponents.map((e) => Math.exp(e - largest));
      const total = weights.reduce((a, b) => a + b, 0);
      return weights.reduce((sum, w, i) => sum + w * ys[i], 0) / total;
    });
  }

  const controls = $("input-controls");
  UI.slider(controls, "Input noise σₓ =", data.levels, state.level, (v) => v.toFixed(3),
    (i) => { state.level = i; update(); });
  UI.buttons(controls, "Dataset", data.x.map((_, i) => String(i + 1)), 0, (i) => { state.seed = i; update(); });
  UI.stepPlayer(controls, data.steps, (i) => { state.step = i; update(); }, { smooth: true });
  UI.checkbox(controls, "Show slope-penalty model", false, (on) => { state.penalty = on; update(); });
  UI.checkbox(controls, "Show exact minimizer (a formula, not trained)", false, (on) => { state.exact = on; update(); });

  const fit = { x: [0, 1], y: [-2.4, 2.4], xLabel: "x", yLabel: "y", formatX: (v) => v.toFixed(2) };
  const left = Plot.create($("input-left"), { ...fit, description: "Curve learned without noise" });
  const right = Plot.create($("input-right"), { ...fit, description: "Curve learned with input noise" });
  UI.legend($("input-legend"), [["true function", muted, "2 3"], ["no noise", none], ["input noise", blue],
    ["slope penalty", orange, "7 4"], ["exact minimizer", green, "2 4"], ["training points", muted, "dot"]]);

  const curve = Plot.create($("input-error"), {
    x: [0, 0.2], y: [0, 0.6], height: 260, xLabel: "σₓ", yLabel: "MSE",
    description: "Train and test error against input noise" });
  UI.legend($("input-error"), [["test, input noise", blue], ["train, input noise", blue, "2 4"], ["test, slope penalty", orange, "7 4"]]);
  const table = UI.table($("input-error"), ["σₓ", "train MSE", "test MSE", "± std", "test MSE, slope penalty"],
    () => data.levels.map((v, i) => [v.toFixed(3), UI.atStep(data.noise.train.mean[i], state.step).toFixed(3),
      UI.atStep(data.noise.test.mean[i], state.step).toFixed(3), UI.atStep(data.noise.test.std[i], state.step).toFixed(3),
      UI.atStep(data.penalty.test.mean[i], state.step).toFixed(3)]));

  function update() {
    const { level, step, seed } = state;
    const background = [{ type: "line", x: grid, y: truth, color: muted, dash: "2 3", width: 1.5, label: "true function" }];
    const points = { type: "dots", x: data.x[seed], y: data.y[seed], color: muted };
    left.draw([...background, points, { type: "line", x: grid, y: noisy(0, seed, step), color: none, label: "no noise" }]);
    const layers = [...background, points];
    if (state.penalty) layers.push({ type: "line", x: grid, y: penalty(level, seed, step), color: orange, dash: "7 4", label: "slope penalty" });
    if (state.exact && level > 0) {
      layers.push({ type: "line", x: grid, y: exactMinimizer(data.levels[level], data.x[seed], data.y[seed]),
                    color: green, dash: "2 4", width: 2.5, label: "exact minimizer" });
    }
    layers.push({ type: "line", x: grid, y: noisy(level, seed, step), color: blue, label: "input noise" });
    right.draw(layers);

    const raw = (summary, i) => UI.atStep(summary.seeds[i][seed], step);
    const number = (summary, i) => raw(summary, i).toFixed(3);
    const baseTest = raw(data.noise.test, 0);
    const noisyTest = raw(data.noise.test, level);
    UI.stats($("input-left-stats"), [["train MSE", number(data.noise.train, 0)], ["test MSE", number(data.noise.test, 0)]]);
    UI.stats($("input-right-stats"), [
      ["train MSE", number(data.noise.train, level)],
      ["test MSE", noisyTest.toFixed(3), level > 0 ? UI.delta(noisyTest, baseTest, true) : null],
      ...(state.penalty ? [["test MSE, slope penalty", number(data.penalty.test, level)]] : []),
    ]);

    const trainLine = UI.meanBand(data.levels, data.noise.train, step, blue, "train, input noise", "2 4")[1];
    const penaltyLine = UI.meanBand(data.levels, data.penalty.test, step, orange, "test, slope penalty", "7 4")[1];
    const testLayers = UI.meanBand(data.levels, data.noise.test, step, blue, "test, input noise");
    curve.draw([{ type: "rule", x: data.levels[level] }, ...testLayers, penaltyLine, trainLine,
      { type: "marker", x: [data.levels[level]], y: [UI.atStep(data.noise.test.mean[level], step)], color: blue }]);
    table.refresh();
  }
  update();
})();

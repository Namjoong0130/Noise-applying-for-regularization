// Demo 2: noise on the weights.
(() => {
  const data = window.DATA.weight;
  const { blue, none, muted } = Plot.COLOR;
  const $ = (id) => document.getElementById(id);
  const curves = UI.unpackCurves(data.noise.curves, data);
  const grid = Array.from({ length: data.points }, (_, i) => i / (data.points - 1));
  const truth = grid.map((x) => Math.sin(2 * Math.PI * x));
  const state = { level: data.levels.indexOf(0.1), step: data.steps.length - 1, seed: 0, kind: "absolute" };

  const controls = $("weight-controls");
  UI.slider(controls, "Weight noise σ =", data.levels, state.level, (v) => v.toFixed(2),
    (i) => { state.level = i; update(); });
  UI.buttons(controls, "Dataset", data.x.map((_, i) => String(i + 1)), 0, (i) => { state.seed = i; update(); });
  UI.stepPlayer(controls, data.steps, (i) => { state.step = i; update(); }, { smooth: true });

  const fit = { x: [0, 1], y: [-2.4, 2.4], xLabel: "x", yLabel: "y", formatX: (v) => v.toFixed(2) };
  const left = Plot.create($("weight-left"), { ...fit, description: "Curve learned without noise" });
  const right = Plot.create($("weight-right"), { ...fit, description: "Curve learned with weight noise" });
  UI.legend($("weight-legend"), [["true function", muted, "2 3"], ["no noise", none], ["weight noise", blue],
    ["training points", muted, "dot"]]);

  const error = Plot.create($("weight-error"), {
    x: [0, 0.4], y: [0, 0.6], height: 260, xLabel: "weight noise σ", yLabel: "MSE",
    description: "Train and test error against weight noise" });
  UI.legend($("weight-error"), [["test", blue], ["train", blue, "2 4"]]);
  const errorTable = UI.table($("weight-error"), ["σ", "train MSE", "test MSE", "± std", "weight RMS (end)"],
    () => data.levels.map((v, i) => [v.toFixed(2), UI.atStep(data.noise.train.mean[i], state.step).toFixed(3),
      UI.atStep(data.noise.test.mean[i], state.step).toFixed(3), UI.atStep(data.noise.test.std[i], state.step).toFixed(3),
      data.weightRms.mean[i].toFixed(3)]));

  // Perturbation test on the fully trained models
  UI.buttons($("perturb-controls"), "Perturbation", ["Absolute", "Relative to layer RMS"], 0,
    (i) => { state.kind = ["absolute", "relative"][i]; update(); });
  const perturb = Plot.create($("perturb"), {
    x: [0.005, 0.2], y: [0.00001, 10], xLog: true, yLog: true, height: 260,
    xLabel: "perturbation strength s", yLabel: "increase in train MSE",
    format: (v) => v.toPrecision(2), description: "Increase in train error after perturbing the weights" });
  UI.legend($("perturb"), [["no noise", none, "7 4"], ["weight noise", blue]]);
  const perturbTable = UI.table($("perturb"), ["s", "no noise", "weight noise"],
    () => data.strengths.map((s, k) => [s, data[state.kind].mean[0][k].toPrecision(2), data[state.kind].mean[state.level][k].toPrecision(2)]));

  function update() {
    const { level, step, seed, kind } = state;
    const base = [
      { type: "line", x: grid, y: truth, color: muted, dash: "2 3", width: 1.5, label: "true function" },
      { type: "dots", x: data.x[seed], y: data.y[seed], color: muted }];
    left.draw([...base, { type: "line", x: grid, y: curves(0, seed, step), color: none, label: "no noise" }]);
    right.draw([...base, { type: "line", x: grid, y: curves(level, seed, step), color: blue, label: "weight noise" }]);
    const raw = (summary, i) => UI.atStep(summary.seeds[i][seed], step);
    const number = (summary, i) => raw(summary, i).toFixed(3);
    const baseTest = raw(data.noise.test, 0);
    const noisyTest = raw(data.noise.test, level);
    UI.stats($("weight-left-stats"), [["train MSE", number(data.noise.train, 0)], ["test MSE", number(data.noise.test, 0)]]);
    UI.stats($("weight-right-stats"), [
      ["train MSE", number(data.noise.train, level)],
      ["test MSE", noisyTest.toFixed(3), level > 0 ? UI.delta(noisyTest, baseTest, true) : null],
    ]);

    error.draw([{ type: "rule", x: data.levels[level] },
      ...UI.meanBand(data.levels, data.noise.test, step, blue, "test"),
      UI.meanBand(data.levels, data.noise.train, step, blue, "train", "2 4")[1],
      { type: "marker", x: [data.levels[level]], y: [UI.atStep(data.noise.test.mean[level], step)], color: blue }]);
    errorTable.refresh();

    perturb.draw([
      { type: "line", x: data.strengths, y: data[kind].mean[0], color: none, dash: "7 4", label: "no noise" },
      { type: "line", x: data.strengths, y: data[kind].mean[level], color: blue, label: `σ = ${data.levels[level]}` }]);
    perturbTable.refresh();
    UI.stats($("perturb-stats"), [
      ["weight RMS, no noise", data.weightRms.mean[0].toFixed(3)],
      [`weight RMS, σ = ${data.levels[level]}`, data.weightRms.mean[level].toFixed(3),
        level > 0 ? UI.delta(data.weightRms.mean[level], data.weightRms.mean[0], true) : null],
    ]);
  }
  update();
})();

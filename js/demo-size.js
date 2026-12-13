// When does noise help? Test error against noise level for three training-set sizes.
(() => {
  const data = window.DATA.size;
  const { none, blue, orange } = Plot.COLOR;
  const STYLES = [[blue, ""], [orange, "7 4"], [none, "2 4"]];
  const VIEWS = [
    { name: "Input noise", data: data.input, values: data.input.test, x: "σₓ", sym: "σₓ", y: "test MSE", metric: "MSE", range: [0, 0.6] },
    { name: "Weight noise", data: data.weight, values: data.weight.test, x: "weight noise σ", sym: "σ", y: "test MSE", metric: "MSE", range: [0, 0.6] },
    { name: "Label smoothing", data: data.label, values: data.label.crossEntropy, x: "ρ", sym: "ρ", y: "test cross-entropy", metric: "CE", range: [0, 1.6] },
  ];
  const holder = document.getElementById("size");
  function show(index) {
    const view = VIEWS[index];
    const levels = view.data.levels;
    const box = UI.element("div");
    holder.replaceChildren(box);
    const chart = Plot.create(box, {
      x: [0, levels[levels.length - 1]], y: view.range, height: 280,
      xLabel: view.x, yLabel: view.y, description: `${view.y} against ${view.x} for three training-set sizes`
    });
    const names = view.data.n.map((n) => `${n} training points`);
    const bestIndices = view.values.map((s) => s.mean.reduce((b, v, j) => (v < s.mean[b] ? j : b), 0));
    chart.draw([
      ...view.values.flatMap((summary, i) => {
        const line = { type: "line", x: levels, y: summary.mean, color: STYLES[i][0], dash: STYLES[i][1], label: names[i] };
        const band = {
          type: "band", x: levels, color: STYLES[i][0],
          lo: summary.mean.map((m, j) => m - summary.std[j]), hi: summary.mean.map((m, j) => m + summary.std[j])
        };
        return [band, line];
      }),
      ...view.values.map((summary, i) => {
        const b = bestIndices[i];
        return { type: "marker", x: [levels[b]], y: [summary.mean[b]], color: STYLES[i][0] };
      }),
    ]);
    UI.legend(holder, names.map((n, i) => [n, ...STYLES[i]]));
    const statsBox = UI.element("div", "stats");
    holder.appendChild(statsBox);
    UI.stats(statsBox, view.values.map((summary, i) => {
      const b = bestIndices[i];
      return [`best for ${view.data.n[i]} pts (${view.metric} ${summary.mean[b].toFixed(3)})`, `${view.sym} = ${levels[b]}`];
    }));
    UI.table(holder, [view.x, ...names], () => levels.map((v, j) => [v, ...view.values.map((s) => s.mean[j].toFixed(3))]));
  }
  UI.buttons(document.getElementById("size-controls"), "Noise on", VIEWS.map((v) => v.name), 0, show);
  show(0);
})();

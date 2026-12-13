// A small SVG line chart. It only draws what it is given.
//
//   const chart = Plot.create(element, { x: [0, 1], y: [0, 1], height: 240,
//                                        xLabel: "x", yLabel: "y" });
//   chart.draw([{ type: "line", x: [...], y: [...], color, dash, label }, ...]);
//
// Layer types: line, band (x, lo, hi), dots (x, y), marker (x, y), rule (x).
// Lines with a label also appear in the hover readout.
const Plot = (() => {
  const NS = "http://www.w3.org/2000/svg";
  const COLOR = {
    ink: "#e6edf3", muted: "#919ca8", grid: "#242e3d", axis: "#4c596b", surface: "#131922",
    none: "#e6edf3", blue: "#56B4E9", orange: "#FF8A3D", green: "#2EC492",
  };

  function svg(tag, attributes, parent) {
    const node = document.createElementNS(NS, tag);
    for (const name in attributes) node.setAttribute(name, attributes[name]);
    if (parent) parent.appendChild(node);
    return node;
  }

  // "Round" tick positions covering [lo, hi].
  function ticks(lo, hi, count) {
    const raw = (hi - lo) / count;
    const power = Math.pow(10, Math.floor(Math.log10(raw)));
    const step = [1, 2, 5, 10].map((m) => m * power).find((s) => s >= raw);
    const result = [];
    for (let i = Math.ceil(lo / step - 1e-9); i * step <= hi + step * 1e-6; i++) {
      result.push(Number((i * step).toPrecision(10)));
    }
    return result;
  }

  function logTicks(lo, hi) {
    const result = [];
    for (let e = Math.ceil(Math.log10(lo) - 1e-9); e <= Math.log10(hi) + 1e-9; e++) {
      result.push(Number(Math.pow(10, e).toPrecision(6)));
    }
    return result;
  }

  function create(container, options) {
    const { x: xDomain, y: yDomain, xLog, yLog, xLabel = "", yLabel = "", height = 240,
      format = (v) => v.toFixed(3), formatX = (v) => String(v), description = "" } = options;
    const margin = { top: 10, right: 12, bottom: 40, left: yLog ? 74 : 52 };
    const clipId = "clip-" + Math.random().toString(36).slice(2);
    container.classList.add("chart");
    const root = svg("svg", { role: "img", "aria-label": description, height }, container);
    const tip = document.createElement("div");
    tip.className = "tip";
    tip.hidden = true;
    container.appendChild(tip);
    let layers = [];
    let hover = null;        // x value under the pointer, or null

    const scale = (domain, log, from, to) => {
      const f = log ? Math.log10 : (v) => v;
      const lo = f(domain[0]), hi = f(domain[1]);
      return (v) => from + ((f(v) - lo) / (hi - lo)) * (to - from);
    };

    function render() {
      const width = container.clientWidth;
      if (!width) return;
      root.setAttribute("width", width);
      root.replaceChildren();
      const sx = scale(xDomain, xLog, margin.left, width - margin.right);
      const sy = scale(yDomain, yLog, height - margin.bottom, margin.top);

      // grid, axes and labels
      const text = (value, x, y, anchor, extra) => {
        const node = svg("text", { x, y, "text-anchor": anchor, fill: COLOR.muted, "font-size": 12, ...extra }, root);
        node.textContent = value;
      };
      for (const t of yLog ? logTicks(...yDomain) : ticks(...yDomain, 4)) {
        svg("line", { x1: margin.left, x2: width - margin.right, y1: sy(t), y2: sy(t), stroke: COLOR.grid }, root);
        text(t, margin.left - 7, sy(t) + 4, "end");
      }
      for (const t of xLog ? logTicks(...xDomain) : ticks(...xDomain, width < 380 ? 4 : 5)) {
        svg("line", { x1: sx(t), x2: sx(t), y1: height - margin.bottom, y2: height - margin.bottom + 4, stroke: COLOR.axis }, root);
        text(t, sx(t), height - margin.bottom + 17, "middle");
      }
      svg("line", {
        x1: margin.left, x2: width - margin.right, y1: height - margin.bottom,
        y2: height - margin.bottom, stroke: COLOR.axis
      }, root);
      text(xLabel, (margin.left + width - margin.right) / 2, height - 5, "middle");
      const middle = (margin.top + height - margin.bottom) / 2;
      text(yLabel, 12, middle, "middle", { transform: `rotate(-90 12 ${middle})` });

      // data, clipped to the plot area
      const defs = svg("defs", {}, root);
      const clip = svg("clipPath", { id: clipId }, defs);
      svg("rect", {
        x: margin.left, y: margin.top - 6, width: width - margin.left - margin.right,
        height: height - margin.top - margin.bottom + 6
      }, clip);
      const glowId = "glow-" + clipId;
      const filter = svg("filter", { id: glowId, x: "-10%", y: "-20%", width: "120%", height: "140%" }, defs);
      svg("feGaussianBlur", { stdDeviation: "2.2", result: "blur" }, filter);
      const merge = svg("feMerge", {}, filter);
      svg("feMergeNode", { in: "blur" }, merge);
      svg("feMergeNode", { in: "SourceGraphic" }, merge);

      const plot = svg("g", { "clip-path": `url(#${clipId})` }, root);
      const path = (xs, ys) => xs.map((v, i) => `${i ? "L" : "M"}${sx(v).toFixed(1)} ${sy(ys[i]).toFixed(1)}`).join("");
      for (const layer of layers) {
        if (layer.type === "band") {
          const d = path(layer.x, layer.hi) + path([...layer.x].reverse(), [...layer.lo].reverse()).replace("M", "L") + "Z";
          svg("path", { d, fill: layer.color, opacity: 0.2 }, plot);
        } else if (layer.type === "line") {
          const attrs = {
            d: path(layer.x, layer.y), fill: "none", stroke: layer.color,
            "stroke-width": layer.width || 2.1, "stroke-dasharray": layer.dash || "none",
            "stroke-linejoin": "round", "stroke-linecap": "round"
          };
          if (layer.color === COLOR.blue && !layer.dash) attrs.filter = `url(#${glowId})`;
          svg("path", attrs, plot);
        } else if (layer.type === "rule") {
          svg("line", {
            x1: sx(layer.x), x2: sx(layer.x), y1: margin.top, y2: height - margin.bottom,
            stroke: layer.color || COLOR.axis, "stroke-width": layer.color ? 1.4 : 1,
            "stroke-dasharray": "3 3", opacity: layer.color ? 0.65 : 1
          }, plot);
        } else {
          const marker = layer.type === "marker";
          layer.x.forEach((v, i) => svg("circle", {
            cx: sx(v), cy: sy(layer.y[i]), r: marker ? 6 : 4, fill: layer.color,
            stroke: COLOR.surface, "stroke-width": marker ? 2 : 1
          }, plot));
        }
      }
      renderHover(plot, sx, sy, width);
    }

    function renderHover(plot, sx, sy, width) {
      const lines = layers.filter((l) => l.type === "line" && l.label);
      tip.hidden = hover === null || !lines.length;
      if (tip.hidden) return;
      const xs = lines[0].x;
      const nearest = xs.reduce((best, v) => (Math.abs(sx(v) - sx(hover)) < Math.abs(sx(best) - sx(hover)) ? v : best));
      svg("line", {
        x1: sx(nearest), x2: sx(nearest), y1: margin.top, y2: height - margin.bottom,
        stroke: COLOR.muted, "stroke-dasharray": "2 2", opacity: 0.8
      }, plot);
      tip.replaceChildren();
      const head = document.createElement("div");
      head.textContent = `${xLabel} = ${formatX(nearest)}`;
      tip.appendChild(head);
      for (const line of lines) {
        const i = line.x.indexOf(nearest);
        if (i < 0) continue;
        svg("circle", {
          cx: sx(nearest), cy: sy(line.y[i]), r: 4.5, fill: line.color,
          stroke: COLOR.surface, "stroke-width": 1.8
        }, plot);
        const row = document.createElement("div");
        const value = document.createElement("b");
        value.textContent = format(line.y[i]);
        row.append(key(line.color, line.dash), value, " " + line.label);
        tip.appendChild(row);
      }
      const left = sx(nearest) + 12;
      tip.style.left = Math.max(0, left + tip.offsetWidth > width ? sx(nearest) - tip.offsetWidth - 12 : left) + "px";
    }

    root.addEventListener("pointermove", (event) => {
      const width = container.clientWidth;
      const px = event.clientX - root.getBoundingClientRect().left;
      const share = Math.min(1, Math.max(0, (px - margin.left) / (width - margin.left - margin.right)));
      hover = xLog
        ? Math.pow(10, Math.log10(xDomain[0]) + share * Math.log10(xDomain[1] / xDomain[0]))
        : xDomain[0] + share * (xDomain[1] - xDomain[0]);
      render();
    });
    root.addEventListener("pointerleave", () => { hover = null; render(); });
    new ResizeObserver(render).observe(container);
    return { draw(next) { layers = next; render(); } };
  }

  // A short line sample, used in legends and hover readouts.
  function key(color, dash) {
    const node = svg("svg", { width: 22, height: 10, class: "key", "aria-hidden": "true" });
    svg("line", { x1: 1, x2: 21, y1: 5, y2: 5, stroke: color, "stroke-width": 2.5, "stroke-dasharray": dash || "none" }, node);
    return node;
  }

  return { create, key, COLOR };
})();

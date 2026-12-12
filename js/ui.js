// Controls and data helpers shared by the demos.
const UI = (() => {
  function element(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  // A slider over a list of values. onChange receives the INDEX of the value.
  function slider(parent, label, values, start, format, onChange) {
    const box = element("label", "control");
    const head = element("span", "control-head");
    const output = element("output");
    head.append(label + " ", output);
    const input = element("input");
    Object.assign(input, { type: "range", min: 0, max: values.length - 1, step: 1, value: start });
    const show = () => {
      output.textContent = format(values[input.value]);
      input.setAttribute("aria-valuetext", output.textContent);
    };
    input.addEventListener("input", () => { show(); onChange(Number(input.value)); });
    box.append(head, input);
    parent.appendChild(box);
    show();
    return {
      set(index) { input.value = index; show(); onChange(Number(index)); },
      refresh: show,
    };
  }

  // A row of buttons. start = index of the selected one, or -1 for plain
  // buttons that do something once and are never shown as selected.
  function buttons(parent, label, names, start, onChange) {
    const group = element("div", "buttons");
    group.setAttribute("role", "group");
    group.setAttribute("aria-label", label);
    if (label) group.appendChild(element("span", "control-head", label));
    const nodes = names.map((name, i) => {
      const button = element("button", "", name);
      button.type = "button";
      button.addEventListener("click", () => { mark(i); onChange(i); });
      group.appendChild(button);
      return button;
    });
    const mark = (active) => {
      if (start >= 0) nodes.forEach((b, i) => b.setAttribute("aria-pressed", i === active));
    };
    mark(start);
    parent.appendChild(group);
  }

  function checkbox(parent, label, start, onChange) {
    const box = element("label", "check");
    const input = element("input");
    input.type = "checkbox";
    input.checked = start;
    input.addEventListener("change", () => onChange(input.checked));
    box.append(input, " " + label);
    parent.appendChild(box);
  }

  // Training-step slider with a button that plays through the saved steps.
  function stepPlayer(parent, steps, onChange) {
    const last = steps.length - 1;
    let timer = null;
    const row = element("div", "player");
    parent.appendChild(row);
    const button = element("button", "", "▶ Play training");
    button.type = "button";
    let index = last;
    const stop = () => { clearInterval(timer); timer = null; button.textContent = "▶ Play training"; };
    const control = slider(row, "Training steps", steps, last, (v) => v.toLocaleString("en-US"), (i) => {
      index = i;
      onChange(i);
    });
    row.querySelector("input").addEventListener("pointerdown", stop);
    button.addEventListener("click", () => {
      if (timer) return stop();
      button.textContent = "❚❚ Pause";
      control.set(index === last ? 0 : index);
      timer = setInterval(() => {
        if (index >= last) return stop();
        control.set(index + 1);
      }, 350);
    });
    row.appendChild(button);
  }

  function legend(parent, items) {
    const list = element("div", "legend");
    for (const [label, color, dash] of items) {
      const item = element("span");
      if (dash === "dot") {
        const dot = element("i", "dot");
        dot.style.background = color;
        item.append(dot, label);
      } else {
        item.append(Plot.key(color, dash), label);
      }
      list.appendChild(item);
    }
    parent.appendChild(list);
  }

  // items: [[label, value], ...]
  function stats(parent, items) {
    parent.replaceChildren(...items.map(([label, value]) => {
      const item = element("div", "stat");
      item.append(element("b", "", value), element("span", "", label));
      return item;
    }));
  }

  // "Show as table" below a chart. getRows() runs each time it is opened.
  function table(parent, headers, getRows) {
    const details = element("details");
    const body = element("div", "table-scroll");
    details.append(element("summary", "", "Show as table"), body);
    const fill = () => {
      if (!details.open) return;
      const node = element("table");
      for (const [tag, rows] of [["th", [headers]], ["td", getRows()]]) {
        for (const row of rows) {
          const tr = element("tr");
          row.forEach((value) => tr.appendChild(element(tag, "", value)));
          node.appendChild(tr);
        }
      }
      body.replaceChildren(node);
    };
    details.addEventListener("toggle", fill);
    parent.appendChild(details);
    return { refresh: fill };
  }

  // Unpacks the curves saved by train.py: 16-bit integers, value * 4096.
  function unpackCurves(base64, data) {
    const bytes = Uint8Array.from(atob(base64), (c) => c.charCodeAt(0));
    const view = new DataView(bytes.buffer);
    const { steps, points, shownSeeds } = data;
    return (level, seed, step) => {
      const start = ((level * shownSeeds + seed) * steps.length + step) * points;
      return Array.from({ length: points }, (_, i) => view.getInt16(2 * (start + i), true) / 4096);
    };
  }

  // Lines for "mean over 10 seeds, plus or minus one standard deviation".
  function meanBand(levels, summary, step, color, label, dash) {
    const mean = summary.mean.map((row) => row[step]);
    const std = summary.std.map((row) => row[step]);
    return [
      { type: "band", x: levels, lo: mean.map((m, i) => m - std[i]), hi: mean.map((m, i) => m + std[i]), color },
      { type: "line", x: levels, y: mean, color, label, dash },
    ];
  }

  return { element, slider, buttons, checkbox, stepPlayer, legend, stats, table, unpackCurves, meanBand };
})();

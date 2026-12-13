// Controls and data helpers shared by the demos.
const UI = (() => {
  function element(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  // Linearly interpolates a numeric array at a fractional index.
  function atStep(values, pos) {
    const clamped = Math.min(values.length - 1, Math.max(0, pos));
    const i = Math.floor(clamped);
    const t = clamped - i;
    if (t === 0 || i >= values.length - 1) return values[i];
    return values[i] + t * (values[i + 1] - values[i]);
  }

  // A slider over a list of values. onChange receives the INDEX of the value.
  function slider(parent, label, values, start, format, onChange, step = 1) {
    const box = element("label", "control");
    const head = element("span", "control-head");
    const output = element("output");
    head.append(label + " ", output);
    const input = element("input");
    Object.assign(input, { type: "range", min: 0, max: values.length - 1, step, value: start });
    const show = (pos = Number(input.value)) => {
      output.textContent = format(step === 1 ? values[pos] : atStep(values, pos));
      input.setAttribute("aria-valuetext", output.textContent);
      const pct = values.length > 1 ? (pos / (values.length - 1)) * 100 : 0;
      input.style.setProperty("--fill", pct.toFixed(2) + "%");
    };
    input.addEventListener("input", () => { const pos = Number(input.value); show(pos); onChange(pos); });
    box.append(head, input);
    parent.appendChild(box);
    show(start);
    return {
      set(index) { input.value = index; show(index); onChange(Number(index)); },
      refresh: () => show(),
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
  function stepPlayer(parent, steps, onChange, options = {}) {
    const { smooth = false, duration = 5000 } = options;
    const last = steps.length - 1;
    let timer = null;
    let raf = null;
    const row = element("div", "player");
    parent.appendChild(row);
    const button = element("button", "", "▶ Play training");
    button.type = "button";
    let index = last;
    const stop = () => {
      clearInterval(timer);
      timer = null;
      if (raf !== null) cancelAnimationFrame(raf);
      raf = null;
      button.textContent = "▶ Play training";
      button.classList.remove("playing");
    };
    const control = slider(
      row,
      "Training steps",
      steps,
      last,
      (v) => Math.round(v).toLocaleString("en-US"),
      (i) => { index = i; onChange(i); },
      smooth ? 0.01 : 1,
    );
    const range = row.querySelector("input");
    range.addEventListener("pointerdown", stop);
    range.addEventListener("keydown", stop);
    button.addEventListener("click", () => {
      if (timer || raf !== null) return stop();
      button.textContent = "❚❚ Pause";
      button.classList.add("playing");
      if (smooth) {
        if (index >= last) control.set(0);
        let prev = performance.now();
        const speed = last / duration;
        const tick = (now) => {
          const dt = Math.min(100, now - prev);
          prev = now;
          const next = Math.min(last, index + dt * speed);
          control.set(next);
          if (next >= last) return stop();
          raf = requestAnimationFrame(tick);
        };
        raf = requestAnimationFrame(tick);
      } else {
        control.set(index === last ? 0 : index);
        timer = setInterval(() => {
          if (index >= last) return stop();
          control.set(index + 1);
        }, 350);
      }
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

  // Relative percentage change badge for KPI cards.
  function delta(current, baseline, lowerIsBetter = true) {
    if (!baseline || Math.abs(baseline) < 1e-9) return null;
    const pct = Math.round(((current - baseline) / baseline) * 100);
    if (pct === 0) return null;
    const sign = pct > 0 ? "+" : "−";
    return { text: `${sign}${Math.abs(pct)}%`, good: lowerIsBetter ? pct < 0 : pct > 0 };
  }

  // items: [[label, value, optionalDelta], ...]
  function stats(parent, items) {
    parent.replaceChildren(...items.map(([label, value, diff]) => {
      const item = element("div", "stat");
      const row = element("div", "stat-val");
      row.append(element("b", "", value));
      if (diff) row.append(element("span", `delta ${diff.good ? "good" : "bad"}`, diff.text));
      item.append(row, element("span", "", label));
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
  // Supports fractional step indices by linearly interpolating adjacent saved steps.
  function unpackCurves(base64, data) {
    const bytes = Uint8Array.from(atob(base64), (c) => c.charCodeAt(0));
    const view = new DataView(bytes.buffer);
    const { steps, points, shownSeeds } = data;
    const at = (level, seed, step) => {
      const start = ((level * shownSeeds + seed) * steps.length + step) * points;
      return Array.from({ length: points }, (_, i) => view.getInt16(2 * (start + i), true) / 4096);
    };
    return (level, seed, step) => {
      const clamped = Math.min(steps.length - 1, Math.max(0, step));
      const i = Math.floor(clamped);
      const t = clamped - i;
      if (t === 0 || i >= steps.length - 1) return at(level, seed, i);
      const a = at(level, seed, i);
      const b = at(level, seed, i + 1);
      return a.map((v, k) => v + t * (b[k] - v));
    };
  }

  // Lines for "mean over 10 seeds, plus or minus one standard deviation".
  function meanBand(levels, summary, step, color, label, dash) {
    const mean = summary.mean.map((row) => atStep(row, step));
    const std = summary.std.map((row) => atStep(row, step));
    return [
      { type: "band", x: levels, lo: mean.map((m, i) => m - std[i]), hi: mean.map((m, i) => m + std[i]), color },
      { type: "line", x: levels, y: mean, color, label, dash },
    ];
  }

  return { element, atStep, slider, buttons, checkbox, stepPlayer, legend, delta, stats, table, unpackCurves, meanBand };
})();

// Reading progress bar, floating TOC scroll-spy, and subtle scroll reveals.
document.addEventListener("DOMContentLoaded", () => {
  const bar = document.getElementById("progress-bar");
  const tocLinks = Array.from(document.querySelectorAll(".toc a[href^='#']"));
  const sections = tocLinks.map((a) => document.querySelector(a.getAttribute("href"))).filter(Boolean);
  let activeSection = sections[0] ? sections[0].id : "regularization";

  function onScroll() {
    if (bar) {
      const max = document.documentElement.scrollHeight - window.innerHeight;
      bar.style.width = (max > 0 ? Math.min(100, (window.scrollY / max) * 100) : 0) + "%";
    }
    if (sections.length) {
      const atBottom = window.scrollY + window.innerHeight >= document.documentElement.scrollHeight - 16;
      let current = atBottom ? sections[sections.length - 1].id : sections[0].id;
      if (!atBottom) {
        const y = window.scrollY + 140;
        for (const sec of sections) if (sec.offsetTop <= y) current = sec.id;
      }
      activeSection = current;
      tocLinks.forEach((a) => a.classList.toggle("active", a.getAttribute("href") === "#" + current));
    }
  }
  window.addEventListener("scroll", onScroll, { passive: true });
  onScroll();

  if ("IntersectionObserver" in window) {
    const targets = document.querySelectorAll("figure.diagram, .demo, .formula");
    const observer = new IntersectionObserver((entries) => {
      for (const e of entries) {
        e.target.classList.toggle("in", e.isIntersecting);
      }
    }, { rootMargin: "0px 0px -24px 0px", threshold: 0.02 });
    targets.forEach((el) => { el.classList.add("reveal"); observer.observe(el); });
  }

  // Right-margin interactive noise visualizer (shown on sections 01, 02, 03)
  const railViz = document.getElementById("rail-viz");
  const railCanvas = document.getElementById("rail-canvas");
  const railMode = document.getElementById("rail-mode");
  const railBot = document.getElementById("rail-bot");
  const botBubble = document.getElementById("bot-bubble");
  if (railViz && railCanvas && !window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
    const ctx = railCanvas.getContext("2d");
    const W = railCanvas.width, H = railCanvas.height;
    let burst = 0;
    let t = 0;
    let lastSection = "";
    let reactTimer = null;

    // Sample dots for input-noise jitter
    const sampleDots = Array.from({ length: 11 }, (_, i) => {
      const u = 0.09 + (i / 10) * 0.82;
      return { u, yOff: Math.sin(i * 2.7) * 34, phase: i * 1.1 };
    });

    // Weight-noise morphable valley state (click toggles Flat <-> Sharp!)
    let targetSharp = 0;   // 0 = flat, 1 = sharp
    let sharpAmt = 0;

    // Output-noise 3-circle triangle state (click toggles One-hot <-> Smoothed smoothly!)
    let targetSmooth = 0;  // 0 = one-hot (rho=0), 1 = smoothed (rho=0.30)
    let smoothAmt = 0;

    const MODES = {
      inputs: {
        label: "INPUT · x + ε",
        color: "#56b4e9",
        idle: "Click the box! Watch x ± ε blur the dots and smooth out the spikes.",
        react: "Jitter injected! Sharp wiggles vanish under x ± ε.",
      },
      weights: {
        label: "WEIGHT · w + ε",
        color: "#ff8a3d",
        idle: "Click the box to make the valley SHARP and see what happens to w ± ε!",
      },
      outputs: {
        label: "OUTPUT · 1 − ρ",
        color: "#2ec492",
        idle: "Click to smooth the label! Watch confidence spread from True class to Other 1 & 2.",
      },
    };

    function boopBot(text) {
      if (!railBot || !botBubble) return;
      railBot.classList.remove("boop");
      void railBot.offsetWidth;
      railBot.classList.add("boop");
      botBubble.textContent = text;
    }

    railCanvas.addEventListener("click", () => {
      const info = MODES[activeSection];
      if (!info) return;
      burst = 1.0;
      clearTimeout(reactTimer);

      if (activeSection === "inputs") {
        boopBot(info.react);
        reactTimer = setTimeout(() => {
          if (activeSection === "inputs" && botBubble) botBubble.textContent = info.idle;
        }, 3200);
      } else if (activeSection === "weights") {
        targetSharp = targetSharp ? 0 : 1;
        boopBot(targetSharp
          ? "Sharp valley! Same w ± ε shake causes a huge loss spike. Click to flatten."
          : "Flat valley! Same w ± ε shake barely moves the loss. Click to sharpen.");
      } else if (activeSection === "outputs") {
        targetSmooth = targetSmooth ? 0 : 1;
        boopBot(targetSmooth
          ? "Smoothed (ρ = 0.30)! True class drops to 70%, sharing 15% each with Other 1 & 2."
          : "One-hot (ρ = 0): 100% on True class, 0% on others. Click to smooth again!");
      }
    });

    function drawGrid() {
      ctx.strokeStyle = "#192231";
      ctx.lineWidth = 1;
      for (let x = 44; x < W; x += 44) {
        ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke();
      }
      for (let y = 44; y < H; y += 44) {
        ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke();
      }
    }

    function drawFrame() {
      requestAnimationFrame(drawFrame);
      const info = MODES[activeSection];
      const show = Boolean(info);
      railViz.classList.toggle("visible", show);
      if (!show || railViz.clientWidth === 0) return;
      t += 0.028;
      burst *= 0.982;
      sharpAmt += (targetSharp - sharpAmt) * 0.09;
      smoothAmt += (targetSmooth - smoothAmt) * 0.07;

      if (lastSection !== activeSection) {
        lastSection = activeSection;
        railMode.textContent = info.label;
        railViz.style.setProperty("--rail-color", info.color);
        if (botBubble) botBubble.textContent = info.idle;
        clearTimeout(reactTimer);
      }

      ctx.clearRect(0, 0, W, H);
      drawGrid();

      if (activeSection === "inputs") {
        // Horizontal jittering dots + smooth sine curve
        const amp = 92;
        const mid = H * 0.52;
        const jitter = 20 + burst * 34;

        ctx.beginPath();
        for (let px = 18; px <= W - 18; px += 4) {
          const u = (px - 18) / (W - 36);
          const y = mid - Math.sin(u * Math.PI * 2) * amp + Math.sin(u * Math.PI * 11 + t) * (16 * (1 - 0.65 * burst));
          px === 18 ? ctx.moveTo(px, y) : ctx.lineTo(px, y);
        }
        ctx.strokeStyle = `rgba(255, 138, 61, ${0.42 - 0.25 * burst})`;
        ctx.lineWidth = 2.2;
        ctx.stroke();

        for (const d of sampleDots) {
          const cx = 18 + d.u * (W - 36);
          const cy = mid - Math.sin(d.u * Math.PI * 2) * amp + d.yOff;
          const dx = Math.sin(t * 2.6 + d.phase) * jitter;
          ctx.fillStyle = "rgba(86, 180, 233, 0.18)";
          ctx.beginPath();
          ctx.roundRect(cx - jitter, cy - 6.5, jitter * 2, 13, 6.5);
          ctx.fill();
          ctx.fillStyle = "#56b4e9";
          ctx.beginPath();
          ctx.arc(cx + dx, cy, 5.2, 0, Math.PI * 2);
          ctx.fill();
        }

        ctx.save();
        ctx.shadowColor = "#56b4e9";
        ctx.shadowBlur = 14;
        ctx.beginPath();
        for (let px = 18; px <= W - 18; px += 4) {
          const u = (px - 18) / (W - 36);
          const y = mid - Math.sin(u * Math.PI * 2) * (amp * (1 - 0.1 * burst));
          px === 18 ? ctx.moveTo(px, y) : ctx.lineTo(px, y);
        }
        ctx.strokeStyle = "#56b4e9";
        ctx.lineWidth = 3.8;
        ctx.stroke();
        ctx.restore();
      } else if (activeSection === "weights") {
        // Single morphable valley: click toggles FLAT <-> SHARP under identical w ± ε shake!
        const widthVar = 0.058 * (1 - sharpAmt) + 0.0042 * sharpAmt;   // wide flat vs narrow sharp
        const valley = (u) => 1 - Math.exp(-((u - 0.5) ** 2) / widthVar);
        const xOf = (u) => 22 + u * (W - 44);
        const baseY = H - 72;
        const yOf = (val) => baseY - val * (H - 154);

        const maxEps = 0.125;
        const deltaU = Math.sin(t * 3.1) * maxEps;
        const curVal = valley(0.5 + deltaU);
        const col = sharpAmt > 0.5 ? "#ff6b6b" : "#ff8a3d";

        // Perturbation band w ± ε (fixed width!)
        ctx.fillStyle = sharpAmt > 0.5 ? "rgba(255, 107, 107, 0.13)" : "rgba(255, 138, 61, 0.11)";
        ctx.fillRect(xOf(0.5 - maxEps), 56, xOf(0.5 + maxEps) - xOf(0.5 - maxEps), baseY - 56 + 10);

        // Clean loss baseline
        ctx.strokeStyle = "#36455a";
        ctx.lineWidth = 1.5;
        ctx.setLineDash([5, 5]);
        ctx.beginPath();
        ctx.moveTo(22, baseY);
        ctx.lineTo(W - 22, baseY);
        ctx.stroke();
        ctx.setLineDash([]);

        // Loss curve
        ctx.beginPath();
        for (let px = 22; px <= W - 22; px += 3) {
          const u = (px - 22) / (W - 44);
          const py = yOf(valley(u));
          px === 22 ? ctx.moveTo(px, py) : ctx.lineTo(px, py);
        }
        ctx.strokeStyle = "#9aa8ba";
        ctx.lineWidth = 3.2;
        ctx.stroke();

        // Live ball & vertical ΔL bar
        const bx = xOf(0.5 + deltaU);
        const by = yOf(curVal);
        if (baseY - by > 3) {
          ctx.strokeStyle = col;
          ctx.lineWidth = 3.5;
          ctx.beginPath();
          ctx.moveTo(bx, baseY);
          ctx.lineTo(bx, by + 10);
          ctx.stroke();
        }
        ctx.save();
        ctx.shadowColor = col;
        ctx.shadowBlur = 16;
        ctx.fillStyle = col;
        ctx.beginPath();
        ctx.arc(bx, by, 9.5, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();

        // Header status & live +ΔL
        ctx.font = "700 17px 'JetBrains Mono', monospace";
        ctx.fillStyle = col;
        ctx.textAlign = "left";
        ctx.fillText(sharpAmt > 0.5 ? "SHARP valley" : "FLAT valley", 22, 34);
        ctx.textAlign = "right";
        ctx.fillText(`+ΔL ${curVal.toFixed(2)}`, W - 22, 34);

        // Fixed w ± ε bracket at bottom
        const leftX = xOf(0.5 - maxEps), rightX = xOf(0.5 + maxEps);
        ctx.strokeStyle = col;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(leftX, baseY + 18); ctx.lineTo(rightX, baseY + 18);
        ctx.moveTo(leftX, baseY + 12); ctx.lineTo(leftX, baseY + 24);
        ctx.moveTo(rightX, baseY + 12); ctx.lineTo(rightX, baseY + 24);
        ctx.stroke();
        ctx.font = "600 15px 'JetBrains Mono', monospace";
        ctx.fillStyle = "#c7d1de";
        ctx.textAlign = "center";
        ctx.fillText("fixed shake: w ± ε", W / 2, H - 18);
      } else if (activeSection === "outputs") {
        // 3-class triangle: click toggles smoothly between One-hot (100/0/0) and Smoothed (70/15/15)
        const rho = 0.30 * smoothAmt;
        const probs = [1 - rho, rho / 2, rho / 2];
        const colors = ["#56b4e9", "#ff8a3d", "#2ec492"];
        const labels = ["True class", "Other 1", "Other 2"];
        const centers = [
          [W * 0.5, H * 0.34],
          [W * 0.25, H * 0.67],
          [W * 0.75, H * 0.67],
        ];

        // Top mode header
        ctx.font = "700 16px 'JetBrains Mono', monospace";
        ctx.fillStyle = smoothAmt > 0.5 ? "#2ec492" : "#56b4e9";
        ctx.textAlign = "left";
        ctx.fillText(smoothAmt > 0.5 ? "Smoothed target" : "One-hot target", 22, 34);
        ctx.textAlign = "right";
        ctx.fillStyle = "#8f9cad";
        ctx.fillText(`ρ = ${rho.toFixed(2)}`, W - 22, 34);

        // Connecting triangle
        ctx.beginPath();
        ctx.moveTo(centers[0][0], centers[0][1]);
        ctx.lineTo(centers[1][0], centers[1][1]);
        ctx.lineTo(centers[2][0], centers[2][1]);
        ctx.closePath();
        ctx.strokeStyle = "#253041";
        ctx.lineWidth = 2;
        ctx.stroke();

        // Class probability circles with clear labels
        centers.forEach(([cx, cy], k) => {
          const p = probs[k];
          const pulse = Math.sin(t * 1.8 + k * 2.1) * 1.8;
          const rad = 24 + p * 54 + pulse;

          ctx.fillStyle = colors[k] + (p > 0.02 ? "2b" : "10");
          ctx.beginPath();
          ctx.arc(cx, cy, rad, 0, Math.PI * 2);
          ctx.fill();

          ctx.save();
          ctx.shadowColor = colors[k];
          ctx.shadowBlur = p > 0.05 ? 14 : 4;
          ctx.strokeStyle = colors[k];
          ctx.lineWidth = p > 0.05 ? 3 : 1.6;
          ctx.beginPath();
          ctx.arc(cx, cy, rad, 0, Math.PI * 2);
          ctx.stroke();
          ctx.restore();

          // Percentage inside circle
          ctx.fillStyle = p > 0.02 ? "#f0f5fc" : "#77879d";
          ctx.font = "700 19px 'JetBrains Mono', monospace";
          ctx.textAlign = "center";
          ctx.fillText(`${Math.round(p * 100)}%`, cx, cy + 7);

          // Clear class role label outside each circle
          ctx.font = "600 14px 'JetBrains Mono', monospace";
          ctx.fillStyle = colors[k];
          const labelY = k === 0 ? cy - rad - 12 : cy + rad + 20;
          ctx.fillText(labels[k], cx, labelY);
        });

        // Bottom combined target distribution bar
        let bx = 30;
        const barW = W - 60;
        probs.forEach((p, k) => {
          const w = p * barW;
          if (w > 1) {
            ctx.fillStyle = colors[k];
            ctx.beginPath();
            ctx.roundRect(bx, H - 30, Math.max(4, w - 3), 12, 4);
            ctx.fill();
          }
          bx += w;
        });
      }
    }
    requestAnimationFrame(drawFrame);
  }
});

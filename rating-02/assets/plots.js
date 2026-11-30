/* Hand-rolled SVG plots of the whole episode. Every rating point is a thin line in its aircraft's colour;
   for the current point, the recent record is shaded yellow, the follow-up range blue and t is a red dashed
   line; the video position is a black line (the playhead). Hovering shows exact values, clicking seeks the
   video. Titles and column names are the wording's labels (data/wording.js). */
"use strict";
(function (root) {
  const HE = root.HE || (root.HE = {});
  const SVG = "http://www.w3.org/2000/svg";
  const AIRCRAFT = ["A0100", "A0200", "B0100", "B0200"];
  const OWN = ["A0100", "A0200"];
  const COLORS = { A0100: "#1f5fd1", A0200: "#5fb3ff", B0100: "#c0262d", B0200: "#ff8a65" };
  const SIZE = { width: 640, height: 116, left: 56, right: 10, top: 18, bottom: 20 };
  const LANE_HEIGHT = 13;
  const RANGES = { all: null, around: 0 }; // the whole episode, or the current point's recent record .. follow-up range
  const AROUND_MARGIN_STEPS = 25; // 5 s either side
  const WRAP_JUMP_DEG = 180;
  const ACTIONS = [
    { field: "altitude_command", label: "高度", colors: ["#4c78a8", "#d9d9d9", "#f58518"], names: ["上昇", "維持", "降下"] },
    {
      field: "heading_command",
      label: "方位",
      colors: ["#2c7fb8", "#7fcdbb", "#d9d9d9", "#fdae61", "#d7191c"],
      names: ["左30°", "左15°", "維持", "右15°", "右30°"],
    },
    { field: "speed_command", label: "速度", colors: ["#54a24b", "#d9d9d9", "#b279a2"], names: ["加速", "維持", "減速"] },
  ];
  const label = (id) => root.HE_WORDING.ui[id];

  function svg(tag, attrs, text) {
    const node = document.createElementNS(SVG, tag);
    Object.entries(attrs || {}).forEach(([k, v]) => node.setAttribute(k, String(v)));
    if (text !== undefined) node.textContent = String(text);
    return node;
  }

  function lineSpecs(series) {
    const air = series.aircraft;
    const lines = (field) => AIRCRAFT.map((a) => ({ label: a, color: COLORS[a], values: air[a][field] }));
    const distances = Object.entries(series.distance).map(([pair, values]) => {
      const [own, enemy] = pair.split("-");
      return { label: pair, color: COLORS[own], dash: enemy === "B0200" ? "5,3" : null, values: values };
    });
    return [
      { title: label("plot.altitude"), lines: lines("altitude") },
      { title: label("plot.speed"), lines: lines("speed") },
      { title: label("plot.heading"), lines: lines("heading"), wrap: true, fixed: [0, 360] },
      { title: label("plot.distance"), lines: distances, launches: true },
      { title: label("plot.missiles"), lines: lines("missiles"), step: true },
    ];
  }

  function bounds(spec, from, to) {
    if (spec.fixed) return spec.fixed;
    const values = spec.lines.flatMap((l) => l.values.slice(from, to + 1)).filter((v) => v !== null);
    if (!values.length) return [0, 1];
    const low = Math.min(...values);
    const high = Math.max(...values);
    const pad = Math.max((high - low) * 0.08, 0.5);
    return [low - pad, high + pad];
  }

  function frame(view) {
    if (view.range !== "around") return { from: 0, to: Math.max(view.last, 1) };
    const from = Math.max(0, view.windowStart - AROUND_MARGIN_STEPS);
    const end = Math.max(view.t, view.futureLast === null ? view.t : view.futureLast);
    return { from: from, to: Math.max(Math.min(view.last, end + AROUND_MARGIN_STEPS), from + 1) };
  }

  function scaler(range, yBounds) {
    const plotW = SIZE.width - SIZE.left - SIZE.right;
    const plotH = SIZE.height - SIZE.top - SIZE.bottom;
    return {
      x: (step) => SIZE.left + ((step - range.from) / (range.to - range.from)) * plotW,
      y: (value) => SIZE.top + (1 - (value - yBounds[0]) / (yBounds[1] - yBounds[0])) * plotH,
      plotW: plotW,
      plotH: plotH,
    };
  }

  function path(values, from, to, scale, wrap, step) {
    let d = "";
    let previous = null;
    for (let i = from; i <= to; i += 1) {
      const v = values[i];
      if (v === null || v === undefined) {
        previous = null;
        continue;
      }
      const jump = wrap && previous !== null && Math.abs(v - previous) > WRAP_JUMP_DEG;
      const x = scale.x(i).toFixed(1);
      if (previous === null || jump) d += "M" + x + "," + scale.y(v).toFixed(1);
      else if (step) d += "H" + x + "V" + scale.y(v).toFixed(1);
      else d += "L" + x + "," + scale.y(v).toFixed(1);
      previous = v;
    }
    return d;
  }

  function shade(group, scale, from, to, fill) {
    if (to < from) return;
    const x = scale.x(from);
    group.appendChild(svg("rect", { x: x, y: SIZE.top, width: Math.max(1, scale.x(to) - x), height: scale.plotH, fill: fill }));
  }

  function axes(group, scale, range, yBounds, dt, title) {
    group.appendChild(svg("text", { x: SIZE.left, y: 12, class: "plot-title" }, title));
    [yBounds[0], (yBounds[0] + yBounds[1]) / 2, yBounds[1]].forEach((v) => {
      group.appendChild(svg("text", { x: SIZE.left - 4, y: scale.y(v) + 3, class: "tick", "text-anchor": "end" }, Math.round(v * 10) / 10));
    });
    const ticks = 5;
    for (let i = 0; i <= ticks; i += 1) {
      const step = Math.round(range.from + ((range.to - range.from) * i) / ticks);
      group.appendChild(svg("text", { x: scale.x(step), y: SIZE.height - 4, class: "tick", "text-anchor": "middle" }, (step * dt).toFixed(1) + "s"));
    }
    group.appendChild(svg("rect", { x: SIZE.left, y: SIZE.top, width: scale.plotW, height: scale.plotH, class: "frame" }));
  }

  function markers(group, scale, view, range) {
    shade(group, scale, Math.max(view.windowStart, range.from), Math.min(view.t, range.to), "#fff3c4");
    if (view.futureLast !== null && view.futureLast > view.t) shade(group, scale, view.t, Math.min(view.futureLast, range.to), "#dcebff");
    view.points.filter((p) => p.step >= range.from && p.step <= range.to).forEach((p) => {
      const x = scale.x(p.step) + (p.offset || 0);
      const line = svg("line", { x1: x, x2: x, y1: SIZE.top, y2: SIZE.top + scale.plotH, stroke: COLORS[p.aircraft] || "#555", class: "point-line" });
      line.appendChild(svg("title", {}, p.label));
      group.appendChild(line);
    });
    if (view.t >= range.from && view.t <= range.to) group.appendChild(svg("line", { x1: scale.x(view.t), x2: scale.x(view.t), y1: SIZE.top, y2: SIZE.top + scale.plotH, class: "t-line" }));
  }

  function lineChart(spec, series, view, range) {
    const yBounds = bounds(spec, range.from, range.to);
    const scale = scaler(range, yBounds);
    const chart = svg("svg", { viewBox: "0 0 " + SIZE.width + " " + SIZE.height, class: "plot" });
    markers(chart, scale, view, range);
    spec.lines.forEach((line) => {
      const attrs = { d: path(line.values, range.from, range.to, scale, spec.wrap, spec.step), stroke: line.color, class: "series" };
      if (line.dash) attrs["stroke-dasharray"] = line.dash;
      chart.appendChild(svg("path", attrs));
    });
    if (spec.launches) {
      series.launches.filter((l) => l.step >= range.from && l.step <= range.to).forEach((l) => {
        const x = scale.x(l.step);
        chart.appendChild(svg("path", { d: "M" + x + "," + (SIZE.top + 2) + "l-4,8h8z", fill: COLORS[l.launcher] || "#555", class: "launch" }));
      });
    }
    axes(chart, scale, range, yBounds, view.dt, spec.title);
    return { node: chart, scale: scale };
  }

  function laneChart(series, view, range) {
    const lanes = OWN.flatMap((a) => ACTIONS.map((action) => ({ aircraft: a, action: action })));
    const height = SIZE.top + lanes.length * LANE_HEIGHT + SIZE.bottom;
    const scale = scaler(range, [0, 1]);
    const chart = svg("svg", { viewBox: "0 0 " + SIZE.width + " " + height, class: "plot" });
    chart.appendChild(svg("text", { x: SIZE.left, y: 12, class: "plot-title" }, label("plot.commands")));
    lanes.forEach((lane, index) => {
      const y = SIZE.top + index * LANE_HEIGHT;
      const values = series.aircraft[lane.aircraft][lane.action.field];
      chart.appendChild(svg("text", { x: SIZE.left - 4, y: y + 10, class: "tick", "text-anchor": "end" }, lane.aircraft + " " + lane.action.label));
      let start = range.from;
      for (let i = range.from; i <= range.to + 1; i += 1) {
        if (i <= range.to && values[i] === values[start]) continue;
        const v = values[start];
        if (v !== null && v !== undefined) {
          const x = scale.x(start);
          chart.appendChild(svg("rect", { x: x, y: y + 1, width: Math.max(0.5, scale.x(Math.min(i, range.to)) - x), height: LANE_HEIGHT - 2, fill: lane.action.colors[v] || "#000" }));
        }
        start = i;
      }
    });
    const t = view.t >= range.from && view.t <= range.to ? scale.x(view.t) : null;
    if (t !== null) chart.appendChild(svg("line", { x1: t, x2: t, y1: SIZE.top, y2: height - SIZE.bottom, class: "t-line" }));
    return { node: chart, scale: scale, height: height };
  }

  function legend() {
    const box = HE.ui.el("div", { class: "lane-legend" });
    ACTIONS.forEach((action) => {
      const row = HE.ui.el("span", {}, [action.label + "指令: "]);
      action.names.forEach((name, value) => {
        const swatch = HE.ui.el("span", { class: "swatch", style: "background:" + action.colors[value] });
        row.appendChild(HE.ui.el("span", { class: "legend-item" }, [swatch, name]));
      });
      box.appendChild(row);
    });
    return box;
  }

  function cursorLine(chart, height) {
    const line = svg("line", { y1: SIZE.top, y2: height - SIZE.bottom, class: "cursor", visibility: "hidden" });
    const hover = svg("line", { y1: SIZE.top, y2: height - SIZE.bottom, class: "hover", visibility: "hidden" });
    chart.appendChild(line);
    chart.appendChild(hover);
    return { line: line, hover: hover };
  }

  function placeLine(line, scale, step, range) {
    if (step === null || step < range.from || step > range.to) return line.setAttribute("visibility", "hidden");
    line.setAttribute("x1", scale.x(step));
    line.setAttribute("x2", scale.x(step));
    line.setAttribute("visibility", "visible");
  }

  function readout(table, series, step, dt) {
    HE.ui.clear(table);
    if (step === null) return;
    const el = HE.ui.el;
    const show = (v) => (v === null || v === undefined ? "–" : String(v));
    table.appendChild(el("caption", { text: "step " + step + "（" + (step * dt).toFixed(1) + " s）の記録値" }));
    const head = ["機体", label("col.alive"), label("col.altitude"), label("col.speed"), label("col.heading"), label("col.missiles"), ...ACTIONS.map((a) => a.label + "指令")];
    table.appendChild(el("tr", {}, head.map((h) => el("th", { text: h }))));
    AIRCRAFT.forEach((a) => {
      const s = series.aircraft[a];
      const alive = s.alive[step] === null || s.alive[step] === undefined ? null : s.alive[step] ? "○" : "×";
      const cells = [a, alive, s.altitude[step], s.speed[step], s.heading[step], s.missiles[step]];
      const actions = ACTIONS.map((action) => {
        const v = s[action.field][step];
        return v === null || v === undefined ? null : action.names[v];
      });
      table.appendChild(el("tr", {}, [...cells, ...actions].map((v) => el("td", { text: show(v) }))));
    });
    const pairs = Object.entries(series.distance).map(([pair, values]) => pair + ": " + show(values[step]) + " km");
    table.appendChild(el("tr", {}, [el("td", { colspan: 9, text: "水平距離 " + pairs.join(" / ") })]));
  }

  /* Draws every chart into `container`; returns {setCursor(step), dispose()}. */
  function render(container, series, view, handlers) {
    HE.ui.clear(container);
    const range = frame(view);
    const charts = lineSpecs(series).map((spec) => lineChart(spec, series, view, range));
    const lanes = laneChart(series, view, range);
    const table = HE.ui.el("table", { class: "readout" });
    const state = { cursor: null, hover: null };
    const lines = [];
    const update = () => {
      lines.forEach(({ marks, scale }) => {
        placeLine(marks.line, scale, state.cursor, range);
        placeLine(marks.hover, scale, state.hover, range);
      });
      readout(table, series, state.hover !== null ? state.hover : state.cursor, view.dt);
    };
    [...charts, lanes].forEach((chart) => {
      const height = chart.height || SIZE.height;
      lines.push({ marks: cursorLine(chart.node, height), scale: chart.scale });
      const toStep = (event) => {
        const box = chart.node.getBoundingClientRect();
        const x = ((event.clientX - box.left) / box.width) * SIZE.width;
        const raw = range.from + ((x - SIZE.left) / chart.scale.plotW) * (range.to - range.from);
        return Math.max(range.from, Math.min(range.to, Math.round(raw)));
      };
      chart.node.addEventListener("mousemove", (event) => {
        state.hover = toStep(event);
        update();
      });
      chart.node.addEventListener("mouseleave", () => {
        state.hover = null;
        update();
      });
      chart.node.addEventListener("click", (event) => handlers.seek(toStep(event)));
      container.appendChild(chart.node);
      if (chart === lanes) container.appendChild(legend());
    });
    container.appendChild(HE.ui.el("div", { class: "readout-box" }, [table]));
    return {
      setCursor(step) {
        state.cursor = step;
        update();
      },
    };
  }

  HE.plots = { render: render, RANGES: RANGES, COLORS: COLORS, ACTIONS: ACTIONS };
})(typeof window !== "undefined" ? window : globalThis);

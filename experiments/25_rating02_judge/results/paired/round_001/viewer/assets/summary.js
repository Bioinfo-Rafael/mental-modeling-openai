/* The computed summaries of a rating point (data/E*.js `recent_summary`, `followup_summary`, built by
   summaries.py): the command breakdown and the net change of the recent record (open) and of the
   follow-up range (collapsed; usable only for the criteria marked 「後続区間を使う」). Labels from data/wording.js. */
"use strict";
(function (root) {
  const HE = root.HE || (root.HE = {});
  const ui = HE.ui;
  const el = ui.el;
  const wording = root.HE_WORDING;
  const T = wording.ui;
  const term = (name) => wording.terms[name].label;

  const SUMMARY_DIGITS = { heading: 1, altitude: 0, speed: 1, distance: 2 }; // as rounded by summaries.py
  const AXIS_ORDER = { altitude: [0, 1, 2], heading: [4, 3, 2, 1, 0], speed: [0, 1, 2] }; // heading: right first

  function number(value, kind, signed) {
    if (value === null || value === undefined) return "–";
    const text = Math.abs(value).toFixed(SUMMARY_DIGITS[kind]);
    if (!signed) return value.toFixed(SUMMARY_DIGITS[kind]);
    return Number(text) === 0 ? text : (value > 0 ? "+" : "−") + text;
  }

  function commandRows(commands) {
    const actions = HE.plots.ACTIONS;
    return ["altitude", "heading", "speed"].map((axis, i) => {
      const action = actions[i];
      const parts = AXIS_ORDER[axis].map((id) => action.names[id] + " " + commands[axis][id]);
      return el("tr", {}, [el("th", { text: action.label + term("command") }), el("td", { text: parts.join(" / ") + (commands.unrecorded ? "（記録なし " + commands.unrecorded + "）" : "") })]);
    });
  }

  function changeRow(title, values, kind, note) {
    const turned = kind === "heading" && values.change ? (values.change > 0 ? "（右回り）" : "（左回り）") : "";
    return el("tr", {}, [
      el("th", { text: title }),
      el("td", { text: number(values.from, kind, false) }),
      el("td", { text: number(values.to, kind, false) + (note || "") }),
      el("td", { text: number(values.change, kind, true) + turned }),
    ]);
  }

  /* One range's tables: the command breakdown and the net change, per rated aircraft. */
  function summaryTables(summary, dt, fromLabel, toLabel) {
    const many = Object.keys(summary.aircraft).length > 1;
    return Object.entries(summary.aircraft).flatMap(([name, s]) => {
      const steps = summary.last_step - summary.commands_from + 1;
      const enemies = Object.entries(s.enemies).map(([enemy, d]) => changeRow(term("distance") + " " + enemy + " [km]", d, "distance", d.down ? "（" + term("down") + "）" : ""));
      return [
        many ? el("h4", { text: name }) : null,
        el("table", { class: "summary-table" }, [
          el("caption", { text: T["summary.commands"] + "（step " + summary.commands_from + "–" + summary.last_step + "、" + steps + " step）" }),
          ...commandRows(s.commands),
        ]),
        el("table", { class: "summary-table" }, [
          el("caption", { text: T["summary.net"] }),
          el("tr", {}, ["", fromLabel + "（step " + summary.from_step + "、" + ui.seconds(summary.from_step, dt) + " s）", toLabel + "（step " + summary.last_step + "、" + ui.seconds(summary.last_step, dt) + " s）", "変化"].map((h) => el("th", { text: h }))),
          changeRow(term("heading") + " [°]", s.heading, "heading"),
          changeRow(term("altitude") + " [m]", s.altitude, "altitude"),
          changeRow(term("speed") + " [m/s]", s.speed, "speed"),
          ...enemies,
        ]),
      ];
    });
  }

  /* Both summaries collapsed (the default view keeps to video, 指示 and 意図翻訳文); 「後続区間のまとめ」, its header saying it
     serves only the criteria marked 「後続区間を使う」. */
  function summaryBoxes(ep, event) {
    const dt = ep.step_seconds;
    const boxes = [];
    if (event.recent_summary) {
      boxes.push(el("details", { class: "summary recent" }, [
        el("summary", { text: T["summary.recent"] }),
        T["summary.recent_hint"] ? el("p", { class: "summary-hint", text: T["summary.recent_hint"] }) : null,
        ...summaryTables(event.recent_summary, dt, "始まり", "t"),
      ]));
    }
    if (event.followup_summary) {
      boxes.push(el("details", { class: "summary followup" }, [
        el("summary", { text: T["summary.followup"] + "（" + T["summary.followup_note"] + "）" }),
        T["summary.followup_hint"] ? el("p", { class: "summary-hint", text: T["summary.followup_hint"] }) : null,
        ...summaryTables(event.followup_summary, dt, "t", "終わり"),
      ]));
    }
    return boxes;
  }

  HE.summary = { boxes: summaryBoxes };
})(typeof window !== "undefined" ? window : globalThis);

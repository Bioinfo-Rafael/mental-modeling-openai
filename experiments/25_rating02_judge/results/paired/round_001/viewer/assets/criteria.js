/* Parts of a criterion card that depend on the wording only (data/wording.js): an answer option (a level
   with its condition and, smaller, its example; or a boxed non-level answer, never mistaken for quoted
   explanation text), the collapsed 「関係する決まり」, and the collapsed how-to above the criteria. */
"use strict";
(function (root) {
  const HE = root.HE || (root.HE = {});
  const el = HE.ui.el;
  const wording = root.HE_WORDING;
  const T = wording.ui;
  const term = (name) => wording.terms[name].label;
  const rulings = Object.fromEntries(wording.rulings.map((r) => [r.id, r]));
  const ANSWER_LABELS = { cannot_judge: T["answer.cannot_judge"], not_applicable: T["answer.not_applicable"] };
  const ANSWER_WHEN = { cannot_judge: "cannot_judge", not_applicable: "not_applicable" }; // the criterion's condition

  /* One answer option: a level (its condition and, smaller, its example) or a non-level answer (boxed, so it is
     never mistaken for quoted explanation text such as 「〜かは判断できない」). */
  function answerOption(c, value, input) {
    if (!ANSWER_LABELS[value]) {
      const example = c.examples && c.examples[value];
      return el("label", { class: "choice level" }, [
        input,
        el("span", { class: "level-name", text: term("level") + " " + value }),
        el("span", { class: "level-text", text: c.levels[value] }),
        example ? el("span", { class: "level-example", text: example }) : null,
      ]);
    }
    const when = c[ANSWER_WHEN[value]];
    const general = wording.rating[value]; // the general rule, as a tooltip
    return el("label", { class: "choice answer", title: general }, [
      input,
      el("span", { class: "answer-label", text: ANSWER_LABELS[value] }),
      when ? el("span", { class: "level-text", text: (value === "cannot_judge" ? T.cannot_judge_when : T.not_applicable_when) + when }) : null,
    ]);
  }

  /* 「関係する決まり」: the rulings of the criterion, collapsed. */
  function rulingsBox(c) {
    const named = (c.rulings || []).filter((id) => rulings[id]);
    if (!named.length) return null;
    return el("details", { class: "rulings" }, [
      el("summary", { text: "関係する決まり（" + named.join("・") + "）" }),
      el("ul", {}, named.map((id) => el("li", {}, [
        el("strong", { text: id + "　" + rulings[id].title }),
        el("div", { class: "ruling-rule" }, HE.ui.textBlocks(rulings[id].rule)), // a lead and its "- " list
        rulings[id].example ? el("p", { class: "ruling-example", text: rulings[id].example }) : null,
      ]))),
    ]);
  }

  /* How to choose a level (the wording's rating rules), collapsed above the criteria. */
  function howToBox() {
    const r = wording.rating;
    return el("details", { class: "how-to" }, [
      el("summary", { text: "段階の選び方と評価理由の書き方" }),
      ...[r.how_to, r.tie_break, r.evidence_scope, r.rationale].flatMap((text) => HE.ui.textBlocks(text)),
    ]);
  }

  HE.criteria = { answerOption: answerOption, rulingsBox: rulingsBox, howToBox: howToBox, ANSWER_LABELS: ANSWER_LABELS };
})(typeof window !== "undefined" ? window : globalThis);

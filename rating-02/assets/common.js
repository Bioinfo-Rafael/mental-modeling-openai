/* Shared helpers. Every text from the data (the explanations are machine-written) goes into the page
   through textContent or setAttribute only; no HTML string is ever parsed. */
"use strict";
(function (root) {
  const HE = root.HE || (root.HE = {});

  const KIND_TERMS = { start: "start_point", change: "change_point" }; // the wording's terms (data/wording.js)
  const OTHER_KINDS = { request: "要求点" };
  const CUT_WORDS = { next_alarm: "次の警報", next_instruction: "次の指示", episode_end: "エピソードの終わり" };
  const CUT_LABELS = ["next_change", "target_down", "future_steps"]; // worded in the wording's labels
  const NUMBERED = /^\d+\.\s+/; // "- 1. " list items make a numbered list

  /* el("div", {class: "x", title: "y"}, [child, "text"]) builds DOM nodes; strings become text nodes. */
  function el(tag, attrs, children) {
    const node = document.createElement(tag);
    Object.entries(attrs || {}).forEach(([name, value]) => {
      if (value === null || value === undefined || value === false) return;
      if (name === "text") node.textContent = String(value);
      else if (name.startsWith("on")) node.addEventListener(name.slice(2), value);
      else node.setAttribute(name, value === true ? "" : String(value));
    });
    (children || []).forEach((child) => {
      if (child === null || child === undefined || child === false) return;
      node.appendChild(typeof child === "string" || typeof child === "number" ? document.createTextNode(String(child)) : child);
    });
    return node;
  }

  /* The wording's plain-text convention (as pages.py): blank lines separate paragraphs, lines starting with
     "- " make a list ("- 1. " items a numbered one); consecutive paragraph lines join. Text nodes only. */
  function textBlocks(text) {
    const blocks = [];
    let tag = null;
    let lines = [];
    const flush = () => {
      if (!lines.length) return;
      if (tag === "p") blocks.push(el("p", { text: lines.join("") }));
      else {
        const numbered = lines.every((line) => NUMBERED.test(line));
        blocks.push(el(numbered ? "ol" : "ul", {}, lines.map((line) => el("li", { text: numbered ? line.replace(NUMBERED, "") : line }))));
      }
      lines = [];
    };
    String(text).split("\n").map((raw) => raw.trim()).concat([""]).forEach((line) => {
      const wanted = !line ? null : line.startsWith("- ") ? "li" : "p";
      if (wanted !== tag) flush();
      tag = wanted;
      if (wanted) lines.push(wanted === "li" ? line.slice(2).trim() : line);
    });
    return blocks;
  }

  function clear(node) {
    while (node.firstChild) node.removeChild(node.firstChild);
    return node;
  }

  function kindLabel(kind) {
    const wording = root.HE_WORDING;
    return KIND_TERMS[kind] && wording ? wording.terms[KIND_TERMS[kind]].label : OTHER_KINDS[kind] || kind;
  }

  function kindsLabel(kinds) {
    return kinds.map(kindLabel).join("・");
  }

  function cutLabel(cut) {
    if (CUT_LABELS.includes(cut) && root.HE_WORDING) return root.HE_WORDING.ui["cut." + cut];
    return CUT_WORDS[cut] || "その他の理由";
  }

  function seconds(step, dt) {
    return (Math.round(step * dt * 10) / 10).toFixed(1);
  }

  /* Loads a data file with <script src> (fetch is blocked on file://). */
  function loadScript(src) {
    return new Promise((resolve, reject) => {
      const script = el("script", { src: src });
      script.addEventListener("load", resolve);
      script.addEventListener("error", () => reject(new Error("読み込めませんでした: " + src)));
      document.head.appendChild(script);
    });
  }

  function download(name, text, type) {
    const url = URL.createObjectURL(new Blob([text], { type: type }));
    const link = el("a", { href: url, download: name });
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  HE.ui = { el, clear, textBlocks, kindLabel, kindsLabel, cutLabel, seconds, loadScript, download };
})(typeof window !== "undefined" ? window : globalThis);

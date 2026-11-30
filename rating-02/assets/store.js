/* Progress storage and the ratings export. Pure functions apart from load/save, so the export can be
   checked outside a browser. State per bundle and rater:
     {version, rater_id, events: {<event key>: {ratings: {<criterion>: {judgement, rationale, rated_at,
       rating_id}}}}}
   Ratings stay editable; every change gets a new rating id (a new revision), so an edited rating that
   was already handed in arrives as a re-rating. An exported line has exactly the keys of a rating
   record; its event_id is the bundle's neutral event key. */
"use strict";
(function (root) {
  const HE = root.HE || (root.HE = {});
  const VERSION = 2;
  const PREFIX = "he:v2:";
  const RATER_PATTERN = /^[A-Za-z0-9_-]{1,64}$/;
  const ID_CHARS = 12;
  const ID_PATTERN = /^[A-Za-z0-9_-]+$/;
  const TIME_PATTERN = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}[+-]\d{2}:\d{2}$/; // what isoNow writes
  const FIELDS = ["judgement", "rationale", "rated_at", "rating_id"];
  let allowed = { judgements: null, criteria: null, keyPrefixes: null }; // set by configure() from the bundle

  /* The rubric's judgements and criterion ids, and the rated episodes' key prefixes: a stored rating
     outside them (an unknown criterion, the worked example's points) is not valid. */
  function configure(options) {
    allowed = { judgements: options.judgements || null, criteria: options.criteria || null, keyPrefixes: options.keyPrefixes || null };
  }

  function knownKey(key) {
    return !allowed.keyPrefixes || allowed.keyPrefixes.some((prefix) => key.startsWith(prefix));
  }

  function storageKey(token, rater) {
    return PREFIX + token + ":" + rater;
  }

  function available() {
    try {
      const probe = PREFIX + "probe";
      root.localStorage.setItem(probe, "1");
      root.localStorage.removeItem(probe);
      return true;
    } catch (error) {
      return false;
    }
  }

  function emptyState(rater) {
    return { version: VERSION, rater_id: rater, events: {} };
  }

  function isObject(value) {
    return Boolean(value) && typeof value === "object" && !Array.isArray(value);
  }

  function validRating(r) {
    if (!isObject(r) || Object.keys(r).sort().join() !== [...FIELDS].sort().join()) return false;
    if (!FIELDS.every((k) => typeof r[k] === "string")) return false;
    const judgement = r.judgement === "" || !allowed.judgements || allowed.judgements.includes(r.judgement);
    return judgement && ID_PATTERN.test(r.rating_id) && /[A-Za-z0-9]/.test(r.rating_id) && TIME_PATTERN.test(r.rated_at);
  }

  function validEvent(e) {
    if (!isObject(e) || Object.keys(e).join() !== "ratings" || !isObject(e.ratings)) return false;
    const known = (id) => !allowed.criteria || allowed.criteria.includes(id);
    return Object.entries(e.ratings).every(([id, r]) => known(id) && validRating(r));
  }

  /* The whole shape is checked: a malformed state must never reach the page code. */
  function validState(state, rater) {
    if (!isObject(state) || state.version !== VERSION || !validRater(state.rater_id) || !isObject(state.events)) return false;
    const events = Object.entries(state.events).every(([key, event]) => knownKey(key) && validEvent(event));
    return (rater === undefined || state.rater_id === rater) && events;
  }

  /* {state, problem}: a stored state that is not valid is kept aside (":unreadable") and replaced. */
  function load(token, rater) {
    let text = null;
    try {
      text = root.localStorage.getItem(storageKey(token, rater));
      if (text === null) {
        bases[storageKey(token, rater)] = {};
        return { state: emptyState(rater), problem: false }; // nothing stored yet
      }
      const state = JSON.parse(text);
      if (validState(state, rater)) {
        bases[storageKey(token, rater)] = idsOf(state);
        return { state: state, problem: false };
      }
    } catch (error) {
      /* unreadable JSON: kept aside below */
    }
    try {
      root.localStorage.setItem(storageKey(token, rater) + ":unreadable", text || "");
    } catch (error) {
      /* storage unavailable: nothing to keep */
    }
    return { state: emptyState(rater), problem: text !== null };
  }

  /* Three-way merge (Codex review 2026-11-13). For each item, the base is the rating_id this tab last
     actually observed in storage. Only this tab changed it -> this tab's; only the stored side changed it
     -> the stored one; both changed (a real conflict between two tabs) -> the later rated_at, a tie going
     to this tab on save and to the stored side on refresh. A wall clock set back, or two edits in the
     same second, can no longer discard an edit made in this tab. */
  const bases = {}; // storage key -> {"<point>\u0000<criterion>": rating_id observed in storage}
  const SEP = "\u0000";

  function idsOf(state) {
    const ids = {};
    Object.entries(state.events).forEach(([key, event]) => Object.entries(event.ratings).forEach(([id, r]) => (ids[key + SEP + id] = r.rating_id)));
    return ids;
  }

  function pick(mine, stored, base, preferMine) {
    if (!stored) return mine;
    if (!mine || mine.rating_id === stored.rating_id || mine.rating_id === base) return stored;
    if (stored.rating_id === base) return mine;
    const lead = Date.parse(mine.rated_at) - Date.parse(stored.rated_at); // a real conflict
    return lead > 0 || (lead === 0 && preferMine) ? mine : stored;
  }

  function merge3(mine, stored, base, preferMine) {
    const keys = new Set([...Object.keys(mine.events), ...Object.keys(stored.events)]);
    const events = {};
    keys.forEach((key) => {
      const own = (mine.events[key] || { ratings: {} }).ratings;
      const theirs = (stored.events[key] || { ratings: {} }).ratings;
      const ratings = {};
      new Set([...Object.keys(own), ...Object.keys(theirs)]).forEach((id) => {
        ratings[id] = pick(own[id], theirs[id], base[key + SEP + id], preferMine);
      });
      events[key] = { ratings: ratings };
    });
    return { ...mine, events: events };
  }

  /* The stored state of this rater: {state} when valid, {absent} when nothing is stored, {} when unreadable. */
  function readStored(token, rater) {
    const text = root.localStorage.getItem(storageKey(token, rater));
    if (text === null) return { absent: true };
    try {
      const state = JSON.parse(text);
      return validState(state, rater) ? { state: state } : {};
    } catch (error) {
      return {};
    }
  }

  /* {ok, state}: merged with what another tab saved meanwhile, then written. On a failed write the merged
     state is kept in memory (written by the next successful save) and the base is what was read. */
  function save(token, state) {
    const key = storageKey(token, state.rater_id);
    let read = {};
    try {
      read = readStored(token, state.rater_id);
    } catch (error) {
      read = {}; // storage blocked: nothing could be read
    }
    const merged = read.state ? merge3(state, read.state, bases[key] || {}, true) : state;
    try {
      root.localStorage.setItem(key, JSON.stringify(merged));
      bases[key] = idsOf(merged);
      return { ok: true, state: merged };
    } catch (error) {
      if (read.state) bases[key] = idsOf(read.state);
      return { ok: false, state: merged };
    }
  }

  /* {state, ahead}: this tab's state with what another tab saved (the window's "storage" event). `ahead`:
     the merged state holds an item storage lacks. Two tabs that both read before either wrote leave the
     first tab's edit out of storage; that tab must write the union back (Codex review, round 2). */
  function refresh(token, state) {
    const key = storageKey(token, state.rater_id);
    try {
      const read = readStored(token, state.rater_id);
      if (!read.state) return { state: state, ahead: false };
      const merged = merge3(state, read.state, bases[key] || {}, false);
      const stored = idsOf(read.state);
      bases[key] = stored;
      const ahead = Object.entries(idsOf(merged)).some(([item, id]) => stored[item] !== id);
      return { state: merged, ahead: ahead };
    } catch (error) {
      return { state: state, ahead: false };
    }
  }

  /* A restored backup combined with the current state item by item, the later rated_at winning (a tie keeps
     the current one): an old backup never overwrites newer ratings. */
  function combine(current, incoming) {
    return merge3(current, incoming, {}, true);
  }

  function isOwnKey(token, rater, key) {
    return key === storageKey(token, rater);
  }

  /* Records the bundle's public name under its token, and returns the earlier tokens of the same public
     name that hold saved ratings in this browser (a new zip of the same set: its progress is not carried). */
  function earlierVersions(token, name) {
    try {
      root.localStorage.setItem(PREFIX + token + ":name", name);
      const keys = Array.from({ length: root.localStorage.length }, (_, i) => root.localStorage.key(i));
      const tokens = keys.map((k) => /^he:v2:([^:]+):name$/.exec(k || "")).filter((m) => m && m[1] !== token && root.localStorage.getItem(m[0]) === name).map((m) => m[1]);
      const special = new Set(["name", "last-rater"]);
      return tokens.filter((old) => keys.some((k) => k && k.startsWith(PREFIX + old + ":") && !special.has(k.slice((PREFIX + old + ":").length)) && !k.endsWith(":unreadable")));
    } catch (error) {
      return [];
    }
  }

  function lastRater(token, value) {
    try {
      const key = PREFIX + token + ":last-rater";
      if (value !== undefined) root.localStorage.setItem(key, value);
      return root.localStorage.getItem(key) || "";
    } catch (error) {
      return "";
    }
  }

  const RESERVED = ["name", "last-rater"]; // the bundle's own keys next to each rater's state

  /* Letters, digits, - and _ with at least one letter or digit (ASCII), never a reserved key name. */
  function validRater(id) {
    return RATER_PATTERN.test(id) && /[A-Za-z0-9]/.test(id) && !RESERVED.includes(id);
  }

  function newRatingId() {
    const bytes = new Uint8Array(ID_CHARS);
    if (root.crypto && root.crypto.getRandomValues) root.crypto.getRandomValues(bytes);
    else bytes.forEach((_, i) => (bytes[i] = Math.floor(Math.random() * 256)));
    return "h" + Array.from(bytes, (b) => (b % 36).toString(36)).join("");
  }

  function pad(value) {
    return String(Math.floor(Math.abs(value))).padStart(2, "0");
  }

  /* ISO 8601 local time with its UTC offset, e.g. 2026-11-12T09:30:00+09:00 (no "Z", no fraction). */
  function isoNow(date) {
    const now = date || new Date();
    const offset = -now.getTimezoneOffset();
    const sign = offset >= 0 ? "+" : "-";
    const day = now.getFullYear() + "-" + pad(now.getMonth() + 1) + "-" + pad(now.getDate());
    const time = pad(now.getHours()) + ":" + pad(now.getMinutes()) + ":" + pad(now.getSeconds());
    return day + "T" + time + sign + pad(offset / 60) + ":" + pad(offset % 60);
  }

  function ratingsOf(state, key) {
    return (state.events[key] || { ratings: {} }).ratings;
  }

  /* A changed rating is a new revision (new id); an unchanged one keeps its id and time. */
  function withRating(state, key, criterionId, judgement, rationale, date) {
    const ratings = ratingsOf(state, key);
    const previous = ratings[criterionId];
    if (previous && previous.judgement === judgement && previous.rationale === rationale) return state;
    const rating = { judgement: judgement, rationale: rationale, rated_at: isoNow(date), rating_id: newRatingId() };
    return { ...state, events: { ...state.events, [key]: { ratings: { ...ratings, [criterionId]: rating } } } };
  }

  function complete(rating) {
    return Boolean(rating && rating.judgement && typeof rating.rationale === "string" && rating.rationale.trim());
  }

  /* "none" | "partial" | "done" for one point's criteria. */
  function progress(state, key, criteria) {
    const ratings = ratingsOf(state, key);
    const done = criteria.filter((id) => complete(ratings[id])).length;
    const touched = criteria.some((id) => ratings[id] && (ratings[id].judgement || ratings[id].rationale.trim()));
    if (done === criteria.length) return "done";
    return done > 0 || touched ? "partial" : "none";
  }

  /* One line per complete rating (a score and a non-blank rationale), by event key and rubric order;
     always the full set (lines already received are skipped, so exporting again is harmless). */
  function exportLines(state, rubricVersion, criterionOrder) {
    const rank = (id) => criterionOrder.indexOf(id);
    const lines = [];
    Object.keys(state.events).filter(knownKey).sort().forEach((key) => {
      const ratings = ratingsOf(state, key);
      Object.keys(ratings).sort((a, b) => rank(a) - rank(b)).forEach((criterionId) => {
        const rating = ratings[criterionId];
        if (!complete(rating)) return;
        lines.push({
          rating_id: rating.rating_id,
          rater_id: state.rater_id,
          event_id: key,
          criterion_id: criterionId,
          judgement: rating.judgement,
          rationale: rating.rationale,
          rubric_version: rubricVersion,
          rated_at: rating.rated_at,
          supersedes: null,
        });
      });
    });
    return lines.map((line) => JSON.stringify(line)).join("\n") + (lines.length ? "\n" : "");
  }

  function backup(token, state) {
    return JSON.stringify({ format: "he-progress-v2", token: token, state: state }, null, 1);
  }

  /* The state inside a backup file, or an error message (Japanese, shown to the rater). */
  function restore(token, text) {
    let parsed;
    try {
      parsed = JSON.parse(text);
    } catch (error) {
      return { error: "ファイルを読み取れません。" };
    }
    if (!isObject(parsed) || parsed.format !== "he-progress-v2") return { error: "進捗のバックアップファイルではありません。" };
    if (parsed.token !== token) return { error: "別のバンドル（または別の版）のバックアップです。" };
    if (!validState(parsed.state)) return { error: "バックアップの中身が壊れています。" };
    return { state: parsed.state };
  }

  HE.store = {
    configure, available, load, save, refresh, combine, isOwnKey, earlierVersions, lastRater, validRater, validState, newRatingId, isoNow, ratingsOf, withRating,
    complete, progress, exportLines, backup, restore,
  };
  if (typeof module !== "undefined" && module.exports) module.exports = HE.store;
})(typeof window !== "undefined" ? window : globalThis);

// Finnish basketball results for Predicting-Nba, read from the public results pages in a real browser.
//
// Why a browser: since about 3 Nov 2026 tulospalvelu.basket.fi signs every API request in the page, so the
// pipeline's direct API client gets 403. This opens the pages a visitor would (season -> competition ->
// category -> results tab) and saves the JSON the page itself receives. Nothing is signed or replayed here.
// robots.txt allows everything except /person/, which is never visited. Polite pacing, one page at a time.
//
// Usage: node scrape.mjs [season ...]     default: the current season (last in SEASONS)
//        node scrape.mjs --all            every season in SEASONS; finished seasons are skipped if already saved
// Output: out/<season>.json = { season, fetched_at, categories: [...], matches: { "<category_id>!<competition_id>": [...] } }
import { chromium } from "playwright-core";
import fs from "node:fs";
import path from "node:path";

const SEASONS = ["2022-2023", "2023-2024", "2024-2025", "2025-2026", "2026-2027"];
const BASE = "https://tulospalvelu.basket.fi";
const OUT = path.join(path.dirname(new URL(import.meta.url).pathname), "out");
const TOP = new Set(["Korisliiga", "Miesten I divisioona A", "Miesten I divisioona B"]);
const M2D = /^Miesten II divisioona(?: (.+))?$/;
const PAUSE = 1500;

const wanted = c => c.category_gender === "M" && (TOP.has((c.category_name || "").trim()) || M2D.test((c.category_name || "").trim()));
const sleep = ms => new Promise(r => setTimeout(r, ms));

async function open(page, url, method) {
  // Go to url and return the JSON bodies of the page's own API responses for `method`.
  const got = [];
  const h = async r => {
    if (r.url().includes(`/taso/rest/${method}?`) && r.status() === 200) {
      try { got.push(await r.json()); } catch {}
    }
  };
  page.on("response", h);
  await page.goto(url, { waitUntil: "networkidle", timeout: 90000 });
  await sleep(PAUSE);
  page.off("response", h);
  return got;
}

async function season(page, s) {
  await page.goto(`${BASE}/season/${s}`, { waitUntil: "networkidle", timeout: 90000 });
  await sleep(PAUSE);
  const comps = [...new Set(await page.$$eval("a", as => as.map(a => a.getAttribute("href"))
    .filter(h => h && /^\/competition\/[^/]+\/categories$/.test(h))))];
  const categories = [];
  for (const href of comps) {
    if (/3x3|harj|kv/i.test(href)) continue;               // 3x3, friendlies, international: never wanted
    const compId = href.split("/")[2];
    // Older seasons' competition pages build the list without a fresh API call (they only load the current season's
    // list in the background), so read the category links on the page: /category/<category_id>!<competition_id>/...
    const bodies = await open(page, BASE + href, "getCategories");
    const full = bodies.flatMap(b => b.categories || []).filter(c => c.competition_id === compId);
    const links = await page.$$eval("a", as => as.map(a => [a.getAttribute("href"), a.textContent.trim()])
      .filter(([h]) => h && h.startsWith("/category/")));
    for (const [h, name] of links) {
      const [catId, comp] = decodeURIComponent(h.split("/")[2]).split("!");
      if (comp !== compId) continue;
      const c = full.find(x => x.category_id === catId) || { category_id: catId, competition_id: comp, category_name: name, category_gender: "M" };
      if (wanted(c) && !categories.some(x => x.category_id === c.category_id && x.competition_id === c.competition_id)) categories.push(c);
    }
  }
  const matches = {};
  for (const c of categories) {
    const key = `${c.category_id}!${c.competition_id}`;
    const bodies = await open(page, `${BASE}/category/${key}/results`, "getMatches");
    const best = bodies.map(b => b.matches || []).sort((a, b) => b.length - a.length)[0];
    if (!best) throw new Error(`no matches response for ${key} (${c.category_name})`);
    matches[key] = best;
  }
  if (!categories.length) throw new Error(`no wanted categories found for ${s}`);
  return { season: s, fetched_at: new Date().toISOString(), categories, matches };
}

const args = process.argv.slice(2);
const all = args.includes("--all");
const todo = all ? SEASONS : (args.length ? args : [SEASONS.at(-1)]);
fs.mkdirSync(OUT, { recursive: true });
const browser = await chromium.launch({ executablePath: "/usr/bin/google-chrome", headless: true });
const page = await browser.newPage();
let failed = 0;
try {
  for (const s of todo) {
    const file = path.join(OUT, `${s}.json`);
    if (all && s !== SEASONS.at(-1) && fs.existsSync(file)) { console.log(`${s}: kept`); continue; }
    try {
      const data = await season(page, s);
      fs.writeFileSync(file, JSON.stringify(data));
      const n = Object.values(data.matches).reduce((a, m) => a + m.length, 0);
      console.log(`${s}: ${data.categories.length} categories, ${n} matches`);
    } catch (e) {
      failed++;
      console.error(`${s}: FAILED ${e.message}`);
    }
  }
} finally {
  await browser.close();
}
process.exit(failed ? 1 : 0);

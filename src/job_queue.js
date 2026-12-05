// The animation of the live job queue.
//
// Python (src/job_queue.py) sends the data: the jobs in the order in which they arrive, and for each
// strategy the site, the cards, the start, the length and the cost of each job. All of it comes from the
// result files. This file only draws. It decides nothing.
//
// Time is `t`: minutes after the first job arrives. Everything on the page depends only on `t`:
//   a job is on the board from the minute it arrives, because the router plans a job when it arrives
//   its bar is pale before the "now" line (planned), and strong behind it while the job runs
// So a jump in time needs no bookkeeping: draw the page again for the new `t`.
//
// There are about 9,000 jobs, so the bars are drawn on a canvas (one for each site), not as page elements.
//
// Batching (a button, off at the start): Python marks the small jobs that start together on cards next to each other
// of one server, and what each saves (src/job_queue.py). With the button on, such jobs are one block in the batch
// colour, and the totals use the costs with batching. The baseline never batches.

const PAST_MIN = 3 * 60;      // minutes that stay visible to the left of the "now" line
const WINDOW_MIN = 27 * 60;   // minutes that a site panel shows in total: the plan for the next 24 hours fits
const ROW_PX = 3;             // height of the row of one card
const GAP_PX = 1;             // free space below the bar in a row
const AXIS_PX = 16;           // height of the time axis below the last panels
const TICK_MIN = 6 * 60;      // a line at 00:00, 06:00, 12:00 and 18:00
const LABEL_MIN_PX = 10;      // a group of cards needs this height to get its name next to it
const HOUR_LABEL_PX = 60;     // the hours get a label only if two lines are this far apart
const SPEEDS = [[15, "15 min/s"], [60, "1 h/s"], [240, "4 h/s"]];  // simulated minutes for each real second
const START_SPEED = 60;
const MAX_CARDS = 6;          // the queue shows this many of the jobs that arrive at the same time
const FLY_UP_TO_SPEED = 60;   // faster than this, the jobs do not fly: there is no time to see them
const FLIGHT_MS = 450;        // how long a job flies from the queue to its site
const BATCH_MS = 120;         // the list of new jobs changes at most this often
const END_PAUSE_MS = 4000;    // how long the film waits at the end before it starts again
const ALPHA = { strong: 1, pale: 0.42, done: 0.24 };  // running, planned, finished

export default function (component) {
  const { data, parentElement } = component;
  const root = parentElement.querySelector(".jq");
  const part = (name) => root.querySelector(".jq-" + name);
  const board = part("board"), cards = part("cards"), seek = part("seek"), tip = part("tip"), status = part("status");
  const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;  // the visitor asked for less motion
  const t0 = Date.parse(data.t0);
  const endMin = data.end_min + 30;
  const whole = new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 });
  const clockParts = new Intl.DateTimeFormat("en-GB", {
    timeZone: "UTC", weekday: "short", day: "2-digit", month: "short", hour: "2-digit", minute: "2-digit", hourCycle: "h23",
  });

  // Streamlit can run this function again for the same page parts, for example when the theme changes.
  // Then the old film must stop first. The new film goes on where the old film was.
  root.jqStop?.();
  const before = root.jqState || {};

  // --- Small helpers -----------------------------------------------------------------------
  function make(tag, className, text) {
    const element = document.createElement(tag);
    element.className = className;
    if (text !== undefined) element.textContent = text;  // textContent: a name in the data is never read as HTML
    return element;
  }
  function setText(element, text) {  // change the page only when the text is new
    if (element.textContent !== text) element.textContent = text;
  }
  // How many values of a sorted list are <= value (or < value, with `strict`).
  function countUpTo(sorted, value, strict) {
    let low = 0, high = sorted.length;
    while (low < high) {
      const middle = (low + high) >> 1;
      if (strict ? sorted[middle] < value : sorted[middle] <= value) low = middle + 1; else high = middle;
    }
    return low;
  }
  function clockText(minutes) {
    const found = {};
    for (const { type, value } of clockParts.formatToParts(t0 + minutes * 60e3)) found[type] = value;
    return { date: `${found.weekday} ${found.day} ${found.month}`, time: `${found.hour}:${found.minute}`, day: `${found.weekday} ${found.day}` };
  }
  function lengthText(minutes) {
    if (minutes < 1) return `${Math.max(1, Math.round(minutes * 60))} s`;
    if (minutes < 60) return `${Math.round(minutes)} min`;
    return `${Math.floor(minutes / 60)} h ${String(Math.floor(minutes % 60)).padStart(2, "0")} min`;
  }
  const eurText = (eur) => (Math.abs(eur) >= 100 ? whole.format(eur) : eur.toFixed(Math.abs(eur) >= 1 ? 2 : 3)) + " EUR";
  const co2Text = (kg) => (kg >= 1 ? `${kg >= 100 ? whole.format(kg) : kg.toFixed(1)} kg CO2e` : `${whole.format(kg * 1000)} g CO2e`);
  const gpuText = (count) => (count === 1 ? "1 GPU" : `${count} GPUs`);
  const jobsText = (count) => (count === 1 ? "1 job" : `${whole.format(count)} jobs`);

  // --- The data as lists of numbers that are fast to read -----------------------------------
  const jobs = {
    arrive: Int32Array.from(data.jobs.arrive), gpus: Uint16Array.from(data.jobs.gpus),
    class: Uint8Array.from(data.jobs.class), home: Int16Array.from(data.jobs.home),
  };
  const n = jobs.arrive.length;
  const firstCard = new Uint32Array(n + 1);  // where the cards of each job start in the list `rows` of a strategy
  for (let j = 0; j < n; j++) firstCard[j + 1] = firstCard[j] + jobs.gpus[j];

  // Make the lists of one strategy ready. The sums go up job by job, so "the cost so far" is one look-up.
  function prepare(raw) {
    const site = Int16Array.from(raw.site), rows = Uint16Array.from(raw.rows);
    const start = new Float64Array(n), end = new Float64Array(n), isLate = new Uint8Array(n);
    const eur = new Float64Array(n + 1), co2 = new Float64Array(n + 1), moved = new Uint32Array(n + 1), late = new Uint32Array(n + 1);
    // The same sums with batching. A strategy that cannot batch (the baseline) has the plain sums there.
    const batch = raw.batch, batchSize = new Uint8Array(n), batchLast = new Uint8Array(n);
    const eurBatch = new Float64Array(n + 1), co2Batch = new Float64Array(n + 1), inBatch = new Uint32Array(n + 1);
    if (batch) {
      batchSize.set(batch.size);
      for (const j of batch.last) batchLast[j] = 1;
    }
    for (const j of raw.late) isLate[j] = 1;
    let longest = 0;
    for (let j = 0; j < n; j++) {
      const placed = site[j] >= 0;  // a job with no site was not placed: it never starts
      start[j] = placed ? raw.start[j] : Infinity;
      end[j] = placed ? raw.start[j] + raw.seconds[j] / 60 : Infinity;
      if (placed) longest = Math.max(longest, end[j] - start[j]);
      rows.subarray(firstCard[j], firstCard[j + 1]).sort();  // cards next to each other become one bar
      eur[j + 1] = eur[j] + raw.eur[j] * data.eur_step;
      co2[j + 1] = co2[j] + raw.co2_g[j] / 1000;
      eurBatch[j + 1] = eurBatch[j] + (raw.eur[j] - (batch ? batch.eur[j] : 0)) * data.eur_step;
      co2Batch[j + 1] = co2Batch[j] + (raw.co2_g[j] - (batch ? batch.co2_g[j] : 0)) / 1000;
      inBatch[j + 1] = inBatch[j] + (batchSize[j] > 0 ? 1 : 0);
      moved[j + 1] = moved[j] + (placed && site[j] !== jobs.home[j] ? 1 : 0);
      late[j + 1] = late[j] + isLate[j];
    }
    const byStart = Uint32Array.from({ length: n }, (_, j) => j).sort((a, b) => (start[a] - start[b]) || 0);
    const sortedStart = Float64Array.from(byStart, (j) => start[j]);
    return { key: raw.key, name: raw.name, site, rows, start, end, isLate, eur, co2, moved, late, longest, byStart, sortedStart,
      canBatch: Boolean(batch), batchSize, batchLast, eurBatch, co2Batch, inBatch };
  }
  const films = data.strategies.map(prepare);
  const base = films[data.baseline];

  // --- The state of the film ----------------------------------------------------------------
  let film = films.find((one) => one.key === before.strategy) || films[0];
  let t = Math.min(before.t || 0, endMin);
  let speed = before.speed || START_SPEED;
  let playing = before.playing ?? !calm;
  let batching = Boolean(data.batching) && Boolean(before.batching);  // off at the start
  let visible = false;      // is the queue on the screen?
  let seeking = false;      // does the visitor drag the time slider?
  let dirty = true;         // must the page be drawn again?
  let ppm = 0;              // pixels for one minute
  let shift = 0;            // pixels between the start of the film and the left edge of the panels
  let dpr = 1;              // device pixels for one CSS pixel
  let shownArrived = -1, shownSlot = -1, shownClock = -1, lastBatch = 0;
  let frame = 0, lastFrame = 0, endSince = 0;
  let paint = {};           // the colours of the canvas
  let panels = [];          // one for each site
  const busy = new Uint32Array(data.lanes.length);  // the cards of each site that run a job now

  // --- The colours: the canvas needs them as numbers, so read them from the page -------------
  function readColours() {
    const probe = make("i", "");
    root.append(probe);
    const fromPage = (css) => {
      probe.style.color = css;
      return getComputedStyle(probe).color.match(/[\d.]+/g).slice(0, 3).map(Number);
    };
    const fromHex = (hex) => [1, 3, 5].map((at) => parseInt(hex.slice(at, at + 2), 16));
    const mix = ([r, g, b], alpha) => `rgba(${r}, ${g}, ${b}, ${alpha})`;
    const ink = fromPage("var(--st-text-color)");
    const steps = (rgb) => ({ solid: mix(rgb, 1), strong: mix(rgb, ALPHA.strong), pale: mix(rgb, ALPHA.pale), done: mix(rgb, ALPHA.done) });
    paint = {
      home: steps(fromHex(data.colours.home)), moved: steps(fromHex(data.colours.moved)),
      batch: steps(fromHex(data.colours.batch || data.colours.moved)),
      ink: mix(ink, 1), quiet: mix(ink, 0.62), line: mix(ink, 0.16), hair: mix(ink, 0.07), band: mix(ink, 0.035),
      font: `10px ${getComputedStyle(root).fontFamily}`,
    };
    probe.remove();
  }
  // Batching counts only for a strategy that can batch, and only while the button is on.
  const batches = (one) => batching && one.canBatch;
  const isBatched = (j) => batches(film) && film.batchSize[j] > 0;
  const eurOf = (one) => (batches(one) ? one.eurBatch : one.eur);
  const co2Of = (one) => (batches(one) ? one.co2Batch : one.co2);
  const colourOf = (j) => (isBatched(j) ? paint.batch : film.site[j] === jobs.home[j] ? paint.home : paint.moved);

  // --- The fixed parts: buttons, numbers, site panels, legend -------------------------------
  function buildButtons(role, options, isPressed, onPick) {
    const group = root.querySelector(`[data-role="${role}"]`);
    group.replaceChildren();
    for (const [value, label] of options) {
      const button = make("button", "", label);
      button.type = "button";
      button.setAttribute("aria-pressed", String(isPressed(value)));
      button.addEventListener("click", () => {
        onPick(value);
        for (const other of group.children) other.setAttribute("aria-pressed", String(other === button));
      });
      group.append(button);
    }
  }

  function showPlaying() {
    root.classList.toggle("is-paused", !playing);
    part("play").setAttribute("aria-label", playing ? "Pause" : "Play");
  }

  const numbers = {};
  function buildNumbers() {
    const box = part("numbers");
    box.replaceChildren();
    for (const [key, label] of [["jobs", "Jobs arrived"], ["cost", "Total cost of these jobs"], ["co2", "CO2 from electricity"], ["saved", "Saved against the baseline"]]) {
      const tile = make("div", "jq-number");
      const value = make("div", "jq-number-value"), amount = make("span", ""), unit = make("small", ""), note = make("div", "jq-number-note");
      value.append(amount, unit);
      tile.append(make("div", "jq-number-label", label), value, note);
      box.append(tile);
      numbers[key] = { amount, unit, note };
    }
  }

  // The names next to a panel. A group that is too low for a name joins the small groups next to it:
  // 2 RTX4090 and 2 RTX3090 become "4 RTX".
  function labelGroups(groups) {
    const labels = [];
    for (const [name, count] of groups) {
      const small = count * ROW_PX < LABEL_MIN_PX, last = labels.at(-1);
      if (small && last?.small) { last.names.push(name); last.count += count; } else labels.push({ names: [name], count, small });
    }
    return labels.map((label) => [label.names, label.count]);
  }
  function sharedStart(names) {
    let length = 0;
    while (length < names[0].length && names.every((name) => name[length] === names[0][length])) length++;
    const start = names[0].slice(0, length).replace(/\d+$/, "");  // "RTX" for RTX4090 and RTX3090
    return names.length === 1 ? names[0] : start || "other";
  }

  function buildBoard() {
    board.replaceChildren();
    panels = data.lanes.map((lane, number) => {
      const rows = lane.groups.reduce((sum, [, count]) => sum + count, 0);
      const panel = make("div", "jq-site"), head = make("div", "jq-site-head"), body = make("div", "jq-site-body");
      const grid = make("span", "jq-site-grid"), load = make("span", "jq-site-load"), meter = make("span", "jq-meter");
      const fill = make("i", ""), loadText = make("span", "");
      grid.title = "Day-ahead price and carbon intensity of the zone at this time";
      meter.append(fill);
      load.append(meter, loadText);
      head.append(make("span", "jq-site-name", lane.city), make("span", "jq-site-zone", lane.zone), grid, load);
      const types = make("div", "jq-types"), bands = [];
      let top = 0;
      lane.groups.forEach(([name, count], at) => {
        bands.push({ name, top, count, shaded: at % 2 === 1 });
        top += count;
      });
      for (const [names, count] of labelGroups(lane.groups)) {
        const label = make("span", "", count * ROW_PX >= LABEL_MIN_PX ? `${count} ${sharedStart(names)}` : "");
        label.style.height = `${count * ROW_PX}px`;
        label.title = names.join(", ");
        types.append(label);
      }
      const canvas = make("canvas", "jq-canvas");
      canvas.setAttribute("role", "img");
      canvas.setAttribute("aria-label", `${lane.city}: the jobs on its ${rows} GPUs over time`);
      canvas.addEventListener("pointermove", (event) => showTip(event, number));
      canvas.addEventListener("pointerleave", () => { tip.hidden = true; });
      body.append(types, canvas);
      panel.append(head, body);
      board.append(panel);
      return { lane, rows, bands, panel, canvas, ctx: canvas.getContext("2d"), grid, fill, loadText, width: 0, hasAxis: false, shownBusy: -1 };
    });
  }

  function buildLegend() {
    const legend = part("legend");
    legend.replaceChildren();
    const entry = (className, colour, text) => {
      const item = make("span", ""), mark = make("i", className);
      if (colour) mark.style.setProperty("--c", colour);
      item.append(mark, text);
      legend.append(item);
    };
    entry("", paint.home.solid, "Job at its home site");
    entry("", paint.moved.solid, "Job moved here from another site");
    if (batching) entry("", paint.batch.solid, "Small jobs in one batch (one start-up)");
    entry("", paint.home.pale, "Planned");
    entry("", paint.home.done, "Finished");
    entry("is-now", "", "Now");
    legend.append(make("span", "", "Each row is one GPU."));
  }

  // --- The size of the panels -----------------------------------------------------------------
  function resize() {
    dpr = window.devicePixelRatio || 1;
    const lastRow = Math.max(...panels.map((panel) => panel.panel.offsetTop));
    for (const panel of panels) {
      panel.hasAxis = panel.panel.offsetTop === lastRow;  // only the last panel of each column has the time axis
      const height = panel.rows * ROW_PX + (panel.hasAxis ? AXIS_PX : 0);
      panel.canvas.style.height = `${height}px`;
      panel.width = panel.canvas.clientWidth;
      panel.canvas.width = Math.round(panel.width * dpr);
      panel.canvas.height = Math.round(height * dpr);
      panel.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }
    ppm = (panels[0]?.width || 0) / WINDOW_MIN;
    dirty = true;
  }

  // --- Drawing ----------------------------------------------------------------------------------
  // The x of a minute of the film, in a panel.
  const xOf = (minute) => minute * ppm - shift;

  function drawBackground(panel, tLeft) {
    const { ctx, width } = panel, bodyHeight = panel.rows * ROW_PX;
    ctx.clearRect(0, 0, width, bodyHeight + AXIS_PX);
    ctx.fillStyle = paint.band;
    for (const band of panel.bands) if (band.shaded) ctx.fillRect(0, band.top * ROW_PX, width, band.count * ROW_PX);
    // The time lines. They stand at the round hours of the clock (UTC), not of the film.
    const clockAtStart = (t0 / 60e3) % 1440;
    const showHours = TICK_MIN * ppm >= HOUR_LABEL_PX;
    ctx.font = paint.font;
    ctx.textBaseline = "middle";
    for (let clock = Math.ceil((clockAtStart + tLeft) / TICK_MIN) * TICK_MIN; clock < clockAtStart + tLeft + WINDOW_MIN; clock += TICK_MIN) {
      const minute = clock - clockAtStart, midnight = clock % 1440 === 0, x = Math.round(xOf(minute));
      ctx.fillStyle = midnight ? paint.line : paint.hair;
      ctx.fillRect(x, 0, 1, bodyHeight);
      if (panel.hasAxis && (midnight || showHours)) {
        ctx.fillStyle = midnight ? paint.ink : paint.quiet;
        ctx.fillText(midnight ? clockText(minute).day : clockText(minute).time, x + 4, bodyHeight + AXIS_PX / 2 + 1);
      }
    }
  }

  // Draw the bars of all jobs that the panels can show, and count the jobs that run now.
  function drawBars(tLeft) {
    const xNow = xOf(t), tRight = tLeft + WINDOW_MIN;
    const from = countUpTo(film.sortedStart, tLeft - film.longest, true), to = countUpTo(film.sortedStart, tRight);
    let running = 0;
    busy.fill(0);
    for (let i = from; i < to; i++) {
      const j = film.byStart[i], start = film.start[j], end = film.end[j];
      if (jobs.arrive[j] > t || end <= tLeft) continue;  // not here yet, or gone from the panel
      const site = film.site[j], panel = panels[site];
      if (start <= t && t < end) { running++; busy[site] += jobs.gpus[j]; }
      if (!panel) continue;
      const colour = colourOf(j), ctx = panel.ctx;
      const x0 = Math.max(xOf(start), -1), x1 = Math.min(Math.max(xOf(end), x0 + 1), panel.width + 1);
      for (let a = firstCard[j], last = firstCard[j + 1]; a < last;) {
        let b = a + 1;
        while (b < last && film.rows[b] === film.rows[b - 1] + 1) b++;  // cards next to each other: one bar
        const gap = isBatched(j) && !film.batchLast[j] ? 0 : GAP_PX;  // the rows of one batch touch: one block
        const y = film.rows[a] * ROW_PX, height = (b - a) * ROW_PX - gap;
        if (x0 < xNow) {  // the part behind the "now" line
          ctx.fillStyle = end > t ? colour.strong : colour.done;
          ctx.fillRect(x0, y, Math.min(x1, xNow) - x0, height);
        }
        if (x1 > xNow) {  // the part that is still planned
          const left = Math.max(x0, xNow);
          ctx.fillStyle = colour.pale;
          ctx.fillRect(left, y, x1 - left, height);
        }
        a = b;
      }
    }
    return running;
  }

  function drawPanelTexts(slot) {
    const xNow = Math.round(xOf(t));
    for (let site = 0; site < panels.length; site++) {
      const panel = panels[site];
      panel.ctx.fillStyle = paint.ink;
      panel.ctx.fillRect(xNow, 0, 1, panel.rows * ROW_PX);
      if (panel.shownBusy !== busy[site]) {
        panel.shownBusy = busy[site];
        panel.loadText.textContent = `${busy[site]} / ${panel.rows} busy`;
        panel.fill.style.transform = `scaleX(${panel.rows ? Math.min(1, busy[site] / panel.rows) : 0})`;
      }
      if (slot !== shownSlot) {
        const at = Math.min(slot, panel.lane.price.length - 1), price = panel.lane.price[at], carbon = panel.lane.carbon[at];
        setText(panel.grid, price == null || carbon == null ? "" : `${whole.format(price)} EUR/MWh · ${whole.format(carbon)} g/kWh`);
      }
    }
    shownSlot = slot;
  }

  function drawNumbers(arrived, started, running) {
    const cost = eurOf(film)[arrived], baseCost = eurOf(base)[arrived], co2 = co2Of(film)[arrived], baseCo2 = co2Of(base)[arrived];
    setText(numbers.jobs.amount, whole.format(arrived));
    setText(numbers.jobs.unit, `of ${whole.format(n)}`);
    setText(numbers.jobs.note, `${whole.format(film.moved[arrived])} moved · ${whole.format(film.late[arrived])} missed the deadline rule`
      + (batches(film) ? ` · ${whole.format(film.inBatch[arrived])} in batches` : ""));
    const against = (tile, value, baseValue) => {
      const change = baseValue > 0 ? Math.round((value / baseValue - 1) * 100) : 0;
      tile.note.className = "jq-number-note" + (film === base || change === 0 ? "" : change < 0 ? " is-good" : " is-bad");
      setText(tile.note, film === base ? "This is the baseline" : change === 0 ? "The same as the baseline"
        : `${change < 0 ? "▼" : "▲"} ${Math.abs(change)} % ${change < 0 ? "less" : "more"} than the baseline`);
    };
    setText(numbers.cost.amount, whole.format(cost));
    setText(numbers.cost.unit, "EUR");
    against(numbers.cost, cost, baseCost);
    setText(numbers.co2.amount, whole.format(co2));
    setText(numbers.co2.unit, "kg CO2e");
    against(numbers.co2, co2, baseCo2);
    const saved = baseCost - cost;
    setText(numbers.saved.amount, whole.format(saved));
    setText(numbers.saved.unit, "EUR");
    const withBatching = batches(film) ? " · with batching" : "";
    setText(numbers.saved.note, film === base ? "Pick a router to see its saving"
      : data.scale ? `x ${data.scale.factor.toFixed(1)} = ${whole.format(saved * data.scale.factor)} EUR at ${whole.format(data.scale.gpus)} GPUs (estimate)${withBatching}`
      : `The baseline costs ${whole.format(baseCost)} EUR${withBatching}`);
    setText(part("waiting").firstElementChild, whole.format(arrived - started));
    setText(root.querySelector('[data-role="running"]'), `${jobsText(running)} on ${gpuText(busy.reduce((sum, count) => sum + count, 0))}`);
    setText(root.querySelector('[data-role="finished"]'), jobsText(started - running));
  }

  // The jobs that arrived last, as cards in the queue. With `live`, each card flies to the site of its job.
  function showBatch(arrived, live) {
    cards.replaceChildren();
    if (arrived === 0) {
      setText(part("count"), "");
      setText(part("more"), "No job yet.");
      setText(status, "");
      return;
    }
    const at = jobs.arrive[arrived - 1];
    let first = arrived - 1, movedNow = 0, laterNow = 0;
    while (first > 0 && jobs.arrive[first - 1] === at) first--;
    const shown = [];
    for (let j = first; j < arrived; j++) {
      if (film.site[j] >= 0 && film.site[j] !== jobs.home[j]) movedNow++;
      if (film.start[j] > at) laterNow++;
      if (j - first >= MAX_CARDS) continue;
      const card = make("li", "jq-card");
      card.style.setProperty("--c", colourOf(j).solid);
      card.append(make("span", "", data.classes[jobs.class[j]]), make("span", "", gpuText(jobs.gpus[j])));
      cards.append(card);
      shown.push([card, j]);
    }
    const count = arrived - first;
    setText(part("count"), `${count} at ${clockText(at).time}`);
    setText(part("more"), count > MAX_CARDS ? `+ ${count - MAX_CARDS} more` : "");
    setText(status, `${clockText(at).date} ${clockText(at).time}: ${jobsText(count)} arrived. ${film.name} moves ${movedNow} to another site. ${laterNow} start later than they arrive.`);
    if (live) for (const [card, j] of shown) fly(card, j);
  }

  function fly(card, j) {
    const panel = panels[film.site[j]];
    if (!panel) return;
    const box = root.getBoundingClientRect(), from = card.getBoundingClientRect(), to = panel.canvas.getBoundingClientRect();
    const x = Math.min(Math.max(xOf(film.start[j]), xOf(t)), panel.width - 8), y = film.rows[firstCard[j]] * ROW_PX;
    const ghost = make("i", "jq-flight");
    ghost.style.setProperty("--c", colourOf(j).solid);
    part("flights").append(ghost);
    ghost.animate([
      { transform: `translate(${from.left - box.left}px, ${from.top - box.top + 10}px)`, opacity: 0.9 },
      { transform: `translate(${to.left - box.left + x}px, ${to.top - box.top + y}px) scale(0.5)`, opacity: 0.3 },
    ], { duration: FLIGHT_MS, easing: "cubic-bezier(0.3, 0.7, 0.3, 1)" }).onfinish = () => ghost.remove();
  }

  function draw(now) {
    dirty = false;
    if (!ppm) return;
    const tLeft = t - PAST_MIN;
    shift = Math.round(tLeft * ppm * dpr) / dpr;  // whole device pixels: the bars stay sharp while they move
    for (const panel of panels) drawBackground(panel, tLeft);
    const running = drawBars(tLeft);
    drawPanelTexts(Math.max(0, Math.floor(t / data.slot_min)));
    const arrived = countUpTo(jobs.arrive, t), started = countUpTo(film.sortedStart, t);
    drawNumbers(arrived, started, running);
    if (arrived !== shownArrived && (!playing || now - lastBatch >= BATCH_MS)) {
      const live = playing && !calm && !seeking && speed <= FLY_UP_TO_SPEED && arrived > shownArrived && shownArrived >= 0;
      showBatch(arrived, live);
      shownArrived = arrived;
      lastBatch = now;
    }
    const minute = Math.floor(t);
    if (minute !== shownClock) {
      shownClock = minute;
      const clock = clockText(t);
      part("clock-date").textContent = clock.date;
      part("clock-time").textContent = clock.time;
      if (!seeking) seek.value = String(Math.floor(t / data.slot_min) * data.slot_min);
    }
  }

  // --- The hover box: which job is under the mouse? ------------------------------------------
  function jobAt(site, minute, row, slack) {
    const from = countUpTo(film.sortedStart, minute - film.longest - slack, true), to = countUpTo(film.sortedStart, minute + slack);
    for (let i = to - 1; i >= from; i--) {
      const j = film.byStart[i];
      if (film.site[j] !== site || jobs.arrive[j] > t || film.end[j] + slack < minute) continue;
      for (let a = firstCard[j]; a < firstCard[j + 1]; a++) if (film.rows[a] === row) return j;
    }
    return -1;
  }

  function showTip(event, site) {
    const panel = panels[site], rect = panel.canvas.getBoundingClientRect();
    const minute = (event.clientX - rect.left + shift) / ppm, row = Math.floor((event.clientY - rect.top) / ROW_PX);
    const j = ppm ? jobAt(site, minute, row, 1.5 / ppm) : -1;
    tip.hidden = j < 0;
    if (j < 0) return;
    const band = panel.bands.find((one) => row >= one.top && row < one.top + one.count);
    const city = (number) => data.lanes[number]?.city ?? "an unknown site";
    const lines = [
      jobs.home[j] === site ? `Runs at its home site, ${city(site)}, on ${gpuText(jobs.gpus[j])} (${band.name})`
        : `Home ${city(jobs.home[j])}. Moved to ${city(site)}, on ${gpuText(jobs.gpus[j])} (${band.name})`,
      `Arrived ${clockText(jobs.arrive[j]).date} ${clockText(jobs.arrive[j]).time}. Starts ${clockText(film.start[j]).date} ${clockText(film.start[j]).time}. Runs ${lengthText(film.end[j] - film.start[j])}.`,
      `${eurText(eurOf(film)[j + 1] - eurOf(film)[j])} · ${co2Text(co2Of(film)[j + 1] - co2Of(film)[j])}`,
    ];
    if (isBatched(j)) {
      lines.push(`In a batch of ${film.batchSize[j]} small jobs that start together. Saves ${eurText((film.eur[j + 1] - film.eur[j]) - (film.eurBatch[j + 1] - film.eurBatch[j]))}.`);
    }
    tip.replaceChildren(make("b", "", data.classes[jobs.class[j]]), ...lines.map((line) => make("div", "", line)));
    if (film.isLate[j]) tip.append(make("div", "is-bad", "Missed the deadline rule"));
    const box = root.getBoundingClientRect();
    const left = event.clientX - box.left + 14, top = event.clientY - box.top + 14;
    tip.style.left = `${Math.max(8, Math.min(left, box.width - tip.offsetWidth - 8))}px`;
    tip.style.top = `${top + tip.offsetHeight > box.height - 8 ? top - tip.offsetHeight - 24 : top}px`;
  }

  // --- The clock of the film -------------------------------------------------------------------
  function tick(now) {
    frame = 0;
    const passed = Math.min(now - lastFrame, 100) / 1000;  // a long break (a hidden tab) does not make a jump
    lastFrame = now;
    if (playing && !seeking) {
      if (t >= endMin) {
        endSince ||= now;
        if (now - endSince >= END_PAUSE_MS) { t = 0; endSince = 0; shownArrived = -1; }
      } else {
        t = Math.min(endMin, t + passed * speed);
      }
      dirty = true;
    }
    if (dirty) draw(now);
    wake();
  }

  // The film runs only while it is on the screen and something can change.
  function wake() {
    if (!frame && visible && (playing || dirty)) {
      if (!playing) lastFrame = performance.now();
      frame = requestAnimationFrame(tick);
    }
  }

  function jumpTo(minute) {
    t = Math.max(0, Math.min(endMin, minute));
    endSince = 0;
    dirty = true;
    wake();
  }

  // --- The controls ------------------------------------------------------------------------------
  part("play").addEventListener("click", () => {
    playing = !playing;
    if (playing && t >= endMin) jumpTo(0);
    lastFrame = performance.now();
    showPlaying();
    wake();
  });
  seek.addEventListener("pointerdown", () => { seeking = true; });
  for (const name of ["pointerup", "pointercancel", "change"]) seek.addEventListener(name, () => { seeking = false; wake(); });
  seek.addEventListener("input", () => jumpTo(Number(seek.value)));

  const kind = part("kind");
  const mock = [data.jobs_are_mock && "MOCK jobs", data.grid_is_mock && "MOCK prices and grid carbon"].filter(Boolean);
  kind.classList.toggle("is-mock", mock.length > 0);
  function showKind() {
    const plain = mock.length ? `${mock.join(" and ")}: invented data. No number here is real.`
      : "A film of the result files. Real jobs, prices and grid carbon. Assumed fleet.";
    const gain = data.batching ? (data.batching.gain * 100).toFixed(1) : "";
    setText(kind, batching ? `${plain} Batching is an estimate: the batch model saved ${gain} % on top of good hours in its own `
      + `${data.batching.test_days}-day test, and the film spreads that share over the jobs in batches. The baseline never batches.` : plain);
  }
  seek.max = String(Math.ceil(endMin / data.slot_min) * data.slot_min);
  seek.step = String(data.slot_min);

  readColours();
  buildButtons("speed", SPEEDS, (value) => value === speed, (value) => { speed = value; });
  buildButtons("strategy", films.map((one) => [one.key, one.name]), (value) => value === film.key, (value) => {
    film = films.find((one) => one.key === value);
    shownArrived = -1;
    tip.hidden = true;
    dirty = true;
    wake();
  });
  const batchingGroup = root.querySelector('[data-role="batching"]');
  batchingGroup.hidden = !data.batching;
  if (data.batching) {
    buildButtons("batching", [[false, "One by one"], [true, "Batching"]], (value) => value === batching, (value) => {
      batching = value;
      buildLegend();
      showKind();
      shownArrived = -1;
      tip.hidden = true;
      dirty = true;
      wake();
    });
  }
  showKind();
  buildNumbers();
  buildBoard();
  buildLegend();
  showPlaying();

  const sizes = new ResizeObserver(() => { resize(); wake(); });
  sizes.observe(board);
  const onScreen = new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    lastFrame = performance.now();
    wake();
  });
  onScreen.observe(root);

  // Streamlit calls this when it takes the queue off the page.
  function stop() {
    if (root.jqStop !== stop) return;  // a newer film runs already
    root.jqStop = null;
    root.jqState = { t, speed, playing, strategy: film.key, batching };
    cancelAnimationFrame(frame);
    sizes.disconnect();
    onScreen.disconnect();
  }
  root.jqStop = stop;
  return stop;
}

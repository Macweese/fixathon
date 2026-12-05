// The animation of the simulated job queue.
//
// Python (src/job_queue.py) sends the data: the jobs, and for each router the site, the start hour and
// the cost of each job. This file only draws them. It decides nothing.
//
// Time is `t`: hours after the first decision time. The state of a job depends only on `t`:
//   WAITING   from `arrive`    the job is a card in the queue
//   PLANNED   from `dispatch`  the router placed it: a pale bar in the lane of its site
//   RUNNING   from `start`     the bar fills from the left
//   FINISHED  from the end     the bar fades, and the totals count the job
// So a jump in time is easy: clear the page and draw the state for the new `t`.

const WAITING = 0, PLANNED = 1, RUNNING = 2, FINISHED = 3;
const PAST_H = 3;           // hours that stay visible to the left of the "now" line
const WINDOW_H = 36;        // hours that the board shows in total
const ROW_PX = 20;          // height of one row of bars in a lane
const LANE_PAD_PX = 8;      // free space above and below the bars of a lane
const MIN_ROWS = 2;         // a lane is never lower than its label
const TOP_PX = 20;          // free space above the lanes, for the "now" label
const AXIS_PX = 20;         // height of the time axis below the lanes
const TIGHT_PPH = 12;       // below this width of one hour, the axis shows only the days
const SPEEDS = [1, 4, 16];  // simulated hours for each real second
const FLIGHT_MS = 450;      // how long a job flies from the queue to its lane
const END_PAUSE_MS = 4000;  // how long the film waits at the end before it starts again
const NUMBERS = [["cost", "Electricity cost", "EUR"], ["co2", "CO2 from electricity", "kg"], ["wear", "Hardware wear", "EUR"]];

export default function (component) {
  const { data, parentElement } = component;
  const root = parentElement.querySelector(".jq");
  const part = (name) => root.querySelector(".jq-" + name);
  const view = part("view"), layer = part("layer"), cards = part("cards"), seek = part("seek"), tip = part("tip");
  const jobs = data.jobs, reference = data.reference;
  const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;  // the visitor asked for less motion
  const t0 = Date.parse(data.t0);
  const endH = data.end_h + PAST_H;
  const whole = new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 });
  const clockParts = new Intl.DateTimeFormat("en-GB", {
    timeZone: data.tz, weekday: "short", day: "2-digit", month: "short", hour: "2-digit", minute: "2-digit", hourCycle: "h23",
  });

  // Streamlit can run this function again for the same page parts, for example when the theme changes.
  // Then the old film must stop first. The new film goes on where the old film was.
  root.jqStop?.();
  const before = root.jqState || {};
  let router = data.routers.find((one) => one.name === before.router) || data.routers[0];
  let t = Math.min(before.t || 0, endH);
  let speed = before.speed || SPEEDS[0];
  let playing = before.playing ?? !calm;
  let visible = false;   // is the queue on the screen?
  let pph = 0;           // pixels for one hour
  let next = 0;          // the first job that did not arrive yet
  let active = [];       // the jobs on the page: {j, state, card, bar, fill}
  let totals = {};       // the sums over the finished jobs
  let laneTop = [];      // the top of each lane, in pixels
  let seeking = false;   // does the visitor drag the time slider?
  let frame = 0, lastFrame = 0, endSince = 0, shownClock = -1, shownSeek = -1;

  // --- Small helpers -----------------------------------------------------------------------
  function make(tag, className, text) {
    const element = document.createElement(tag);
    element.className = className;
    if (text !== undefined) element.textContent = text;  // textContent: a name in the data is never read as HTML
    return element;
  }
  const endOf = (j) => router.start[j] + jobs.duration[j];
  const describe = (j) => `${whole.format(jobs.power[j])} kW · ${jobs.duration[j]} h`;

  function stateOf(j) {
    if (t < jobs.dispatch[j]) return WAITING;
    if (t < router.start[j]) return PLANNED;
    return t < endOf(j) ? RUNNING : FINISHED;
  }

  function clockText(hours) {
    const found = {};
    for (const { type, value } of clockParts.formatToParts(t0 + hours * 3600e3)) found[type] = value;
    return { date: `${found.weekday} ${found.day} ${found.month}`, time: `${found.hour}:${found.minute}` };
  }

  // --- The fixed parts: buttons, numbers, lanes, time axis ---------------------------------
  // Make one group of buttons. One button of the group is chosen. `choose` gets the number of the clicked button.
  function buildButtons(role, labels, chosen, choose) {
    const buttons = labels.map((label, number) => {
      const button = make("button", "", label);
      button.type = "button";
      button.setAttribute("aria-pressed", number === chosen);
      button.onclick = () => {
        buttons.forEach((other) => other.setAttribute("aria-pressed", other === button));
        choose(number);
      };
      return button;
    });
    root.querySelector(`[data-role="${role}"]`).replaceChildren(...buttons);
  }

  function buildControls() {
    buildButtons("speed", SPEEDS.map((value) => value + "×"), SPEEDS.indexOf(speed), (n) => { speed = SPEEDS[n]; });
    buildButtons("router", data.routers.map((one) => one.name), data.routers.indexOf(router),
                 (n) => { router = data.routers[n]; buildLanes(); redraw(); });
    // The film says what it is: a simulation. MOCK data is never shown as real data.
    part("kind").textContent = `Simulation · invented jobs · ${data.is_mock ? "MOCK" : "real"} grid data`;
    part("kind").classList.toggle("is-mock", data.is_mock);
    showPlaying();
  }

  function showPlaying() {
    root.classList.toggle("is-paused", !playing);
    part("play").setAttribute("aria-label", playing ? "Pause" : "Play");
  }

  function buildNumbers() {
    const titles = ["Jobs finished", ...NUMBERS.map(([, title]) => title)];
    part("numbers").replaceChildren(...titles.map((title) => {
      const box = make("div", "jq-number");
      box.append(make("div", "jq-number-label", title), make("div", "jq-number-value"), make("div", "jq-number-note"));
      return box;
    }));
  }

  function buildLanes() {
    const labels = [], lanes = [];
    let top = TOP_PX;
    laneTop = data.sites.map((site, number) => {
      const height = Math.max(MIN_ROWS, router.rows[number]) * ROW_PX + 2 * LANE_PAD_PX;
      const label = make("div", "jq-label");
      const name = make("div", "jq-label-name"), load = make("div", "jq-label-load");
      name.append(make("span", "jq-dot"), make("span", "", site.city));
      const meter = make("span", "jq-meter");
      meter.append(make("i", ""));
      load.append(meter, make("span", "jq-load-text"));
      label.append(name, load);
      label.style.height = height + "px";
      label.style.setProperty("--c", site.colour);
      const lane = make("div", "jq-lane");
      lane.style.top = top + "px";
      labels.push(label);
      lanes.push(lane);
      top += height;
      return top - height;
    });
    part("labels").replaceChildren(...labels);
    view.querySelectorAll(".jq-lane").forEach((lane) => lane.remove());
    view.prepend(...lanes);
    view.style.height = top + AXIS_PX + "px";
  }

  function buildAxis() {
    layer.replaceChildren(...data.ticks.map(([hours, label, isMidnight]) => {
      const tick = make("div", isMidnight ? "jq-tick is-midnight" : "jq-tick");
      tick.style.setProperty("--x", hours);
      tick.append(make("span", "", label));
      return tick;
    }));
  }

  // --- One job: a card in the queue, then a bar on the board -------------------------------
  function addCard(item, animate) {
    item.card = make("li", "jq-card");
    item.card.append(make("span", "", "#" + jobs.id[item.j]), make("span", "", describe(item.j)));
    cards.append(item.card);
    if (animate) {
      item.card.animate([{ opacity: 0, transform: "translateX(-8px)" }, { opacity: 1, transform: "none" }],
                        { duration: 240, delay: 40 * (cards.children.length - 1), fill: "backwards", easing: "ease-out" });
    }
  }

  function removeCard(item, animate) {
    const rest = [...cards.children].filter((card) => card !== item.card);
    const tops = animate ? rest.map((card) => card.getBoundingClientRect().top) : [];
    item.card.remove();
    item.card = null;
    rest.forEach((card, number) => {  // the other cards move up
      const moved = animate ? tops[number] - card.getBoundingClientRect().top : 0;
      if (moved) card.animate([{ transform: `translateY(${moved}px)` }, { transform: "none" }], { duration: 220, easing: "ease-out" });
    });
  }

  function addBar(item) {
    const j = item.j, site = router.site[j];
    item.bar = make("div", "jq-job");
    item.fill = make("i", "");
    item.bar.append(item.fill, make("span", "", whole.format(jobs.power[j]) + " kW"));
    item.bar.dataset.job = j;
    item.bar.style.setProperty("--c", data.sites[site].colour);
    item.bar.style.setProperty("--x", router.start[j]);
    item.bar.style.setProperty("--w", jobs.duration[j]);
    item.bar.style.top = laneTop[site] + LANE_PAD_PX + router.row[j] * ROW_PX + "px";
    layer.append(item.bar);
  }

  // Show the job on its way from the queue card (`from`) to its bar. The bar is hidden until it lands.
  function fly(from, item) {
    const duration = FLIGHT_MS / Math.sqrt(speed);
    const to = item.bar.getBoundingClientRect(), board = view.getBoundingClientRect(), frameBox = root.getBoundingClientRect();
    const drift = playing ? speed * pph * duration / 1000 : 0;  // the board moves on during the flight
    const left = Math.max(to.left - drift, board.left), right = Math.min(to.right - drift, board.right);
    if (right - left < 2) return;  // the place of the job is not on the screen
    const flight = make("div", "jq-flight");
    flight.style.cssText = `left:${from.left - frameBox.left}px;top:${from.top - frameBox.top}px;width:${from.width}px;height:${from.height}px`;
    flight.style.setProperty("--c", data.sites[router.site[item.j]].colour);
    part("flights").append(flight);
    const bar = item.bar;
    bar.style.visibility = "hidden";
    const landed = `translate(${left - from.left}px, ${to.top - from.top}px) scale(${(right - left) / from.width}, ${to.height / from.height})`;
    flight.animate([{ transform: "none", opacity: 1 }, { transform: landed, opacity: 0.5 }], { duration, easing: "cubic-bezier(0.3, 0, 0.2, 1)" })
      .finished.then(() => { flight.remove(); bar.style.visibility = ""; }, () => {});
  }

  // Move one job to its new state. `live` is false after a jump in time: then nothing moves.
  function enter(item, state, live) {
    const j = item.j, animate = live && !calm;
    if (state === WAITING) {
      addCard(item, animate);
    } else {
      const from = item.card && animate ? item.card.getBoundingClientRect() : null;
      if (item.card) removeCard(item, animate);
      if (!item.bar) {
        addBar(item);
        if (from) fly(from, item);
        if (live) part("status").textContent = `Last decision: job #${jobs.id[j]} (${describe(j)}) runs in ${data.sites[router.site[j]].city}, start ${startText(j)}.`;
      }
      item.bar.classList.toggle("is-finished", state === FINISHED);
      if (state === FINISHED) {
        item.fill.style.transform = "scaleX(1)";
        count(j);
      }
    }
    item.state = state;
  }

  function startText(j) {
    const start = clockText(router.start[j]);
    return `${start.date}, ${start.time}`;
  }

  function count(j) {
    totals.jobs += 1;
    for (const [key] of NUMBERS) {
      totals[key] += router[key][j];
      totals["reference_" + key] += reference[key][j];
    }
  }

  // --- One step of the film ------------------------------------------------------------------
  // Bring every job to its state at time `t`. Return true if a job changed its state.
  function step(live) {
    let changed = false;
    while (next < jobs.id.length && jobs.arrive[next] <= t) {
      const j = next++;
      if (endOf(j) <= t - PAST_H) count(j);  // it left the board already (only after a jump in time)
      else active.push({ j, state: -1, card: null, bar: null, fill: null });
      changed = true;
    }
    let kept = 0;
    for (const item of active) {
      const state = stateOf(item.j);
      if (state !== item.state) { enter(item, state, live); changed = true; }
      if (endOf(item.j) > t - PAST_H) active[kept++] = item;
      else item.bar?.remove();  // the bar moved off the left edge
    }
    active.length = kept;
    return changed;
  }

  // The parts that change in every frame: the position of the board, the bars that fill, the clock.
  function drawFrame() {
    layer.style.transform = `translate3d(${(PAST_H - t) * pph}px, 0, 0)`;
    for (const item of active) {
      if (item.state === RUNNING) item.fill.style.transform = `scaleX(${(t - router.start[item.j]) / jobs.duration[item.j]})`;
    }
    const tenMinutes = Math.floor(t * 6);
    if (tenMinutes !== shownClock) {
      shownClock = tenMinutes;
      const clock = clockText(tenMinutes / 6);
      part("clock-date").textContent = clock.date;
      part("clock-time").textContent = clock.time;
    }
    const quarter = Math.floor(t * 4);
    if (quarter !== shownSeek && !seeking) {
      shownSeek = quarter;
      seek.value = t;
    }
  }

  // The parts that change only when a job changes its state: the numbers, the queue, the load of each site.
  function drawNumbers() {
    const boxes = part("numbers").children;
    const running = active.filter((item) => item.state === RUNNING);
    const waiting = active.filter((item) => item.state === WAITING).length;
    boxes[0].children[1].replaceChildren(whole.format(totals.jobs), make("small", "", "of " + whole.format(jobs.id.length)));
    boxes[0].children[2].textContent = `${running.length} running · ${waiting} in the queue`;
    NUMBERS.forEach(([key, , unit], number) => {
      const box = boxes[number + 1], note = box.children[2], before = totals["reference_" + key];
      box.children[1].replaceChildren(whole.format(totals[key]), make("small", "", unit));
      const change = before > 0 ? Math.round(100 * (totals[key] / before - 1)) : null;  // null: nothing to compare yet
      note.classList.toggle("is-good", change < 0);
      note.classList.toggle("is-bad", change > 0);
      note.textContent = change === null ? "No job is finished yet"
        : change === 0 ? "The same as the reference"
        : `${change < 0 ? "▼" : "▲"} ${Math.abs(change)} % ${change < 0 ? "less" : "more"} than the reference`;
    });

    part("count").textContent = waiting || "";
    const isLast = next >= jobs.id.length;
    part("empty").textContent = waiting ? "" : isLast ? "No more jobs." : `Empty. The next jobs arrive at ${clockText(jobs.arrive[next]).time}.`;

    const load = data.sites.map((site) => data.base_share * site.capacity_kw);  // the other customers
    for (const item of running) load[router.site[item.j]] += jobs.power[item.j];
    [...part("labels").children].forEach((label, number) => {
      const share = load[number] / data.sites[number].capacity_kw;
      label.querySelector(".jq-meter i").style.transform = `scaleX(${Math.min(share, 1)})`;
      label.querySelector(".jq-load-text").textContent = `${Math.round(100 * share)} % full`;
    });
  }

  // Clear the page and draw the state for the time `t` again. Use it after a jump in time.
  function redraw() {
    for (const item of active) { item.card?.remove(); item.bar?.remove(); }
    part("flights").replaceChildren();
    part("status").textContent = "";
    tip.hidden = true;
    active = [];
    next = 0;
    totals = { jobs: 0 };
    for (const [key] of NUMBERS) totals[key] = totals["reference_" + key] = 0;
    shownClock = shownSeek = -1;
    step(false);
    drawNumbers();
    drawFrame();
  }

  // --- The loop ------------------------------------------------------------------------------
  function tick(now) {
    const seconds = Math.min(now - lastFrame, 100) / 1000;  // after a long stop, do not jump ahead
    lastFrame = now;
    if (t < endH) {
      t = Math.min(t + seconds * speed, endH);
      endSince = now;
    } else if (now - endSince > END_PAUSE_MS) {  // the end: wait, then start again
      t = 0;
      redraw();
    }
    if (step(true)) drawNumbers();
    drawFrame();
    frame = playing && visible ? requestAnimationFrame(tick) : 0;
  }

  // Start the loop if it must run and does not run. A hidden or paused queue uses no processor time.
  function wake() {
    if (frame || !playing || !visible) return;
    lastFrame = endSince = performance.now();
    frame = requestAnimationFrame(tick);
  }

  // --- What the visitor can do -----------------------------------------------------------------
  part("play").onclick = () => { playing = !playing; showPlaying(); wake(); };
  seek.max = endH;
  seek.oninput = () => { t = Number(seek.value); redraw(); };
  seek.onpointerdown = () => { seeking = true; };  // while the visitor drags the slider, the film does not move it
  seek.onpointerup = seek.onpointercancel = seek.onchange = () => { seeking = false; };

  layer.onpointermove = (event) => {
    const bar = event.target.closest(".jq-job");
    if (!bar) { tip.hidden = true; return; }
    const j = Number(bar.dataset.job), end = clockText(endOf(j)), frameBox = root.getBoundingClientRect();
    const lines = [`${data.sites[router.site[j]].city}, ${startText(j)} to ${end.time}`,
                   ...NUMBERS.map(([key, title, unit]) => `${title}: ${router[key][j].toFixed(1)} ${unit}`)];
    tip.replaceChildren(make("b", "", `Job #${jobs.id[j]} · ${describe(j)}`), ...lines.map((line) => make("div", "", line)));
    tip.hidden = false;
    tip.style.left = Math.min(event.clientX - frameBox.left + 12, frameBox.width - tip.offsetWidth - 8) + "px";
    tip.style.top = event.clientY - frameBox.top + 14 + "px";
  };
  layer.onpointerleave = () => { tip.hidden = true; };

  // The board fills its box. When the box changes its width, one hour gets a new width in pixels.
  const sizes = new ResizeObserver(() => {
    if (!view.clientWidth) return;  // the queue is on a hidden tab
    pph = view.clientWidth / WINDOW_H;
    root.style.setProperty("--pph", pph);
    root.classList.toggle("is-tight", pph < TIGHT_PPH);
    drawFrame();
  });
  const onScreen = new IntersectionObserver(([entry]) => { visible = entry.isIntersecting; wake(); });

  // The CSS file reads these sizes, so each size is written in one place only.
  root.style.setProperty("--past", PAST_H);
  root.style.setProperty("--top", TOP_PX + "px");
  root.style.setProperty("--axis", AXIS_PX + "px");
  buildControls();
  buildNumbers();
  buildLanes();
  buildAxis();
  redraw();
  sizes.observe(view);
  onScreen.observe(root);

  // Stop the film and remember where it was. Streamlit calls this when it takes the queue off the page.
  function stop() {
    if (root.jqStop !== stop) return;  // a newer film runs already
    root.jqStop = null;
    root.jqState = { t, speed, playing, router: router.name };
    cancelAnimationFrame(frame);
    sizes.disconnect();
    onScreen.disconnect();
  }
  root.jqStop = stop;
  return stop;
}

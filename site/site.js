// Starts the live job queue on the website.
//
// The animation is job_queue.js, the same file as in the app (src/job_queue.js). In the app Streamlit calls it
// with the data and the element of the queue. Here this file does the same: it reads film.json, which
// src/build_site.py made from the result files, and gives it to the animation.
//
// The bars of the film have one colour set for the light page and one for the dark page. When the visitor's
// system changes between light and dark, the film starts again with the other colours, at the same point in time.

import runQueue from "./job_queue.js";

const config = JSON.parse(document.getElementById("site-config").textContent);
const holder = document.getElementById("queue");
const dark = matchMedia("(prefers-color-scheme: dark)");
let film = null;

function start() {
  if (!film) return;
  film.colours = config.colours[dark.matches ? "dark" : "light"];
  runQueue({ data: film, parentElement: holder });
}

function fail(reason) {
  const status = holder.querySelector(".jq-status");
  if (status) status.textContent = `The film could not be loaded (${reason}). Load the page again.`;
}

fetch(config.film)
  .then((response) => {
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    return response.json();
  })
  .then((data) => {
    film = data;
    start();
  })
  .catch((error) => fail(error.message));

dark.addEventListener("change", start);

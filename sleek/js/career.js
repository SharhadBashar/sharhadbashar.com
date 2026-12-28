// Both layouts use the same native disclosures, dates and logos.
(() => {
  const career = document.getElementById("career");
  const graph = career.querySelector(".branches");
  const list = career.querySelector(".timeline");
  const heading = document.getElementById("experience-heading");
  const switcher = document.querySelector(".career-switch");
  const previous = switcher.querySelector(".career-prev");
  const next = switcher.querySelector(".career-next");
  const views = [
    { id: "split", title: heading.innerHTML, label: "Career so far", includes: () => true },
    {
      id: "work",
      title: 'Work <span class="ampersand">&amp;</span> internships<span>.</span>',
      label: "Work & internships",
      includes: ({ branch, entry }) => branch !== "education" && !["cnrl", "western", "brainstation"].includes(entry),
    },
    {
      id: "education",
      title: "Education<span>.</span>",
      label: "Education",
      includes: (row) => row.branch === "education",
    },
  ];
  const rows = Array.from(list.children, (item) => {
    const [start, end = start] = Array.from(item.querySelectorAll("time"), (time) => Number(time.textContent));
    const { entry, branch, side } = item.dataset;
    return {
      item, entry, branch, start, end, right: side === "right",
      details: item.querySelector("details"),
      summary: item.querySelector("summary"),
      marker: item.querySelector(".commit"),
    };
  });
  const years = new Set(rows.flatMap(({ start, end }) => [start, end]));
  const latest = Math.max(...years);
  const earliest = Math.min(...years);
  career.dataset.latest = latest;
  career.dataset.earliest = earliest;

  function svg(tag, attributes, parent = graph) {
    const node = document.createElementNS(graph.namespaceURI, tag);
    for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
    parent.append(node);
    return node;
  }

  function fork(axis, x, from, to, bend) {
    const curve = bend * 0.62;
    return `M${axis} ${from}
      C${axis} ${from + curve} ${x} ${from + bend - curve} ${x} ${from + bend}
      V${to - bend}
      C${x} ${to - bend + curve} ${axis} ${to - curve} ${axis} ${to}`;
  }

  function junction(cx, cy, year) {
    const pin = svg("circle", { class: "junction", cx, cy, r: 4.5 });
    if (year) pin.dataset.year = year;
  }

  // Follow the actual marker centers when a role wraps or expands.
  function drawHistory() {
    const bounds = graph.getBoundingClientRect();
    const points = rows.filter((row) => !row.item.hidden).map(({ marker, branch }) => {
      const box = marker.getBoundingClientRect();
      return { branch, x: box.left + box.width / 2 - bounds.left, y: box.top + box.height / 2 - bounds.top };
    });
    const first = points[0];
    const last = points.at(-1);
    const school = first.branch === "education";
    const axis = school ? first.x - Math.min(first.x - 6, 42) : first.x;
    const top = school ? 0 : first.y;
    const bottom = Math.min(bounds.height, last.y + 52);
    svg("path", { class: "axis", d: `M${axis} ${top} V${bottom}` });
    if (school) {
      const bend = Math.min(38, first.y - top - 8, bottom - last.y - 8);
      svg("path", { "data-branch": "education", d: fork(axis, first.x, top, bottom, bend) });
      junction(axis, top);
      junction(axis, bottom);
      return;
    }
    points.forEach(({ branch, x, y }, i) => {
      if (branch === "main") return;
      const before = points[i - 1];
      const after = points[i + 1];
      const from = before.branch === "main" ? before.y : (before.y + y) / 2 + 5;
      const to = !after ? bottom : after.branch === "main" ? after.y : (y + after.y) / 2 - 5;
      const bend = Math.min(43, (x - axis) * 1.5, y - from - 8, to - y - 8);
      svg("path", { "data-branch": branch, d: fork(axis, x, from, to, bend) });
    });
    junction(axis, bottom);
  }

  function highlight() {
    if (career.dataset.view !== "split") return;
    const active = rows.find((row) => row.details.open)
      || rows.find((row) => row.summary.matches(":hover, :focus-visible"));
    for (const row of rows) {
      row.route.classList.toggle("active", row === active);
      row.route.classList.toggle("muted", !!active && row !== active);
    }
    for (const pin of graph.querySelectorAll("[data-year]")) {
      const year = Number(pin.dataset.year);
      const match = active && (year === active.start || year === active.end);
      pin.setAttribute("r", match ? 6 : 4.5);
      pin.dataset.branch = match ? active.branch : "axis";
    }
  }

  function drawSplit() {
    const width = list.getBoundingClientRect().width;
    const axis = width / 2;
    const gap = axis - rows[0].item.getBoundingClientRect().width;
    const lane = gap * (width < 540 ? 0.64 : 0.68);
    const radius = width < 540 ? 4.2 : 6;
    // Separate labels for overlapping roles without moving their year junctions.
    const offset = { fora: -0.38, inspectly: -0.88, brainstation: 0.32, azerion: -0.08, microsoft: 0.38, waterloo: -0.32, mcgill: -0.18 };
    const previous = new Map();
    let step = 42;
    for (const row of rows) {
      const half = row.summary.getBoundingClientRect().height / 2;
      const at = latest - (row.start + row.end) / 2 + (offset[row.entry] || 0);
      const prior = previous.get(row.right);
      if (prior) step = Math.max(step, (prior.half + half + 12) / (at - prior.at));
      step = Math.max(step, half / at, half / (latest - earliest - at));
      previous.set(row.right, { at, half });
      row.at = at;
      row.half = half;
    }
    step = Math.ceil(step);
    // Keep concurrent roles together when inserting space for expanded details.
    const open = rows.find((row) => row.details.open);
    const extra = open ? open.details.getBoundingClientRect().height - 2 * open.half : 0;
    const y = (at) => 8 + at * step + (open && at > open.at + 0.5 ? extra : 0);
    const yearY = (year) => y(latest - year);
    list.style.height = yearY(earliest) + 8 + "px";
    svg("path", { class: "axis", d: `M${axis} 8 V${yearY(earliest)}` });
    for (const row of rows) {
      const { branch, right, start, end } = row;
      const label = y(row.at);
      row.item.style.top = label - row.half + "px";
      const from = yearY(end);
      const to = yearY(start);
      const outer = rows.find((other) => other.right === right && end < other.end && end > other.start);
      const dx = (right ? lane : -lane) * (outer ? 0.56 : 1);
      const x = axis + dx;
      const clearance = Math.min(label - from, to - label) - radius - 2;
      const bend = Math.min((to - from) * 0.4, Math.abs(dx) * 0.8, 40, Math.max(step / 4, clearance));
      const center = from === to ? from : Math.max(from + bend + radius, Math.min(label, to - bend - radius));
      if (outer && start < outer.start) {
        // Leave a small gap at a crossover to distinguish it from a merge.
        svg("path", { class: "crossover", d: `M${x} ${from + bend} V${to - bend}` });
      }
      row.route = svg("g", { class: "route", "data-branch": branch });
      const reach = Math.min(Math.abs(dx) * 1.25, 24);
      const loop = `M${axis} ${from}
        C${axis + dx / 2} ${from - reach} ${x} ${from - reach} ${x} ${from}
        C${x} ${from + reach} ${axis + dx / 2} ${from + reach} ${axis} ${from}`;
      svg("path", { d: from === to ? loop : fork(axis, x, from, to, bend) }, row.route);
      if (branch === "education") {
        const r = radius * 0.9;
        svg("rect", { x: x - r, y: center - r, width: r * 2, height: r * 2, rx: 2, transform: `rotate(45 ${x} ${center})` }, row.route);
      } else {
        svg("circle", { cx: x, cy: center, r: radius }, row.route);
      }
    }
    for (let year = earliest; year <= latest; year++) {
      const cy = yearY(year);
      if (year === earliest || year === latest) svg("circle", { class: "ring", cx: axis, cy, r: 8 });
      if (years.has(year)) junction(axis, cy, year);
      else svg("path", { class: "tick", d: `M${axis - 4} ${cy} h8` });
    }
    highlight();
  }

  function draw() {
    graph.replaceChildren();
    if (career.dataset.view === "split") drawSplit();
    else drawHistory();
  }

  let index = 0;
  const adjacent = (step) => (index + step + views.length) % views.length;

  function showView() {
    const { id, title, label, includes } = views[index];
    career.dataset.view = id;
    heading.innerHTML = title;
    list.setAttribute("aria-label", label);
    list.style.height = "";
    for (const row of rows) {
      row.details.open = false;
      row.item.hidden = !includes(row);
      row.item.style.top = "";
    }
    switcher.querySelector("span").textContent = label;
    previous.setAttribute("aria-label", "Previous view, " + views[adjacent(-1)].label);
    next.setAttribute("aria-label", "Next view, " + views[adjacent(1)].label);
    draw();
  }

  function changeView(step) {
    index = adjacent(step);
    showView();
    heading.focus({ preventScroll: true });
    heading.scrollIntoView({ block: "start", behavior: "instant" });
  }
  previous.addEventListener("click", () => changeView(-1));
  next.addEventListener("click", () => changeView(1));
  showView();
  switcher.hidden = false;
  const observer = new ResizeObserver(draw);
  for (const row of rows) {
    observer.observe(row.item);
    row.summary.addEventListener("pointerenter", highlight);
    row.summary.addEventListener("pointerleave", highlight);
    row.summary.addEventListener("focus", highlight);
    row.summary.addEventListener("blur", highlight);
  }
  document.fonts.ready.then(draw);
})();

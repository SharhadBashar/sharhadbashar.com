const root = document.documentElement;
const theme = document.getElementById("theme");
const themeColor = document.querySelector('meta[name="theme-color"]');
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");

function updateThemeControl() {
  const night = root.classList.contains("night");
  theme.setAttribute("aria-pressed", String(night));
  theme.title = night ? "Switch to light mode" : "Switch to dark mode";
  themeColor.content = night ? root.dataset.dark : root.dataset.light;
}

updateThemeControl();
theme.hidden = false;

function toggleTheme() {
  const night = root.classList.toggle("night");
  updateThemeControl();
  try {
    localStorage.setItem("sharhad-theme-skyline", night ? "dark" : "light");
  } catch {}
}

theme.addEventListener("click", () => {
  if (!document.startViewTransition || reducedMotion.matches) {
    toggleTheme();
    return;
  }
  document.startViewTransition(toggleTheme);
});

const header = document.querySelector("header");
let headerSlide;

function setHeaderPinned(pinned) {
  if (reducedMotion.matches || !header.animate) {
    headerSlide?.cancel();
    headerSlide = null;
    header.classList.toggle("pinned", pinned);
    return;
  }

  if (headerSlide) {
    // Keep the current position if the user changes scroll direction mid-slide.
    headerSlide.reverse();
  } else {
    if (header.classList.contains("pinned") === pinned) return;
    header.classList.add("pinned");
    const hidden = { transform: "translateY(-16px)", opacity: 0 };
    const visible = { transform: "translateY(0)", opacity: 1 };
    headerSlide = header.animate(pinned ? [hidden, visible] : [visible, hidden], {
      duration: pinned ? 380 : 300,
      easing: "cubic-bezier(0.22, 0.7, 0.25, 1)",
      fill: "both",
    });
  }

  // Keep the bar fixed until it has slid all the way out.
  headerSlide.onfinish = () => {
    header.classList.toggle("pinned", pinned);
    headerSlide.cancel();
    headerSlide = null;
  };
}

// Section links leave space for the bar, so count the last strip of skyline as covered.
const landingObserver = new IntersectionObserver(([entry]) => {
  setHeaderPinned(!entry.isIntersecting);
}, { rootMargin: "-54px 0px 0px" });
landingObserver.observe(document.querySelector(".landing"));

// Use the same star positions each time the night sky is shown.
const stars = document.querySelector(".stars");
for (let i = 1; i <= 112; i++) {
  const star = document.createElement("i");
  const size = i % 6 === 0 ? "3px" : "2px";
  star.style.left = ((i * 177.547) % 100) + "%";
  star.style.top = ((i * i * 41.359) % 73) + "%";
  star.style.width = star.style.height = size;
  star.style.opacity = ((i % 5) + 1) * 0.18;
  star.style.setProperty("--period", 3 + ((i * 17) % 41) / 10 + "s");
  star.style.setProperty("--delay", -((i * 31) % 71) / 10 + "s");
  stars.appendChild(star);
}

const filters = document.querySelectorAll("[data-type]");
const projects = document.querySelectorAll("[data-category]");
const resultCount = document.getElementById("filter-count");

document.querySelector(".filters").hidden = false;
filters.forEach((button) => {
  button.addEventListener("click", () => {
    const type = button.dataset.type;
    filters.forEach((filter) => filter.setAttribute("aria-pressed", String(filter === button)));
    let visible = 0;
    projects.forEach((project) => {
      project.hidden = type !== "all" && type !== project.dataset.category;
      if (!project.hidden) visible++;
    });
    resultCount.textContent = `${button.textContent}, showing ${visible} of ${projects.length} projects.`;
  });
});

const historySection = document.querySelector(".career-history");
const timeline = historySection.querySelector(".timeline");
const graph = historySection.querySelector(".branches");
const routes = graph.querySelector(".routes");
const junctions = graph.querySelector(".junctions");

function addShape(parent, name) {
  const shape = document.createElementNS("http://www.w3.org/2000/svg", name);
  parent.append(shape);
  return shape;
}

// A single chronological list keeps reading order intact when the columns collapse.
const entries = Array.from(timeline.children, row => {
  const [start, end] = Array.from(row.querySelectorAll(".years time"), time => Number(time.textContent));
  const path = addShape(routes, "path");
  path.dataset.branch = row.dataset.branch;
  path.dataset.route = row.dataset.entry;
  return { row, start, end, path, marker: row.querySelector(".commit") };
});
const years = [...new Set(entries.flatMap(({ start, end }) => [start, end]))].sort((a, b) => b - a);
const yearMarks = years.map(year => {
  const group = addShape(junctions, "g");
  const box = addShape(group, "rect");
  const label = addShape(group, "text");
  label.setAttribute("y", 4);
  label.textContent = year;
  return { year, group, box };
});
for (const { row, end } of entries) {
  row.style.setProperty("--year-row", years.indexOf(end) + 1);
}

function yearPositions(bounds, lanes) {
  const positions = new Map();
  for (const { row, end } of entries) {
    if (!positions.has(end)) positions.set(end, row.getBoundingClientRect().top - bounds.top);
  }
  positions.set(years.at(-1), bounds.height);

  // Years with only a start date fall between the adjacent dated rows.
  const anchors = years.filter(year => positions.has(year));
  for (const year of years) {
    if (positions.has(year)) continue;
    const index = anchors.findIndex(anchor => anchor < year);
    const newer = anchors[index - 1];
    const older = anchors[index];
    const fraction = (newer - year) / (newer - older);
    let y = positions.get(newer) + fraction * (positions.get(older) - positions.get(newer));

    // Leave room for the marker above the join and the staircase below it.
    const route = lanes.find(entry => entry.start === year);
    for (const mark of route.inner) {
      const above = mark.y - 16;
      const below = mark.y + 36;
      if (above < y && y < below) y = y - above < below - y ? above : below;
    }
    positions.set(year, y);
  }
  return positions;
}

// Each branch departs from and returns to the spine with pixel-sized steps.
function branchPath(axis, inset, entry, positions) {
  const { lane, start, end } = entry;
  const top = positions.get(end);
  const bottom = positions.get(start);
  const edge = axis + Math.sign(lane - axis) * inset;
  const steps = Math.max(1, Math.round(Math.abs(lane - edge) / 8));
  const dx = (lane - edge) / steps;
  const dy = Math.min(5, (bottom - top) / (steps * 5));

  // Give simultaneous branches separate contacts on the same year marker.
  const sharedTop = entry.inner.some(other => other.end === end);
  const sharedBottom = entry.inner.some(other => other.start === start);
  let path = `M${axis} ${top} H${edge}`;
  for (let i = 1; i <= steps; i++) {
    const rise = sharedTop ? Math.max(0, i - 2) : i;
    path += ` V${top + rise * dy} h${dx}`;
  }
  for (let i = steps; i >= 1; i--) {
    const rise = sharedBottom ? Math.max(0, i - 2) : i;
    path += ` V${bottom - rise * dy} h${-dx}`;
  }
  return `${path} V${bottom} H${axis}`;
}

function drawBranches() {
  const bounds = graph.getBoundingClientRect();
  const split = getComputedStyle(timeline).display === "grid";
  const axis = split ? bounds.width / 2 : 4;
  const tickWidth = split ? 36 : 8;
  const tickHeight = split ? 18 : 8;
  const fork = historySection.querySelector(".fork").getBoundingClientRect();
  const lanes = entries.map(entry => {
    const mark = entry.marker.getBoundingClientRect();
    return {
      ...entry,
      lane: mark.left + mark.width / 2 - bounds.left,
      y: mark.top + mark.height / 2 - bounds.top,
    };
  });
  for (const entry of lanes) {
    const left = Math.min(axis, entry.lane);
    const right = Math.max(axis, entry.lane);
    entry.inner = lanes.filter(other => left < other.lane && other.lane < right);
  }

  const positions = yearPositions(bounds, lanes);
  for (const { year, group, box } of yearMarks) {
    group.setAttribute("transform", `translate(${axis} ${positions.get(year)})`);
    box.setAttribute("x", -tickWidth / 2);
    box.setAttribute("y", -tickHeight / 2);
    box.setAttribute("width", tickWidth);
    box.setAttribute("height", tickHeight);
  }

  const top = split ? fork.top + fork.height / 2 - bounds.top : positions.get(years[0]);
  const spine = `M${axis} ${top} V${bounds.height}`;
  graph.querySelector(".spine-edge").setAttribute("d", spine);
  graph.querySelector(".spine").setAttribute("d", spine);
  for (const entry of lanes) {
    entry.path.setAttribute("d", branchPath(axis, tickWidth / 2 - 2, entry, positions));
  }
}

const timelineObserver = new ResizeObserver(drawBranches);
timelineObserver.observe(historySection);
for (const { row } of entries) timelineObserver.observe(row);
document.fonts.ready.then(drawBranches);

const root = document.documentElement;
const theme = document.getElementById("theme");
const reduced = matchMedia("(prefers-reduced-motion: reduce)");

function updateThemeControl() {
  const night = root.classList.contains("night");
  theme.setAttribute("aria-pressed", String(night));
  theme.title = night ? "Switch to light mode" : "Switch to dark mode";
  document.querySelector('meta[name="theme-color"]').content = night
    ? root.dataset.dark
    : root.dataset.light;
}

updateThemeControl();

function toggleTheme() {
  const night = root.classList.toggle("night");
  updateThemeControl();
  try {
    localStorage.setItem("sharhad-theme-signal", night ? "dark" : "light");
  } catch {}
  document.dispatchEvent(new Event("themechange"));
}

theme.addEventListener("click", () => {
  if (!document.startViewTransition || reduced.matches) {
    toggleTheme();
    return;
  }
  document.startViewTransition(toggleTheme);
});

const navButton = document.querySelector('[aria-controls="nav"]');
if (navButton) {
  const header = navButton.closest("header");
  const nav = document.getElementById("nav");
  const mobile = matchMedia("(max-width: 700px)");
  const sections = Array.from(nav.querySelectorAll('a[href^="#"]'), (link) => ({
    link,
    section: document.querySelector(link.hash),
  }));
  let active;
  let lastY = window.scrollY;
  let pending = false;

  function updateHeader() {
    pending = false;
    const maxY = Math.max(0, root.scrollHeight - innerHeight);
    const y = Math.max(0, Math.min(scrollY, maxY));
    const marker = Math.max(96, innerHeight * 0.3);
    let current = sections.findLast(({ section }) => section.getBoundingClientRect().top <= marker);
    if (y > 0 && maxY - y < 64) {
      // Research and Contact can share the same scroll position on tall screens.
      const target = sections.find(({ link }) => link.hash === location.hash);
      current = target && target.section.getBoundingClientRect().top >= 0 ? target : sections.at(-1);
    }
    if (current !== active) {
      active?.link.removeAttribute("aria-current");
      current?.link.setAttribute("aria-current", "location");
      active = current;
    }

    header.classList.toggle("compact", y > 16);
    const canHide = mobile.matches && y > 80
      && !nav.classList.contains("open") && !header.querySelector(":focus-visible");
    // Ignore small touch movements and overscroll at the page boundaries.
    if (!canHide || Math.abs(y - lastY) >= 10) {
      header.classList.toggle("hidden", canHide && y > lastY);
      lastY = y;
    }
  }

  function scheduleUpdate() {
    if (pending) return;
    pending = true;
    requestAnimationFrame(updateHeader);
  }

  window.addEventListener("scroll", scheduleUpdate, { passive: true });
  window.addEventListener("hashchange", scheduleUpdate);
  window.addEventListener("resize", scheduleUpdate);
  new ResizeObserver(scheduleUpdate).observe(document.body);
  updateHeader();

  const openMenu = (open) => {
    navButton.setAttribute("aria-expanded", String(open));
    navButton.setAttribute("aria-label", open ? "Close navigation" : "Open navigation");
    nav.classList.toggle("open", open);
  };
  mobile.addEventListener("change", () => openMenu(false));
  navButton.addEventListener("click", () => openMenu(!nav.classList.contains("open")));
  document.addEventListener("click", (e) => {
    if (!navButton.contains(e.target)) openMenu(false);
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && nav.classList.contains("open")) {
      openMenu(false);
      navButton.focus();
    }
  });
  document.addEventListener("focusin", (e) => {
    if (header.contains(e.target)) header.classList.remove("hidden");
    if (!navButton.contains(e.target) && !nav.contains(e.target)) openMenu(false);
  });
}

// Connect the actual marker centers so wrapping and open entries can change row heights.
const branches = document.querySelector(".branches");
if (branches) {
  const rows = document.querySelectorAll(".timeline [data-entry]");
  function drawBranches() {
    const bounds = branches.getBoundingClientRect();
    const points = {};
    for (const row of rows) {
      const node = row.querySelector(".commit").getBoundingClientRect();
      points[row.dataset.entry] = {
        x: node.left + node.width / 2 - bounds.left,
        y: node.top + node.height / 2 - bounds.top,
      };
    }

    for (const path of branches.children) {
      const { from, to } = path.dataset;
      const end = points[to];
      const segments = from.split(" ").map((id) => {
        const start = points[id];
        if (start.x === end.x) return `M${start.x} ${start.y} V${end.y}`;

        const direction = Math.sign(end.y - start.y);
        // Separate the internship and university forks where they meet at Montrium.
        const inset = id === "montrium" && to === "microsoft" ? 14 : 0;
        const y = start.y + inset * direction;
        const bend = direction * Math.min(43, Math.abs(end.y - y) * 0.8, Math.max(24, Math.abs(end.x - start.x) * 1.5));
        return `M${start.x} ${start.y} V${y}
          C${start.x} ${y + bend * 0.58} ${end.x} ${y + bend * 0.42} ${end.x} ${y + bend}
          V${end.y}`;
      });
      path.setAttribute("d", segments.join(" "));
    }
  }

  const observer = new ResizeObserver(drawBranches);
  for (const row of rows) observer.observe(row);
  document.fonts.ready.then(drawBranches);
}

// A pulse travels through the three lobes as the strands turn around the center line.
const wave = document.querySelector(".contact-wave g");
if (wave) {
  const strands = Array.from({ length: 64 }, () => {
    const path = document.createElementNS(wave.namespaceURI, "path");
    wave.append(path);
    return path;
  });
  let visible = false;
  let frame, previous;
  let time = 0;

  function drawWave() {
    const left = Math.sin(time);
    const middle = Math.sin(time - (2 * Math.PI) / 3);
    const right = Math.sin(time - (4 * Math.PI) / 3);
    strands.forEach((path, i) => {
      const angle = (i / strands.length) * 2 * Math.PI + time / 3;
      const x = Math.cos(angle);
      const y = Math.sin(angle);
      const x1 = 173 + 45 * x + 10 * left;
      const x2 = 358 - 58 * x + 10 * middle;
      const x3 = 513 + 28 * x + 8 * right;
      const y1 = 180 + 18 * left + (83 + 15 * middle) * y;
      const y2 = 180 + 14 * middle - (144 + 14 * right) * y;
      const y3 = 180 + 16 * right + (78 + 13 * left) * y;
      path.setAttribute("d", `M0 180
        C90 180 ${x1 - 80} ${y1} ${x1} ${y1}
        S${x2 - 86} ${y2} ${x2} ${y2}
        S${x3 - 58} ${y3} ${x3} ${y3}
        S590 180 640 180`);
      path.setAttribute("opacity", 0.48 + 0.36 * x);
    });
  }

  function animateWave(now) {
    if (previous !== undefined) time += Math.min(now - previous, 80) / 1000;
    previous = now;
    drawWave();
    frame = requestAnimationFrame(animateWave);
  }

  function syncWave() {
    cancelAnimationFrame(frame);
    previous = undefined;
    if (visible && !document.hidden && !reduced.matches) frame = requestAnimationFrame(animateWave);
  }

  drawWave();
  reduced.addEventListener("change", syncWave);
  document.addEventListener("visibilitychange", syncWave);
  new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    syncWave();
  }).observe(wave.ownerSVGElement);
}

// Twisted filaments and sparks orbit a common 3D trefoil.
(() => {
  const shape = document.querySelector(".shape");
  const canvas = shape.querySelector("canvas");
  let visible = false;
  let lastTick = 0;
  let seconds = 0;
  let frame = 0;
  let draw;
  let fallback = false;

  function makeRenderer(gl) {
    const strands = `#version 300 es
    precision highp float;
    layout(location=0) in vec4 path;
    layout(location=1) in vec4 material;
    layout(location=2) in vec3 drift;
    uniform float tick;
    uniform float scale;
    uniform bool particles;
    out vec2 power;
    out float lateral;

    mat2 rot(float a) {
      float c=cos(a), s=sin(a);
      return mat2(c,s,-s,c);
    }
    // Camera coordinates of a strand at arc parameter t, inside a twisted elliptical tube.
    vec3 positionAt(float t, float a, float r) {
      float k=sin(tick*.56);
      float phi=3.*t;
      float radius=2.4+.75*sin(phi)+.14*sin(2.*t+.74*tick);
      float slope=2.25*cos(phi)+.28*cos(2.*t+.74*tick);
      vec2 axis=vec2(cos(2.*t),sin(2.*t));
      vec3 center=vec3(radius*axis,1.4*cos(phi)+.18*sin(tick*.9+2.*t));
      vec3 tangent=normalize(vec3(slope*axis+2.*radius*vec2(-axis.y,axis.x),
                                   -4.2*sin(phi)+.36*cos(tick*.9+2.*t)));
      vec3 across=normalize(vec3(tangent.y,-tangent.x,0.));
      vec3 up=cross(across,tangent);
      float u=a+t+.24*sin(phi+.4)+.351*cos(2.*t+a)+.41*tick;
      float roll=-t+2.014758+.1014*sin(5.*t-.7)+.06*cos(phi)+.42*sin(2.*t-.77*tick);
      vec2 crossSection=rot(roll)*vec2(cos(u)*(1.+.078*sin(4.*u-phi)),
                    .4*sin(u)+.0858*sin(2.*u+t));
      vec3 p=center+.8454*r*(crossSection.x*across+crossSection.y*up)+drift;
      p=mat3(-.615710,.728148,.301168,-.440537,-.634987,.634601,.653321,.258055,.711744)*p;
      p.xz=rot(.29*sin(.44*tick))*p.xz;
      p.yz=rot(.17*sin(.67*tick))*p.yz;
      p.xy*=13./(13.-p.z);
      p+=vec3(.092054,.159351,.137213);
      p.xy=rot(.35*k+.085*sin(.8*tick))*p.xy;
      return p*.242;
    }
    void main(){
      float t=path.x+tick*material.z;
      float a=path.y;
      float phase=material.x;
      float r=path.z+material.w*(.32*sin(5.*t+phase)+.2*cos(8.*t+phase));
      vec3 p=positionAt(t,a,r);
      float defocus=abs(p.z-.4);
      float size=1.+.63*defocus+1.62*defocus*defocus;
      float d=sin(3.*t+a*2.-tick*1.75)+1.;
      float hot=cos(4.*t-a*3.+.6+tick*.95)+1.;
      float fold=1.+sin(5.*phase+2.*t-tick);
      float flare=cos(6.*phase+t*9.-tick*2.);
      float lum=path.w*(.24+.55*d*d+.80*hot)*exp(2.04*p.z);
      lum*=(.18+.30*fold*fold)*(1.+1.2*pow(abs(flare),20.));
      float pearl=max(pow(max(0.,.5+.5*sin(4.*t+2.*a+.7*cos(t)-tick*1.29)),12.),
                      .7*pow(max(0.,.5+.5*cos(3.*t-a+phase*.1+tick*.8)),7.));
      pearl=clamp(pearl*(.92+.46*p.z),0.,1.);
      lateral=0.;
      if(particles){
        float point=max(2.,(size+material.y)*scale*4.1);
        gl_PointSize=point;
        lum*=1.6*pow(scale*4./point,2.)*(.8+.2*cos(phase*11.+tick*2.3));
      } else {
        vec2 tangent=normalize(positionAt(t+.001,a,r).xy-p.xy);
        lateral=(gl_VertexID%2==0)?-1.:1.;
        float width=max(1.15,size*scale*1.5);
        p.xy+=vec2(tangent.y,-tangent.x)*lateral*width/(scale*800.);
        lum*=scale*1.6/width;
      }
      power=vec2(lum,lum*pearl);
      gl_Position=vec4(p.x,-p.y,0.,1.);
    }`;

    const fiberLight = `#version 300 es
    precision highp float;
    in vec2 power;
    in float lateral;
    uniform bool particles;
    uniform bool light;
    out vec4 color;
    void main(){
      float falloff;
      if(particles) {
        vec2 q=gl_PointCoord-.5;
        falloff=exp(-24.*dot(q,q));
      } else {
        falloff=exp(-4.*lateral*lateral);
      }
      float intensity=power.x*falloff;
      float accent=power.y*falloff;
      vec3 pigment=light
        ? vec3(.037,1.1,2.74)*intensity+vec3(.66,.19,.3)*accent
        : vec3(1.,.17,.029)*intensity+vec3(0.,.82,.66)*accent;
      color=vec4(1.-exp(-pigment),1.);
    }`;

    const screen = `#version 300 es
    out vec2 uv;
    void main(){
      uv=vec2(float((gl_VertexID<<1)&2),float(gl_VertexID&2));
      gl_Position=vec4(2.*uv-1.,0.,1.);
    }`;
    const finish = `#version 300 es
    precision highp float;
    in vec2 uv;
    uniform sampler2D field;
    uniform bool light;
    out vec4 color;
    void main(){
      vec3 core=textureLod(field,uv,0.).rgb;
      vec3 haze=.48*textureLod(field,uv,2.6).rgb+
                .41*textureLod(field,uv,4.4).rgb+
                .35*textureLod(field,uv,6.1).rgb;
      haze*=light?vec3(.09,.61,.75):vec3(.96,.5,.34);
      vec2 dist=min(uv,1.-uv);
      float edge=smoothstep(.006,.067,min(dist.x,dist.y));
      vec3 ink=(1.-(1.-core)*exp(-haze))*edge;
      color=vec4(light?1.-ink:ink,1.);
    }`;
    function program(vs, fs) {
      const handle = gl.createProgram();
      for (const [type, code] of [
        [gl.VERTEX_SHADER, vs],
        [gl.FRAGMENT_SHADER, fs],
      ]) {
        const shader = gl.createShader(type);
        gl.shaderSource(shader, code);
        gl.compileShader(shader);
        if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(shader));
        gl.attachShader(handle, shader);
        gl.deleteShader(shader);
      }
      gl.linkProgram(handle);
      if (!gl.getProgramParameter(handle, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(handle));
      return handle;
    }
    const object = program(strands, fiberLight);
    const post = program(screen, finish);
    const timeLoc = gl.getUniformLocation(object, "tick");
    const scaleLoc = gl.getUniformLocation(object, "scale");
    const pointLoc = gl.getUniformLocation(object, "particles");
    const inkLoc = gl.getUniformLocation(object, "light");
    const finishLoc = gl.getUniformLocation(post, "light");
    const field = gl.createTexture();
    const framebuffer = gl.createFramebuffer();
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);

    // Generate the buffers only once. Vertex shaders advance each strand and spark.
    let seed = 4003;
    function random() {
      seed = (Math.imul(seed, 1664525) + 1013904223) | 0;
      return (seed >>> 0) / 4294967296;
    }
    const tau = Math.PI * 2;
    const normal = () => Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(tau * random());
    const segments = 356;
    const count = 178;
    const sparks = 70000;
    const stripLength = 2 * (segments + 3);
    const curves = count * stripLength;
    const data = new Float32Array(11 * (curves + sparks));
    let cursor = 0;
    function vertex(t, a, r, light, phase, size, speed, wobble, x = 0, y = 0, z = 0) {
      data[cursor++] = t;
      data[cursor++] = a;
      data[cursor++] = r;
      data[cursor++] = light;
      data[cursor++] = phase;
      data[cursor++] = size;
      data[cursor++] = speed;
      data[cursor++] = wobble;
      data[cursor++] = x;
      data[cursor++] = y;
      data[cursor++] = z;
    }
    for (let i = 0; i < count; i++) {
      const a = i * 2.399963;
      const phase = tau * random();
      const spread = i < 110 ? 0.021 : i < 156 ? 0.09 : 0.18;
      const r = 1 + normal() * spread;
      const weight = (i < 110 ? 0.19 : i < 156 ? 0.115 : 0.052) * Math.exp(-0.55 + 0.82 * normal());
      for (let j = -1; j <= segments + 1; j++) {
        const t = tau * Math.min(1, Math.max(0, j / segments));
        const light = j < 0 || j > segments ? 0 : weight;
        vertex(t, a, r, light, phase, 0, 0, spread);
        vertex(t, a, r, light, phase, 0, 0, spread);
      }
    }
    for (let i = 0; i < sparks; i++) {
      const layer = random();
      const star = layer > 0.94;
      const scatter = star ? 0.18 : layer > 0.82 ? 0.045 : 0.01;
      const phase = random() * tau;
      const a = random() * tau;
      const r = 1 + normal() * (star ? 0.42 : layer > 0.82 ? 0.18 : 0.047);
      const size = star ? 0.45 + random() * 2.7 : random() * 0.74;
      const weight = (star ? 3.6 : 0.33) * Math.min(12, Math.exp(normal() * 1.12 - 0.5));
      vertex(
        random() * tau,
        a,
        r,
        weight,
        phase,
        size,
        0.08 + 0.18 * random(),
        0.05,
        normal() * scatter,
        normal() * scatter,
        normal() * scatter,
      );
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
    for (let i = 0; i < 3; i++) {
      gl.enableVertexAttribArray(i);
      gl.vertexAttribPointer(i, i === 2 ? 3 : 4, gl.FLOAT, false, 44, i * 16);
    }
    gl.bindTexture(gl.TEXTURE_2D, field);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, field, 0);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_COLOR);
    let side = 0;
    let resize = true;
    new ResizeObserver(() => {
      resize = true;
      if (reduced.matches && visible) paint();
    }).observe(shape);
    return function render(t) {
      const light = !root.classList.contains("night");
      if (resize) {
        const next = Math.max(
          384,
          Math.min(
            1400,
            Math.round(shape.getBoundingClientRect().width * Math.max(1.85, devicePixelRatio)),
          ),
        );
        if (side !== next) {
          side = next;
          canvas.width = canvas.height = side;
          gl.bindTexture(gl.TEXTURE_2D, field);
          gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, side, side, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
          gl.viewport(0, 0, side, side);
        }
        resize = false;
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
      gl.clear(gl.COLOR_BUFFER_BIT);
      gl.enable(gl.BLEND);
      gl.useProgram(object);
      gl.bindVertexArray(vao);
      gl.uniform1f(timeLoc, t);
      gl.uniform1f(scaleLoc, side / 1600);
      gl.uniform1i(inkLoc, light);
      gl.uniform1i(pointLoc, 0);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, curves);
      gl.uniform1i(pointLoc, 1);
      gl.drawArrays(gl.POINTS, curves, sparks);
      gl.disable(gl.BLEND);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.bindVertexArray(null);
      gl.bindTexture(gl.TEXTURE_2D, field);
      gl.generateMipmap(gl.TEXTURE_2D);
      gl.useProgram(post);
      gl.uniform1i(finishLoc, light);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    };
  }

  function useFallback() {
    fallback = true;
    cancelAnimationFrame(frame);
    shape.classList.remove("running");
    shape.classList.add("fallback");
    draw = null;
  }
  function paint() {
    if (!draw) return;
    draw(seconds);
    if (!shape.classList.contains("running")) shape.classList.add("running");
  }
  function tick(now) {
    if (reduced.matches || !visible || document.hidden || fallback) return;
    if (!lastTick || now - lastTick >= 1000 / 48 - 1) {
      if (lastTick) seconds += Math.min(0.08, (now - lastTick) / 1000);
      lastTick = now;
      paint();
    }
    frame = requestAnimationFrame(tick);
  }
  function sync() {
    cancelAnimationFrame(frame);
    lastTick = 0;
    if (!visible || document.hidden) return;
    if (!draw && !reduced.matches && !fallback) {
      try {
        const gl = canvas.getContext("webgl2", {
          alpha: false,
          antialias: false,
          depth: false,
          powerPreference: "low-power",
        });
        if (!gl) return useFallback();
        draw = makeRenderer(gl);
      } catch (error) {
        console.warn("Using the lightweight animation.", error);
        return useFallback();
      }
    }
    paint();
    if (!reduced.matches && !fallback) frame = requestAnimationFrame(tick);
  }
  canvas.addEventListener("webglcontextlost", (e) => {
    e.preventDefault();
    useFallback();
  });
  reduced.addEventListener("change", sync);
  document.addEventListener("visibilitychange", sync);
  document.addEventListener("themechange", paint);
  new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    sync();
  }).observe(shape);
  sync();
})();

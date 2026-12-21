"use strict";
// The two plateaux share one height field. A short shoulder gives the die a
// crisp rim. Its longer outer profile returns smoothly to the untouched sheet.
function membrane(canvas, panels, still) {
  const gl = canvas.getContext("webgl2", {
    alpha: true,
    antialias: false,
    premultipliedAlpha: false,
    preserveDrawingBuffer: true,
    powerPreference: "low-power",
  });
  if (!gl) return () => {};
  const p = gl.createProgram();
  function shader(type, source) {
    const s = gl.createShader(type);
    gl.shaderSource(s, "#version 300 es\n" + source);
    gl.compileShader(s);
    gl.attachShader(p, s);
    gl.deleteShader(s);
  }
  shader(
    gl.VERTEX_SHADER,
    `void main(){
    gl_Position=vec4(gl_VertexID==1?3.:-1.,gl_VertexID==2?3.:-1.,0.,1.);
  }`,
  );
  shader(
    gl.FRAGMENT_SHADER,
    `precision highp float;
  uniform vec4 a,b;
  uniform vec2 size,press;
  uniform float radius,joinLevel,night;
  uniform vec3 touchAt;
  out vec4 pixel;
  float distanceToDie(vec2 point,vec4 rect){
    vec2 d=abs(point-rect.xy)-rect.zw+radius;
    return length(max(d,0.))+min(max(d.x,d.y),0.)-radius;
  }
  float sheet(vec2 q){
    float d1=distanceToDie(q,a)+press.x,d2=distanceToDie(q,b)+press.y;
    float blend=3.+joinLevel*radius*2.15;
    float f=max(blend-abs(d1-d2),0.);
    float d=min(d1,d2)-.25*f*f/blend;
    float slope=max(0.,d+1.25);
    float h=5.5*exp(-slope*.172)*(1.-smoothstep(0.,27.,slope));
    float l=length(q-touchAt.xy);
    return h*(1.-.30*mix(press.x,press.y,step(d2,d1))) - touchAt.z*3.1*exp(-l*l*.00094);
  }
  void main(){
    vec2 q=vec2(gl_FragCoord.x,size.y-gl_FragCoord.y)/size.x;
    float h=sheet(q);
    vec2 slope=vec2(sheet(q+vec2(.65,0))-sheet(q-vec2(.65,0)),
                    sheet(q+vec2(0,.65))-sheet(q-vec2(0,.65)))/1.3;
    float light=dot(slope,vec2(.54,.84));
    float occlusion=max(0.,sheet(q-vec2(5.,8.))-h);
    // Do not clip the negative slope into a dark, vertical side wall.
    // The soft shadow decays outward from a narrow highlight.
    float falloff=max(0.,sheet(q-vec2(8.,13.))-h);
    float intensity=max(0.,light)*1.25+min(0.,light)*.158
                    -.009*occlusion-.006*falloff;
    vec3 color=intensity>0.?mix(vec3(1.),vec3(.48,.59,.72),night):mix(vec3(.11,.14,.18),vec3(.01,.03,.05),night);
    float power=intensity>0.?mix(1.,.36,night):mix(1.,2.8,night);
    pixel=vec4(color,power*abs(intensity));
  }`,
  );
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) return () => {};
  gl.useProgram(p);
  const u = Object.fromEntries(
    ["size", "a", "b", "radius", "press", "joinLevel", "touchAt", "night"].map((k) => [
      k,
      gl.getUniformLocation(p, k),
    ]),
  );
  const root = canvas.parentElement;
  let frame = 0,
    transition = -Infinity,
    down = -1,
    pressure = [0, 0],
    x = 0,
    y = 0;
  function paint(now) {
    frame = 0;
    for (let i = 0; i < 2; i++) pressure[i] += (Number(i === down) - pressure[i]) * (still() ? 1 : 0.24);
    const t = Math.min(1, (now - transition) / 560);
    gl.uniform1f(u.joinLevel, still() ? 0 : Math.sin(Math.PI * t) ** 2);
    gl.uniform1f(u.night, document.documentElement.dataset.theme === "dark" ? 1 : 0);
    gl.uniform2fv(u.press, pressure);
    gl.uniform3f(u.touchAt, x, y, Math.max(...pressure));
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    if ((t < 1 && !still()) || pressure.some((v, i) => Math.abs(v - Number(i === down)) > 0.003)) schedule();
  }
  function schedule() {
    if (!frame) frame = requestAnimationFrame(paint);
  }
  function size() {
    const box = canvas.getBoundingClientRect();
    const scale = Math.min(
      devicePixelRatio || 1,
      2,
      Math.sqrt(3000000 / Math.max(1, box.width * box.height)),
    );
    canvas.width = Math.round(box.width * scale);
    canvas.height = Math.round(box.height * scale);
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.uniform2f(u.size, scale, canvas.height);
    gl.uniform1f(u.radius, parseFloat(getComputedStyle(panels[0]).borderRadius));
    panels.forEach((el, i) => {
      const r = el.getBoundingClientRect();
      gl.uniform4f(
        i ? u.b : u.a,
        r.x - box.x + r.width / 2,
        r.y - box.y + r.height / 2,
        r.width / 2,
        r.height / 2,
      );
    });
    schedule();
  }
  const ro = new ResizeObserver(size);
  panels.forEach((el, i) => {
    ro.observe(el);
    el.addEventListener("pointerdown", (e) => {
      const r = canvas.getBoundingClientRect();
      x = e.clientX - r.left;
      y = e.clientY - r.top;
      down = i;
      schedule();
    });
  });
  for (const event of ["pointerup", "pointercancel", "blur"])
    window.addEventListener(event, () => {
      down = -1;
      schedule();
    });
  canvas.addEventListener("webglcontextlost", () => {
    root.classList.remove("sculpted");
    ro.disconnect();
  });
  root.classList.add("sculpted");
  size();
  return () => {
    transition = performance.now();
    schedule();
  };
}

// Radial optical profile. A view ray enters a convex cap in air at normal
// angle alpha, then travels through the glass to the plot plane. The rim
// rolls over faster than the interior. All coordinates in units of radius.
function refractedRadius(r, index = 1.51) {
  const slope = 0.57 * r + (0.48 * r ** 7) / Math.sqrt(Math.max(0.0001, 1 - r * r));
  const alpha = Math.atan(slope);
  const theta = alpha - Math.asin(Math.sin(alpha) / index);
  const thickness = 0.185 + 0.285 * (1 - r * r) + 0.105 * Math.sqrt(Math.max(0, 1 - r ** 8));
  return Math.max(0, r - Math.tan(theta) * thickness);
}

// Only sample a small patch of the actual chart. Precompute ray and lighting
// maps for a single diameter, then reuse them as the selected observation moves.
function glassLoupe() {
  const patch = document.createElement("canvas");
  const ctx = patch.getContext("2d");
  let radius = 0,
    map,
    light,
    alpha,
    out;
  function prepare(R) {
    radius = R;
    const w = 2 * R;
    map = new Float32Array(w * w * 2);
    light = new Float32Array(w * w);
    alpha = new Uint8ClampedArray(w * w);
    patch.width = patch.height = w;
    out = ctx.createImageData(w, w);
    const gauss = (z) => Math.exp(-z * z);
    for (let y = 0; y < w; y++)
      for (let x = 0; x < w; x++) {
        const i = y * w + x,
          dx = (x + 0.5) / R - 1,
          dy = (y + 0.5) / R - 1,
          r = Math.hypot(dx, dy);
        if (r >= 1) continue;
        const scale = refractedRadius(r) / r;
        map[2 * i] = R * (dx * scale + 1) - 0.5;
        map[2 * i + 1] = R * (dy * scale + 1) - 0.5;
        const facing = -(0.55 * dx + 0.835 * dy) / r;
        light[i] =
          0.02 +
          0.225 * gauss((r - 0.76) / 0.185) * facing +
          0.98 * gauss((r - 0.91) / 0.057) * gauss((facing - 0.98) / 0.14) +
          0.91 * gauss((r - 0.952) / 0.032) * gauss((facing + 0.98) / 0.26) -
          0.55 * gauss((r - 0.976) / 0.02) +
          0.62 * gauss((r - 0.995) / 0.009) +
          0.35 * gauss((r - 0.863) / 0.015) * facing;
        alpha[i] = Math.min(1, (1 - r) * R) * 255;
      }
  }
  return (g, source, x, y, r, s) => {
    const R = Math.max(2, Math.round(r * s)),
      w = R * 2;
    if (radius !== R) prepare(R);
    const ix = Math.round(x * s) - R,
      iy = Math.round(y * s) - R;
    const bg = source.getImageData(ix, iy, w, w).data,
      dst = out.data;
    for (let i = 0; i < w * w; i++) {
      if (!alpha[i]) continue;
      const a = map[2 * i],
        b = map[2 * i + 1],
        u = a | 0,
        v = b | 0;
      const j = (v * w + u) * 4,
        fx = a - u,
        fy = b - v;
      const f = light[i];
      for (let k = 0; k < 3; k++) {
        const offset = j + k;
        const row = offset + w * 4;
        const c =
          (bg[offset] * (1 - fx) + bg[offset + 4] * fx) * (1 - fy) +
          (bg[row] * (1 - fx) + bg[row + 4] * fx) * fy;
        dst[i * 4 + k] = c + (f > 0 ? 255 - c : c) * f;
      }
      dst[i * 4 + 3] = alpha[i];
    }
    ctx.putImageData(out, 0, 0);
    g.save();
    g.shadowColor = "rgba(22,31,40,.26)";
    g.shadowBlur = r * s * 0.35;
    g.shadowOffsetY = r * s * 0.21;
    g.shadowOffsetX = r * s * 0.06;
    g.drawImage(patch, ix / s, iy / s, w / s, w / s);
    g.restore();
  };
}

// A completion in the log can be superseded by a reopened check.
// Count current statuses. Recent events only determine display order.
function planSummary(plan) {
  const tasks = plan?.tasks || [];
  const passed = tasks.filter((x) => x.status === "passed");
  const remaining = tasks.filter((x) => x.status !== "passed");
  const pending = new Map(),
    groups = new Map();
  for (const x of tasks) {
    if (!groups.has(x.area)) groups.set(x.area, []);
    groups.get(x.area).push(x);
    if (x.status === "passed") continue;
    if (!pending.has(x.area)) pending.set(x.area, []);
    pending.get(x.area).push(x);
  }
  const doneByID = new Map(passed.map((x) => [x.id, x]));
  const recent = [
    ...new Set(
      (plan?.recent || [])
        .filter((x) => x.outcome === "passed" && doneByID.has(x.id))
        .map((x) => doneByID.get(x.id)),
    ),
  ];
  const areas = [...groups].sort(([a], [b]) => Number(pending.has(b)) - Number(pending.has(a)));
  const byCount = [...pending].sort((a, b) => b[1].length - a[1].length);
  return { tasks, passed, remaining, recent, areas, byCount };
}

function curveModel(points, metric) {
  const groups = new Map();
  for (const [x, key, y, stage] of points) {
    if (key !== metric || !Number.isFinite(x) || !Number.isFinite(y)) continue;
    if (!groups.has(stage)) groups.set(stage, new Map());
    groups.get(stage).set(x, y);
  }
  if (!groups.size) return null;
  const names = [...groups.keys()];
  const main = names.find((s) => /^valid(ation)?$/i.test(s)) ?? names.at(-1);
  const other = names.find((s) => s !== main && /^train(ing)?$/i.test(s)) ?? names.find((s) => s !== main);
  const series = (other === undefined ? [main] : [other, main]).map((stage) => ({
    stage,
    values: [...groups.get(stage)].sort((a, b) => a[0] - b[0]),
  }));
  const high = /^(accuracy|auc|f1|ndcg10)$/i.test(metric);
  const known = high || /^(log_loss|loss|rmse|mse|mae|brier)$/i.test(metric);
  const values = series.at(-1).values;
  const best = known ? values.reduce((a, b) => ((high ? b[1] > a[1] : b[1] < a[1]) ? b : a)) : null;
  return { series, main, values, best, last: values.at(-1), metric };
}

// Render chart ink first, then sample it through the moving glass. Every
// printed value comes from a data row, including during pointer movement.
function chartLens(canvas, model, number, still, initialStep, onStep, keepPinned = false) {
  const g = canvas.getContext("2d");
  const layer = document.createElement("canvas");
  const c = layer.getContext("2d", { willReadFrequently: true });
  const lens = glassLoupe(),
    points = model.values;
  let minX = Infinity,
    maxX = -Infinity,
    lo = Infinity,
    hi = -Infinity;
  for (const [x, y] of model.series.flatMap((s) => s.values)) {
    minX = Math.min(minX, x);
    maxX = Math.max(maxX, x);
    lo = Math.min(lo, y);
    hi = Math.max(hi, y);
  }
  const pad = (hi - lo || Math.abs(hi) || 1) * 0.1;
  lo -= pad;
  hi += pad;
  let frame = 0,
    start = performance.now(),
    w,
    h,
    s,
    left,
    right,
    top,
    bottom,
    r,
    font,
    palette;
  const X = (x) => left + (right - left) * (maxX === minX ? 0.5 : (x - minX) / (maxX - minX));
  const Y = (y) => bottom - ((y - lo) / (hi - lo)) * (bottom - top);
  let index = points.findIndex((p) => p[0] === initialStep);
  let pinned = keepPinned && index >= 0;
  if (index < 0) index = points.indexOf(model.best || model.last);
  let shown = index;
  const active = () => canvas.isConnected && w > 0 && h > 0;
  function schedule() {
    if (!frame) frame = requestAnimationFrame(draw);
  }
  function set(i) {
    index = Math.max(0, Math.min(points.length - 1, i));
    const [x, y] = points[index];
    canvas.setAttribute("aria-valuenow", index + 1);
    canvas.setAttribute("aria-valuetext", t("Step ", "Шаг ") + x + ", " + number(y));
    onStep(x, pinned);
    schedule();
  }
  // Click to pin an observation so the pointer can move to Compare.
  function pointer(e) {
    if (e.type === "pointermove" && pinned && !e.buttons) return;
    if (e.pointerType === "touch" && e.type === "pointermove" && !e.buttons) return;
    const rect = canvas.getBoundingClientRect();
    const x = ((e.clientX - rect.left) * w) / rect.width;
    let a = 0,
      b = points.length - 1;
    while (a < b) {
      const k = (a + b) >> 1;
      if (x > (X(points[k][0]) + X(points[k + 1][0])) / 2) a = k + 1;
      else b = k;
    }
    set(a);
  }
  canvas.setAttribute("aria-valuemax", points.length);
  canvas.onpointermove = pointer;
  canvas.onpointerdown = (e) => {
    pinned = true;
    canvas.setPointerCapture(e.pointerId);
    pointer(e);
  };
  canvas.onkeydown = (e) => {
    const v = {
      ArrowRight: index + 1,
      ArrowUp: index + 1,
      ArrowLeft: index - 1,
      ArrowDown: index - 1,
      Home: 0,
      End: points.length - 1,
      Escape: points.indexOf(model.best || model.last),
    }[e.key];
    if (v !== undefined) {
      e.preventDefault();
      pinned = e.key !== "Escape";
      set(v);
    }
  };
  function resize() {
    w = canvas.clientWidth;
    h = canvas.clientHeight;
    if (!w || !h) return;
    s = Math.min(devicePixelRatio || 1, 2);
    font = Math.min(22, Math.max(11, w * 0.024));
    r = Math.min(w * 0.069, h * 0.196, 62);
    left = font * 3.9;
    right = w - Math.max(r + 3, font * 1.6);
    top = Math.max(font * 1.35, r * 0.95);
    bottom = h - 2.25 * font;
    const style = getComputedStyle(document.documentElement);
    palette = ["--skin", "--ink", "--accent"].map((k) => style.getPropertyValue(k).trim());
    layer.width = canvas.width = Math.round(w * s);
    layer.height = canvas.height = Math.round(h * s);
    for (const context of [g, c]) {
      context.scale(s, s);
      context.font = font + 'px "Helvetica Neue", Arial, sans-serif';
      context.textBaseline = "middle";
    }
    set(index);
  }
  function strokeLine(x, y, a, b) {
    c.beginPath();
    c.moveTo(x, y);
    c.lineTo(a, b);
    c.stroke();
  }
  function draw(now) {
    frame = 0;
    if (!active()) return;
    const [skin, ink, accent] = palette;
    const t0 = still() ? 1 : Math.min(1, Math.max(0, (now - start) / 650));
    const progress = 1 - (1 - t0) ** 3;
    c.fillStyle = skin;
    c.fillRect(0, 0, w, h);
    c.fillStyle = ink;
    c.strokeStyle = ink + "67";
    c.lineWidth = 0.85;
    c.setLineDash([1, 4]);
    c.textAlign = "right";
    for (let i = 0; i < 5; i++) {
      const v = lo + (i * (hi - lo)) / 4,
        y = Y(v);
      const label = Math.abs(v) >= 100 ? v.toPrecision(3) : number(v, 3);
      c.fillText(label, left - font * 0.78, y, left - font);
      strokeLine(left, y, right, y);
    }
    c.textAlign = "center";
    const ticks = Math.min(w < 430 ? 4 : 5, Math.max(1, Math.floor(maxX - minX) + 1));
    for (let i = 0; i < ticks; i++) {
      const v =
        i === 0 ? minX : i === ticks - 1 ? maxX : Math.floor(minX + (i * (maxX - minX)) / (ticks - 1));
      const x = X(v);
      c.fillText(String(v), x, bottom + 1.4 * font, Math.max(20, (right - left) / ticks));
      strokeLine(x, top, x, bottom);
    }
    c.save();
    c.beginPath();
    c.rect(0, 0, left + progress * (right - left) + 2, h);
    c.clip();
    c.setLineDash([]);
    model.series.forEach((line, i) => {
      const isMain = i === model.series.length - 1;
      c.strokeStyle = isMain ? accent : ink;
      c.lineWidth = (isMain ? 2.45 : 1.55) * Math.max(0.7, font / 22);
      c.lineJoin = "round";
      c.beginPath();
      for (const [step, value] of line.values) c.lineTo(X(step), Y(value));
      if (line.values.length === 1) {
        const p = line.values[0];
        c.arc(X(p[0]), Y(p[1]), 2, 0, Math.PI * 2);
      }
      c.stroke();
    });
    c.restore();
    shown += still() ? index - shown : (index - shown) * 0.38;
    if (Math.abs(index - shown) < 0.02) shown = index;
    const loc = points[Math.round(shown)],
      x = X(loc[0]),
      y = Y(loc[1]);
    const visible = progress > 0.94;
    if (visible) {
      c.setLineDash([4, 4]);
      c.strokeStyle = ink + "9f";
      c.lineWidth = 1.2;
      strokeLine(x, bottom, x, Math.max(0, y - r));
    }
    g.drawImage(layer, 0, 0, w, h);
    if (visible) {
      g.save();
      g.globalAlpha = Math.min(1, (progress - 0.94) / 0.056);
      lens(g, c, x, y, r, s);
      g.fillStyle = accent;
      g.beginPath();
      g.arc(x, y, Math.max(3, r * 0.126), 0, Math.PI * 2);
      g.fill();
      g.strokeStyle = "#fff";
      g.lineWidth = 1.5;
      g.stroke();
      const label = number(loc[1]) + " · " + t("step ", "шаг ") + loc[0];
      g.font = "550 " + font + 'px "Helvetica Neue", Arial, sans-serif';
      const half = g.measureText(label).width / 2 + 4;
      g.textAlign = "center";
      g.fillStyle = ink;
      const lx = Math.max(half, Math.min(w - half, x));
      const ly = y - r - 1.25 * font < font ? y + r + 1.25 * font : y - r - 1.25 * font;
      g.strokeStyle = skin;
      g.lineWidth = 4;
      g.lineJoin = "round";
      g.strokeText(label, lx, ly);
      g.fillText(label, lx, ly);
      g.restore();
    }
    if (shown !== index || t0 < 1) schedule();
  }
  const observer = new ResizeObserver(resize);
  observer.observe(canvas);
  resize();
  return {
    resize,
    stop() {
      observer.disconnect();
      cancelAnimationFrame(frame);
    },
  };
}

// Supersampled rounded glass. Map an orthographic ray through the bevel to
// a ruled substrate. The lettering is printed on the top face and stays sharp.
function castGlass(canvas, width, height, night) {
  const scale = Math.min(2, window.devicePixelRatio || 1);
  const W = Math.round(width * scale),
    H = Math.round(height * scale);
  if (!W || !H || canvas.dataset.cast === [W, H, night].join()) return;
  canvas.dataset.cast = [W, H, night].join();
  canvas.width = W;
  canvas.height = H;
  const g = canvas.getContext("2d");
  const image = g.createImageData(W, H),
    a = image.data;
  const R = H / 2,
    L = Math.max(0, W / 2 - R);
  const exp = (x) => Math.exp(-x * x);
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++) {
      const dx = x + 0.5 - W / 2,
        dy = y + 0.5 - R;
      const nx = dx - Math.min(L, Math.max(-L, dx)),
        ny = dy;
      const length = Math.max(0.001, Math.hypot(nx, ny)),
        r = length / R;
      if (r > 1) continue;
      const i = 4 * (y * W + x);
      const bend = (r - refractedRadius(r)) * R;
      const u = (dx - (nx * bend) / length) / W,
        v = (dy - (ny * bend) / length) / R;
      const incidence = -(nx * 0.46 + ny * 0.89) / length;
      const glint = exp((r - 0.913) / 0.056),
        hair = exp((r - 0.989) / 0.022);
      const sweep = exp((u + 0.3 + v * 0.08) / 0.095) + 0.8 * exp((u - 0.35 + v * 0.1) / 0.06);
      const reflection = (0.52 + 0.48 * Math.cos((5 * u + 1.6 * v) * Math.PI)) * exp((r - 0.76) / 0.19);
      const fresnel = 0.041 + 0.959 * Math.pow(1 - Math.sqrt(Math.max(0, 1 - r * r)), 5);
      const l =
        0.12 * v +
        0.14 * sweep * glint +
        0.31 * glint * (0.48 + Math.abs(incidence)) +
        0.18 * reflection -
        0.33 * exp((r - 0.79) / 0.12) * incidence -
        0.42 * hair +
        0.42 * fresnel;
      const base = night ? [57, 77, 97] : [225, 232, 238];
      for (let k = 0; k < 3; k++)
        a[i + k] = base[k] + (l < 0 ? base[k] * (night ? 1 : 0.74) : night ? 162 : 97) * l;
      a[i + 3] = Math.min(1, R - length) * 255;
    }
  g.putImageData(image, 0, 0);
}

// A circular histogram. One blade per check. The inner arc uses the exact
// share passed, independent of the order or the number of attempts.
function dialData(plan) {
  const rows = plan?.tasks || [];
  const high = rows.reduce((v, r) => Math.max(v, Number(r.attempts) || 0), 1);
  return {
    fraction: rows.length ? rows.filter((row) => row.status === "passed").length / rows.length : 0,
    lengths: rows.map((row) => Math.log1p(Math.max(0, Number(row.attempts) || 0)) / Math.log1p(high)),
  };
}

function checkDial(canvas, plan, choose, quiet) {
  const g = canvas.getContext("2d", { willReadFrequently: true });
  const lens = glassLoupe();
  const { fraction, lengths } = dialData(plan);
  const n = lengths.length,
    tau = 2 * Math.PI,
    origin = -Math.PI / 2;
  const clock = performance.now();
  let selected = Math.max(
    0,
    plan.tasks.findIndex((q) => q.id === plan.focus),
  );
  let frame = 0,
    width = 0,
    night = false;
  let initialized = false;
  let angleNow = origin + ((selected + 0.5) * tau) / n;
  const unit = Math.min(0.09, (tau / n) * 0.66);
  const arc = (radius, from, to, thickness, color, offset = 0) => {
    g.beginPath();
    g.arc(offset * 0.58, offset, radius, from, to);
    g.strokeStyle = color;
    g.lineWidth = thickness;
    g.stroke();
  };
  function draw(now) {
    frame = 0;
    if (!canvas.isConnected || !width) return;
    const time = quiet() ? 1 : Math.min(1, Math.max(0, (now - clock) / 840));
    const progress = 1 - (1 - time) ** 3;
    const base = night ? "#202d3b" : "#e7ebef";
    const ink = night ? "#bed2e8" : "#43627e";
    const dark = night ? "#090e15" : "#8996a6";
    const shell = night ? "#354354" : "#f5f7fa";
    g.setTransform(width / 480, 0, 0, width / 480, width / 2, width / 2);
    g.fillStyle = night ? "#202b38" : base;
    g.fillRect(-240, -240, 480, 480);
    g.lineCap = "butt";
    // A soft penumbra beneath each raised division.
    g.save();
    g.shadowColor = night ? "#03090fb0" : "#4f5c7075";
    g.shadowBlur = width * 0.014;
    g.shadowOffsetX = width * 0.007;
    g.shadowOffsetY = width * 0.011;
    arc(130, 0, tau, 22, base);
    g.restore();
    for (let i = 0; i < n; i++) {
      const angle = origin + ((i + 0.5) * tau) / n;
      const amount = 8 + lengths[i] * 58 * progress,
        active = i === selected;
      const depth = active ? 8 : 4;
      g.save();
      g.rotate(angle);
      g.lineCap = "round";
      const drawBlade = (x, y, w, fill) => {
        g.lineWidth = w;
        g.strokeStyle = fill;
        g.beginPath();
        g.moveTo(158 + x, y);
        g.lineTo(158 + amount + x, y);
        g.stroke();
      };
      const thick = Math.max(1, unit * 135);
      const x = Math.cos(angle) * 0.52 + Math.sin(angle),
        y = Math.cos(angle) - 0.52 * Math.sin(angle);
      for (let d = depth + 5; d >= 0; d -= 1.5)
        drawBlade(x * d, y * d, thick + 1, night ? "#00000023" : "#3347620b");
      for (let d = depth; d >= 1; d -= 1)
        drawBlade(x * d * 0.51, y * d * 0.51, thick, active ? ink : night ? "#14202b" : "#bec8d3");
      drawBlade(0, 0, thick, active ? ink : shell);
      if (!active) drawBlade(-x * 0.65, -y * 0.65, thick * 0.68, night ? "#51617a" : "#ffffff");
      if (active || plan.tasks[i].status === "passed")
        drawBlade(0, 0, active ? thick * 0.48 : Math.max(1, thick * 0.24), active ? shell : ink);
      g.restore();
    }
    const ring = g.createLinearGradient(-115, -130, 92, 145);
    [dark, shell, base, shell, dark].forEach((v, i) => ring.addColorStop(i / 4, v));
    arc(130, 0, tau, 20, ring);
    arc(130, 0, tau, 13, night ? "#263446" : "#d6dee6");
    arc(130, origin, origin + tau * fraction * progress, 12, ink);
    arc(132, origin, origin + tau * fraction * progress, 1.3, "#ffffff78");
    // Fresnel falloff on the inset crystal and reflected bands from above.
    for (let i = 0; i < 36; i++) {
      const f = i / 35;
      const rad = 96 + f * 22;
      const light = Math.pow(f, 3) * 0.27;
      arc(rad, 0, tau, 1.1, `rgba(48,68,85,${light})`);
      arc(rad, 0.1, 2.1, 1.1, `rgba(255,255,255,${light * 1.94})`);
    }
    arc(118, 0, tau, 1.3, night ? "#ffffff66" : "#ffffff");
    arc(116, -2.87, -1.89, 2, "#ffffffcf");
    // Move by the shortest arc, including between the final and first check.
    const delta = origin + ((selected + 0.5) * tau) / n - angleNow;
    const angle = Math.atan2(Math.sin(delta), Math.cos(delta));
    const moving = !quiet() && Math.abs(angle) > 0.001;
    angleNow += moving ? angle * 0.31 : angle;
    if (time > 0.43) {
      const size = width / 480,
        r = 177;
      g.save();
      g.globalAlpha = Math.min(1, (time - 0.43) * 3.1);
      g.translate(-240, -240);
      lens(g, g, 240 + r * Math.cos(angleNow), 240 + r * Math.sin(angleNow), 36, size);
      g.restore();
    }
    if (time < 1 || moving) frame = requestAnimationFrame(draw);
  }
  function schedule() {
    if (!frame) frame = requestAnimationFrame(draw);
  }
  function refresh() {
    width = Math.min(1080, Math.round(canvas.clientWidth * Math.min(devicePixelRatio || 1, 2)));
    if (canvas.width !== width) canvas.width = canvas.height = width;
    night = document.documentElement.dataset.theme === "dark";
    schedule();
  }
  function change(index) {
    if (index === selected && initialized) return;
    initialized = true;
    selected = (index + n) % n;
    const q = plan.tasks[selected];
    canvas.setAttribute("aria-valuenow", selected + 1);
    canvas.setAttribute("aria-valuetext", q.id + " · " + q.check);
    choose(q);
    schedule();
  }
  function pick(e) {
    const box = canvas.getBoundingClientRect();
    const x = e.clientX - box.left - box.width / 2,
      y = e.clientY - box.top - box.height / 2;
    if (Math.hypot(x, y) < box.width * 0.22) return;
    change(Math.floor((((Math.atan2(y, x) - origin + tau) % tau) * n) / tau));
  }
  canvas.onpointerdown = (e) => {
    canvas.setPointerCapture(e.pointerId);
    pick(e);
  };
  canvas.onpointermove = (e) => {
    if (e.buttons) pick(e);
  };
  canvas.onkeydown = (e) => {
    const i = {
      ArrowRight: selected + 1,
      ArrowLeft: selected - 1,
      ArrowUp: selected + 1,
      ArrowDown: selected - 1,
      Home: 0,
      End: n - 1,
      Escape: Math.max(
        0,
        plan.tasks.findIndex((q) => q.id === plan.focus),
      ),
    }[e.key];
    if (i !== undefined) {
      e.preventDefault();
      change(i);
    }
  };
  const observer = new ResizeObserver(refresh);
  observer.observe(canvas);
  refresh();
  change(selected);
  return {
    refresh,
    stop() {
      observer.disconnect();
      cancelAnimationFrame(frame);
    },
  };
}

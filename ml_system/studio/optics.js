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
  uniform float radius,joinLevel;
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
    pixel=vec4(intensity>0.?vec3(1.):vec3(.11,.14,.18),abs(intensity));
  }`,
  );
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) return () => {};
  gl.useProgram(p);
  const u = Object.fromEntries(
    ["size", "a", "b", "radius", "press", "joinLevel", "touchAt"].map((k) => [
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
function chartLens(canvas, model, number, still, initialStep, onStep) {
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
    onStep(x);
    schedule();
  }
  // Click to pin an observation so the pointer can move to Compare.
  let pinned = false;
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
    r = Math.min(w * 0.067, h * 0.16, 59);
    left = font * 3.9;
    right = w - Math.max(r + 3, font * 1.6);
    top = Math.max(font * 1.35, r * 0.79);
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

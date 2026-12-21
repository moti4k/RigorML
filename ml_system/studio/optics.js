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
    // The plateaux are flat. Only their shoulders and the contact point need shading.
    float d=min(distanceToDie(q,a),distanceToDie(q,b));
    if((d < -6. && (touchAt.z==0. || distance(q,touchAt.xy)>103.)) || d > 45.+joinLevel*radius*.55){
      pixel=vec4(0.);
      return;
    }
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
    lastPaint = -Infinity,
    transition = -Infinity,
    down = -1,
    pressure = [0, 0],
    x = 0,
    y = 0;
  function paint(now) {
    frame = 0;
    if (!canvas.isConnected || !canvas.width || !canvas.height) return;
    const dt = Math.min(28, Math.max(1, now - lastPaint));
    lastPaint = now;
    const ease = still() ? 1 : 1 - Math.exp(-dt / 48);
    for (let i = 0; i < 2; i++) {
      const target = Number(i === down);
      pressure[i] += (target - pressure[i]) * ease;
      if (Math.abs(target - pressure[i]) < 0.003) pressure[i] = target;
    }
    const t = Math.min(1, Math.max(0, (now - transition) / 480));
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
    if (!box.width || !box.height) {
      cancelAnimationFrame(frame);
      frame = 0;
      down = -1;
      pressure.fill(0);
      return;
    }
    const scale = Math.min(
      devicePixelRatio || 1,
      2,
      Math.sqrt(3000000 / Math.max(1, box.width * box.height)),
    );
    const width = Math.round(box.width * scale),
      height = Math.round(box.height * scale);
    if (canvas.width !== width) canvas.width = width;
    if (canvas.height !== height) canvas.height = height;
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
      if (e.button !== 0 || still()) return;
      const r = canvas.getBoundingClientRect();
      x = e.clientX - r.left;
      y = e.clientY - r.top;
      down = i;
      schedule();
    });
  });
  for (const event of ["pointerup", "pointercancel", "blur"])
    window.addEventListener(event, () => {
      if (down === -1) return;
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

// Refraction is limited to the navigation control. Coordinates in units of radius.
function refractedRadius(r, index = 1.51) {
  const slope = 0.57 * r + (0.48 * r ** 7) / Math.sqrt(Math.max(0.0001, 1 - r * r));
  const alpha = Math.atan(slope);
  const theta = alpha - Math.asin(Math.sin(alpha) / index);
  const thickness = 0.185 + 0.285 * (1 - r * r) + 0.105 * Math.sqrt(Math.max(0, 1 - r ** 8));
  return Math.max(0, r - Math.tan(theta) * thickness);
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

// The plot and axes share one immutable bitmap. The cursor always points to
// a measured sample. A wide gap between two steps must stay wide on screen.
function chartCursor(canvas, model, number, still, initialStep, onStep, keepPinned = false, reveal = true) {
  const g = canvas.getContext("2d");
  const layer = document.createElement("canvas");
  const c = layer.getContext("2d");
  const points = model.values;
  const samples = model.series.map((s) => new Map(s.values));
  let minX = Infinity,
    maxX = -Infinity,
    lo = Infinity,
    hi = -Infinity;
  for (const series of model.series)
    for (const [x, y] of series.values) {
      minX = Math.min(minX, x);
      maxX = Math.max(maxX, x);
      lo = Math.min(lo, y);
      hi = Math.max(hi, y);
    }
  const pad = (hi - lo || Math.abs(hi) || 1) * 0.09;
  lo -= pad;
  hi += pad;
  let frame = 0,
    start,
    w = 0,
    h = 0,
    left,
    right,
    top,
    bottom,
    font,
    skin,
    ink,
    accent,
    sub;
  let index = points.findIndex((p) => p[0] === initialStep);
  let pinned = keepPinned && index >= 0;
  const usual = points.indexOf(model.best || model.last);
  if (index < 0) index = usual;
  const X = (x) => left + (right - left) * (maxX === minX ? 0.5 : (x - minX) / (maxX - minX));
  const Y = (y) => bottom - ((y - lo) / (hi - lo)) * (bottom - top);
  const label = () => t("Step ", "Шаг ") + points[index][0];
  const schedule = () => {
    if (!frame) frame = requestAnimationFrame(draw);
  };
  function select(i, force = false) {
    const next = Math.max(0, Math.min(points.length - 1, i));
    if (next === index && !force) return;
    index = next;
    const [x, y] = points[index];
    canvas.setAttribute("aria-valuenow", index + 1);
    canvas.setAttribute("aria-valuetext", label() + ", " + number(y));
    onStep(x, pinned);
    schedule();
  }
  function pointer(e) {
    if (!w || (e.type === "pointermove" && !e.buttons && (pinned || e.pointerType === "touch"))) return;
    const box = canvas.getBoundingClientRect();
    const x = ((e.clientX - box.left) * w) / box.width;
    let a = 0,
      b = points.length - 1;
    while (a < b) {
      const k = (a + b) >> 1;
      if (x > (X(points[k][0]) + X(points[k + 1][0])) / 2) a = k + 1;
      else b = k;
    }
    select(a, e.type === "pointerdown");
  }
  canvas.setAttribute("aria-valuemax", points.length);
  canvas.onpointermove = pointer;
  canvas.onpointerdown = (e) => {
    if (e.button !== 0) return;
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
      Escape: usual,
    }[e.key];
    if (v === undefined) return;
    e.preventDefault();
    pinned = e.key !== "Escape";
    select(v, true);
  };
  function resize() {
    w = canvas.clientWidth;
    h = canvas.clientHeight;
    if (!w || !h) return;
    const s = Math.min(devicePixelRatio || 1, 2);
    font = Math.min(18, Math.max(11, w * 0.021));
    const style = getComputedStyle(document.documentElement);
    [skin, ink, accent, sub] = ["--skin", "--ink", "--accent", "--sub"].map((k) =>
      style.getPropertyValue(k).trim(),
    );
    layer.width = canvas.width = Math.round(w * s);
    layer.height = canvas.height = Math.round(h * s);
    for (const ctx of [g, c]) {
      ctx.scale(canvas.width / w, canvas.height / h);
      ctx.font = font + 'px "Helvetica Neue", Arial, sans-serif';
      ctx.textBaseline = "middle";
    }
    const span = (hi - lo) / 4;
    const scale = 10 ** Math.floor(Math.log10(span));
    const interval =
      scale *
      [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10].reduce((a, b) =>
        Math.abs(a - span / scale) < Math.abs(b - span / scale) ? a : b,
      );
    const ticks = [];
    for (let i = 0; i < 7; i++) {
      const v = (Math.ceil(lo / interval) + i) * interval;
      if (v > hi) break;
      ticks.push(v);
    }
    const precision = Math.min(8, Math.max(1, Math.ceil(-Math.log10(interval)) + 1));
    const labels = ticks.map((v) =>
      Math.abs(v) >= 1e5 || precision === 8 ? v.toExponential(2) : number(v, precision),
    );
    left = Math.min(0.27 * w, Math.max(...labels.map((v) => c.measureText(v).width)) + font);
    right = w - font * 0.8;
    top = font * 2.85;
    bottom = h - 2.25 * font;
    c.fillStyle = sub;
    c.textAlign = "right";
    c.lineWidth = 0.85;
    c.strokeStyle = sub + "65";
    c.setLineDash([1, 4]);
    ticks.forEach((v, i) => {
      const y = Y(v);
      c.fillText(labels[i], left - font * 0.8, y, left - font);
      c.beginPath();
      c.moveTo(left, y);
      c.lineTo(right, y);
      c.stroke();
    });
    const steps = Math.min(w < 430 ? 4 : 5, Math.max(1, Math.floor(maxX - minX) + 1));
    const stride = (minX === 1 && maxX >= steps * 2 ? maxX : maxX - minX) / Math.max(1, steps - 1);
    for (let i = 0; i < steps; i++) {
      const v = i === 0 ? minX : i === steps - 1 ? maxX : Math.round(maxX - (steps - 1 - i) * stride);
      c.textAlign = steps === 1 ? "center" : i === 0 ? "left" : i === steps - 1 ? "right" : "center";
      c.fillText(String(v), X(v), bottom + font * 1.35, (right - left) / steps);
    }
    c.setLineDash([]);
    model.series.forEach((line, i) => {
      const primary = i === model.series.length - 1;
      c.strokeStyle = primary ? accent : ink;
      c.lineWidth = (primary ? 2.45 : 1.55) * Math.max(0.7, font / 18);
      c.lineJoin = "round";
      c.lineCap = "round";
      c.beginPath();
      for (const [x, y] of line.values) c.lineTo(X(x), Y(y));
      if (line.values.length === 1) {
        const [x, y] = line.values[0];
        c.arc(X(x), Y(y), 2, 0, Math.PI * 2);
      }
      c.stroke();
    });
    schedule();
  }
  function draw(now) {
    frame = 0;
    if (!canvas.isConnected || !w || !h) return;
    start ??= now;
    const t0 = reveal && !still() ? Math.min(1, (now - start) / 510) : 1;
    const progress = 1 - (1 - t0) ** 3;
    const [step] = points[index],
      x = X(step);
    g.clearRect(0, 0, w, h);
    g.save();
    if (progress < 1) {
      g.beginPath();
      g.rect(0, 0, left + (w - left) * progress, h);
      g.clip();
    }
    g.drawImage(layer, 0, 0, w, h);
    g.restore();
    if (t0 < 1) schedule();
    if (progress < 0.89) return;
    g.save();
    g.globalAlpha = Math.min(1, (progress - 0.89) / 0.11);
    g.strokeStyle = accent + "ab";
    g.lineWidth = 1.1;
    g.beginPath();
    g.moveTo(x, top - font * 0.3);
    g.lineTo(x, bottom + 1);
    g.stroke();
    g.fillStyle = accent;
    g.font = "500 " + font + 'px "Helvetica Neue", Arial, sans-serif';
    g.textAlign = "center";
    const text = label();
    const half = g.measureText(text).width / 2 + 2;
    g.fillText(text, Math.max(half, Math.min(w - half, x)), font * 1.2, w - 4);
    samples.forEach((series, i) => {
      const value = series.get(step);
      if (!Number.isFinite(value)) return;
      const primary = i === samples.length - 1;
      g.beginPath();
      g.arc(x, Y(value), Math.max(3, font * (primary ? 0.32 : 0.235)), 0, Math.PI * 2);
      g.fillStyle = primary ? accent : ink;
      g.fill();
      g.lineWidth = 1.7;
      g.strokeStyle = skin;
      g.stroke();
    });
    g.restore();
  }
  const observer = new ResizeObserver(resize);
  observer.observe(canvas);
  select(index, true);
  return {
    resize,
    stop() {
      observer.disconnect();
      cancelAnimationFrame(frame);
      canvas.onpointermove = canvas.onpointerdown = canvas.onkeydown = null;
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
  const g = canvas.getContext("2d");
  const plate = document.createElement("canvas");
  const c = plate.getContext("2d");
  const { fraction, lengths } = dialData(plan);
  const n = lengths.length,
    tau = 2 * Math.PI,
    origin = -Math.PI / 2;
  const angle = (i) => origin + ((i + 0.5) * tau) / n;
  let selected = Math.max(
    0,
    plan.tasks.findIndex((q) => q.id === plan.focus),
  );
  let initialized = false,
    frame = 0,
    width = 0,
    night = false,
    start,
    last,
    dirty = true;
  let angleNow = angle(selected);
  const half = Math.min(6.6, (Math.PI * 149 * 0.58) / n);
  const polar = (a, r, t = 0) => [r * Math.cos(a) - t * Math.sin(a), r * Math.sin(a) + t * Math.cos(a)];
  function face(ctx, vertices, color) {
    ctx.fillStyle = color;
    ctx.beginPath();
    for (const [x, y] of vertices) ctx.lineTo(x, y);
    ctx.closePath();
    ctx.fill();
  }
  // Orthographic extrusion of a radial bar, with a common oblique light.
  // Its radial extent encodes attempts. Elevation identifies the current check.
  function blade(ctx, i, amount, active) {
    const a = angle(i),
      height = active ? 7 : 4;
    const end = 160 + lengths[i] * 58 * amount;
    const corners = [polar(a, 150, -half), polar(a, end, -half), polar(a, end, half), polar(a, 150, half)];
    const project = (z) => corners.map(([x, y]) => [x + z * 0.52, y + z * 0.83]);
    const base = project(height);
    const top = project(active ? -2 : 0);
    face(ctx, project(height + 5), night ? "#0a111c52" : "#4559760d");
    face(ctx, project(height + 2), night ? "#0a111c80" : "#45597620");
    face(ctx, base, night ? "#101923" : "#adb9c6");
    for (let k = 0; k < 4; k++) {
      const j = (k + 1) % 4;
      const [x, y] = corners[k],
        [u, v] = corners[j];
      // Only faces pointing towards the viewer survive projection.
      if ((v - y) * 0.52 - (u - x) * 0.83 > 0)
        face(
          ctx,
          [top[k], top[j], base[j], base[k]],
          active
            ? night
              ? "#6989a7"
              : "#233951"
            : night
              ? k % 2
                ? "#243449"
                : "#142130"
              : k % 2
                ? "#c3ccd5"
                : "#aab8c7",
        );
    }
    const passed = plan.tasks[i].status === "passed";
    const fill = active
      ? night
        ? "#cce2f7"
        : "#315979"
      : night
        ? passed
          ? "#617b94"
          : "#33475c"
        : passed
          ? "#fafcff"
          : "#c5d0dc";
    face(ctx, top, fill);
    if (half > 1.3) {
      ctx.beginPath();
      ctx.moveTo(...top[0]);
      ctx.lineTo(...top[1]);
      ctx.lineTo(...top[2]);
      ctx.strokeStyle = night ? "#c7e1ff52" : "#ffffffaa";
      ctx.lineWidth = 0.8;
      ctx.stroke();
    }
  }
  function ring(progress) {
    const arc = (r, from, to, w, color, x = 0, y = 0) => {
      if (to <= from) return;
      c.beginPath();
      c.arc(x, y, r, from, to);
      c.strokeStyle = color;
      c.lineWidth = w;
      c.stroke();
    };
    const ink = night ? "#accde9" : "#486984";
    const rim = night ? "#50657b" : "#fafcfe";
    const side = night ? "#131e2a" : "#bdc9d4";
    const base = night ? "#253546" : "#e7ebef";
    c.save();
    c.shadowColor = night ? "#0a1422" : "#44577450";
    c.shadowBlur = width * 0.015;
    c.shadowOffsetX = width * 0.005;
    c.shadowOffsetY = width * 0.01;
    arc(127, 0, tau, 22, base);
    c.restore();
    // Two raised rims around a recessed, exactly proportional progress arc.
    arc(127, 0, tau, 22, side, 1.35, 2.1);
    arc(127, 0, tau, 22, rim);
    arc(127, 0, tau, 17, side);
    arc(127, 0, tau, 13.8, night ? "#1a2635" : "#d4dce4", 0.65, 0.85);
    arc(127, origin, origin + tau * fraction * progress, 14, ink);
    arc(114, 0, tau, 3, side, 1.3, 1.9);
    arc(114, 0, tau, 3, rim);
    for (let i = 0; i < 40; i++) {
      const a = (i * tau) / 40;
      c.beginPath();
      c.moveTo(...polar(a, 107));
      c.lineTo(...polar(a, i % 10 === 0 ? 98 : 104));
      c.strokeStyle = i % 10 === 0 ? ink : side;
      c.lineWidth = i % 10 === 0 ? 1.8 : 1;
      c.stroke();
    }
  }
  function draw(now) {
    frame = 0;
    if (!canvas.isConnected || !width) return;
    start ??= now;
    const elapsed = now - start;
    const stopped = quiet();
    const progress = stopped ? 1 : Math.min(1, elapsed / 760);
    if (dirty) {
      c.clearRect(-240, -240, 480, 480);
      for (let i = 0; i < n; i++) {
        const rise = stopped ? 1 : Math.max(0, Math.min(1, (elapsed - (i / n) * 270) / 490));
        blade(c, i, 1 - (1 - rise) ** 3, false);
      }
      ring(1 - (1 - progress) ** 3);
      dirty = progress < 1;
    }
    const delta = angle(selected) - angleNow;
    const arc = Math.atan2(Math.sin(delta), Math.cos(delta));
    const deltaTime = Math.max(1, Math.min(48, now - (last ?? now - 16)));
    last = now;
    const moving = !stopped && Math.abs(arc) > 0.002;
    angleNow += moving ? arc * (1 - Math.exp(-deltaTime / 52)) : arc;
    g.clearRect(-240, -240, 480, 480);
    g.drawImage(plate, -240, -240, 480, 480);
    if (progress > 0.65) {
      g.globalAlpha = Math.min(1, (progress - 0.65) / 0.35);
      blade(g, selected, 1, true);
      face(
        g,
        [polar(angleNow, 109), polar(angleNow, 96, -4), polar(angleNow, 96, 4)],
        night ? "#dcecff" : "#315979",
      );
      g.globalAlpha = 1;
    }
    if (dirty || moving) schedule();
  }
  function schedule() {
    if (!frame) frame = requestAnimationFrame(draw);
  }
  function refresh() {
    width = Math.min(1080, Math.round(canvas.clientWidth * Math.min(devicePixelRatio || 1, 2)));
    if (!width) return;
    if (
      canvas.width !== width ||
      canvas.height !== width ||
      plate.width !== width ||
      plate.height !== width
    ) {
      canvas.width = canvas.height = plate.width = plate.height = width;
      for (const ctx of [g, c]) ctx.setTransform(width / 480, 0, 0, width / 480, width / 2, width / 2);
    }
    night = document.documentElement.dataset.theme === "dark";
    dirty = true;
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

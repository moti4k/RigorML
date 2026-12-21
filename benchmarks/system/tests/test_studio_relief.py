"""Contract checks for Studio, the Relief viewer and portable recordings."""
from http.client import HTTPConnection
from importlib.util import find_spec
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading
import unittest

from benchmarks.system.studio.preview import recording, render, render_relief


class Relief(unittest.TestCase):
    @unittest.skipUnless(find_spec("psutil"), "Optional local Studio requirements")
    def test_assets_and_scope(self):
        from ml_system.studio import runtime, server

        with tempfile.TemporaryDirectory() as root:
            with server.make_server(runtime.dbdir(Path(root) / "db"), 0, {}, False) as httpd:
                t = threading.Thread(target=httpd.serve_forever)
                t.start()
                try:
                    def get(path):
                        conn = HTTPConnection("127.0.0.1", httpd.server_port, timeout=3)
                        try:
                            conn.request("GET", path)
                            reply = conn.getresponse()
                            self.assertEqual(reply.status, 200)
                            self.assertIn("frame-ancestors 'none'", reply.getheader("Content-Security-Policy"))
                            return reply.read().decode()
                        finally:
                            conn.close()

                    main = get("/?lang=ru&demo")
                    self.assertIn('id="reliefField"', main)
                    self.assertTrue(get("/optics.js"))
                    self.assertIn("<svg", get("/favicon.ico"))
                    doc = get("/relief?lang=ru&demo")
                    self.assertIn('id="surface"', doc)
                    for asset in re.findall(r'(?:href|src)="(/[^"]+)"', doc):
                        self.assertTrue(get(asset))
                    self.assertEqual(json.loads(get("/api/example")), recording())
                    self.assertIsNone(json.loads(get("/api/state"))["control"])
                finally:
                    httpd.shutdown()
                    t.join()

    def test_main_recording(self):
        html = render()
        self.assertIn('id="reports"', html)
        self.assertIn('id="prism"', html)
        self.assertNotIn("<script defer src=", html)
        self.assertNotIn('href="/ui.css"', html)
        self.assertIn("default-src 'none'", html)
        payload = html.split('id="recording">', 1)[1].split("</script>", 1)[0]
        self.assertEqual(json.loads(payload)["state"], recording())
        if shutil.which("node"):
            js = html.split("</script><script>", 1)[1].split("</script>", 1)[0]
            subprocess.run(["node", "--check"], input=js, text=True, check=True)

    @unittest.skipUnless(shutil.which("node"), "Node is optional")
    def test_plan_dial_separates_progress_and_attempts(self):
        source = (Path(__file__).resolve().parents[3] / "ml_system/studio/optics.js").read_text()
        checks = """
const assert = require("node:assert/strict");
assert.deepEqual(dialData(null), {fraction:0, lengths:[]});
const data = dialData({tasks:[
    {status:"open"}, {status:"passed", attempts:1},
    {status:"blocked", attempts:3}, {status:"active", attempts:15}
]});
assert.equal(data.fraction, .25);
assert.deepEqual(data.lengths, [0,.25,.5,1]);
assert.deepEqual(dialData({tasks:[{status:"passed",attempts:-1}]}), {fraction:1, lengths:[0]});
"""
        subprocess.run(["node", "-e", source + checks], check=True)

    @unittest.skipUnless(shutil.which("node"), "Node is optional")
    def test_square_dial_at_default_canvas_width(self):
        # A 390px viewport can leave exactly 300px for a default 300x150 canvas.
        source = (Path(__file__).resolve().parents[3] / "ml_system/studio/optics.js").read_text()
        checks = """
const assert = require("node:assert/strict");
const canvas = {width:300, height:150, clientWidth:300,
    getContext:()=>({setTransform(){}}), setAttribute(){}};
const plate = {...canvas};
const document = {createElement:()=>plate, documentElement:{dataset:{}}};
const devicePixelRatio = 1;
const requestAnimationFrame = ()=>1, cancelAnimationFrame = ()=>{};
class ResizeObserver {observe(){} disconnect(){}}
const dial = checkDial(canvas, {tasks:[{id:"A", status:"passed", attempts:1}]}, ()=>{}, ()=>true);
for(const surface of [canvas, plate]){
    assert.equal(surface.width,300);
    assert.equal(surface.height,300);
}
dial.stop();
"""
        subprocess.run(["node", "-e", source + checks], check=True)

    def test_matte_surfaces_without_pixel_readbacks(self):
        studio = Path(__file__).resolve().parents[3] / "ml_system/studio"
        for path in studio.iterdir():
            if path.suffix in (".css", ".js"):
                with self.subTest(asset=path.name):
                    self.assertNotRegex(path.read_text(), r"(?i)getImageData\s*\(|gradient\s*\(|<linearGradient")

    def test_public_recording_only(self):
        page = render_relief()
        self.assertNotIn("<script defer src=", page)
        self.assertNotIn('href="/relief.css"', page)
        self.assertIn("default-src 'none'", page)
        data = page.split('id="session">', 1)[1].split("</script>", 1)[0]
        self.assertEqual(json.loads(data), recording())
        self.assertIsNone(json.loads(data)["control"])

    @unittest.skipUnless(shutil.which("node"), "Node is optional")
    def test_curve_and_navigation(self):
        html = render_relief()
        js = html.split("</script><script>", 1)[1].split("</script>", 1)[0]
        # All entry points share a scope, including the offline edition.
        subprocess.run(["node", "--check"], input=js, text=True, check=True)
        checks = """
const assert = require("node:assert/strict");
const points = JSON.parse(require("node:fs").readFileSync(0, "utf8"));
const run = curveModel(points, "log_loss");
assert.equal(run.best[0],42);
assert.equal(run.last[0],64);
assert.equal(run.main,"Validation");
assert.equal(run.best[1].toFixed(4),"0.4037");
assert.equal(run.last[1].toFixed(4),"0.4062");
assert.equal(curveModel([[3,"auc",.9,"Validation"],[2,"auc",.6,"Validation"],
 [3,"auc",.7,"Validation"],[4,"auc",1,"Train"]],"auc").best[1],.7);
assert.equal(curveModel([[4,"neutral",1,"Test"]],"neutral").best,null);
assert.equal(curveModel([], "loss"),null);
for(let i=0;i<100;i++){
 const r=i/100;
 assert.ok(Math.abs(refractedRadius(r,1)-r)<1e-8);
 assert.ok(refractedRadius(r)>=0 && refractedRadius(r)<=r);
}
assert.ok(refractedRadius(.9)<.82);
const plan=planSummary({tasks:[
 {id:"a", area:"Core", status:"passed"},
 {id:"b", area:"Other", status:"active"},
 {id:"c", area:"Other", status:"open"},
 {id:"d", area:"UI", status:"blocked"}],
 recent:["b","a","a"].map(id=>({id, outcome:"passed"}))});
assert.equal(plan.passed.length,1);
assert.deepEqual(plan.recent.map(x=>x.id), ["a"]);
assert.equal(plan.remaining.length,3);
assert.deepEqual(plan.byCount.map(([a,rows])=>[a,rows.length]), [["Other",2],["UI",1]]);
assert.equal(plan.areas.at(-1)[0],"Core");
assert.deepEqual(planSummary(null).remaining,[]);
"""
        source = (Path(__file__).resolve().parents[3] / "ml_system/studio/optics.js").read_text()
        points = next(j["data"]["points"] for j in recording()["jobs"] if j["data"].get("points"))
        subprocess.run(["node", "-e", source+checks], input=json.dumps(points), text=True, check=True)

"""Contract checks for the read-only Relief page and its portable recording."""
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

from benchmarks.system.studio.preview import recording, render_relief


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

                    doc = get("/relief?lang=ru&demo")
                    self.assertIn('id="surface"', doc)
                    for asset in re.findall(r'(?:href|src)="(/[^"]+)"', doc):
                        self.assertTrue(get(asset))
                    self.assertEqual(json.loads(get("/api/example")), recording())
                    self.assertIsNone(json.loads(get("/api/state"))["control"])
                finally:
                    httpd.shutdown()
                    t.join()

    def test_public_recording_only(self):
        page = render_relief()
        self.assertNotIn("<script defer src=", page)
        self.assertNotIn('href="/relief.css"', page)
        self.assertIn("default-src 'none'", page)
        data = page.split('id="session">', 1)[1].split("</script>", 1)[0]
        self.assertEqual(json.loads(data), recording())
        self.assertIsNone(json.loads(data)["control"])

    @unittest.skipUnless(shutil.which("node"), "Node is optional")
    def test_curve_and_lens(self):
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

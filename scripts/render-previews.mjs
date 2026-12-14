// Render the documentation from the working reports. No network or browser session is needed.
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { copyFileSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

process.chdir(fileURLToPath(new URL('../', import.meta.url)));
const python = process.env.PYTHON || 'python';
const chrome = process.env.CHROME || (process.platform === 'darwin'
  ? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome' : 'chromium');
const scratch = mkdtempSync(join(tmpdir(), 'rigorml-render-'));
const env = { ...process.env, OPENBLAS_NUM_THREADS: '1', MKL_NUM_THREADS: '1', OMP_NUM_THREADS: '1' };
const run = (...args) => execFileSync(python, ['-m', ...args], {env, timeout: 120000});
const hash = path => createHash('sha256').update(readFileSync(path)).digest('hex');
// The reports must work from disk without fetching fonts, icons or a stylesheet.
// Keep their standalone SVGs in sync with the plugin, including its viewBox.
const icon = readFileSync('assets/icon.svg', 'utf8');
const viewBox = icon.match(/viewBox="[^"]+"/)[0];
const drawing = icon.slice(icon.indexOf('<rect'), icon.indexOf('</svg>')).trim().replace(/>\s+</g, '><');
const templates = [
  'benchmarks/campaign/solutions/explorer.html', 'ml_system/campaign/atlas.html',
  'ml_system/arena/report.html', 'ml_system/deep_eda/view.html',
  ...['arena', 'deep_eda', 'field_report', 'ideas', 'iteration'].map(name => 'benchmarks/release/' + name + '.html'),
];
function syncIcon(file) {
  const before = readFileSync(file, 'utf8');
  const pattern = /<svg class="rigor-mark"[^>]*>[\s\S]*?<\/svg>/g;
  const matches = before.match(pattern);
  if (matches?.length !== 1) throw Error('Expected one report icon in ' + file);
  const opening = matches[0].split('>', 1)[0].replace(/viewBox="[^"]+"/, viewBox);
  const after = before.replace(pattern, () => opening + '>' + drawing + '</svg>');
  if (after !== before) writeFileSync(file, after);
}
const shared = 'ml_system/deep_eda/report.css';
const pages = [
  ['lab-arena', 1280, 920, 'benchmarks/release/arena.html', shared],
  ['deep-eda-study', 1280, 992, 'benchmarks/release/deep_eda.html', shared],
  ['deep-eda', 1280, 1210, 'ml_system/deep_eda/view.html', shared],
  ['idea-report', 1280, 750, 'benchmarks/release/ideas.html'],
  ['explorer', 1230, 910, 'benchmarks/campaign/solutions/explorer.html'],
  ['icon', 1024, 1024, 'assets/icon.svg'],
];

try {
  templates.forEach(syncIcon);
  const page = name => join(scratch, name + '.html');
  run('benchmarks.release.arena', page('lab-arena'));
  run('benchmarks.release.deep_eda', page('deep-eda-study'));
  run('benchmarks.release.ideas', page('idea-report'));
  run('rigorml', 'solutions', '--html', page('explorer'));
  run('rigorml', 'eda', 'demo', join(scratch, 'eda'));
  const manifest = {};
  for (const [name, width, height, ...sources] of pages) {
    const target = name === 'icon' ? '.claude-plugin/icon.png' : 'assets/' + name + '.png';
    const file = name === 'icon' ? resolve(sources[0])
      : name === 'deep-eda' ? join(scratch, 'eda/report.html') : page(name);
    const markup = readFileSync(file, 'utf8');
    if (!markup.includes('RigorML') || /superml/i.test(markup.replace(/<script\b[^>]*>[\s\S]*?<\/script>/gi, ''))) {
      throw Error('Unexpected branding in ' + name);
    }
    const output = join(scratch, name + '.png');
    execFileSync(chrome, ['--headless', '--disable-background-networking', '--no-first-run',
      '--disable-extensions', '--no-default-browser-check', '--hide-scrollbars',
      '--force-device-scale-factor=1', '--run-all-compositor-stages-before-draw',
      '--user-data-dir=' + join(scratch, 'profile'), '--window-size=' + width + ',' + height,
      ...(name === 'icon' ? ['--default-background-color=00000000'] : []),
      '--screenshot=' + output, pathToFileURL(file).href], {timeout: 30000});
    const bytes = readFileSync(output);
    if (bytes.readUInt32BE(16) !== width || bytes.readUInt32BE(20) !== height)
      throw Error('Unexpected screenshot dimensions for ' + target);
    manifest[target] = {width, height, sha256: hash(output), sources: Object.fromEntries(sources.map(s => [s, hash(s)]))};
  }
  for (const path of Object.keys(manifest))
    copyFileSync(join(scratch, path.split('/').pop()), path);
  writeFileSync('assets/previews.json', JSON.stringify(manifest, null, 2) + '\n');
} finally {
  rmSync(scratch, {recursive:true, force:true});
}

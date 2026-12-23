// Integration check on an actual, already validated kf_bench output folder.
import { strict as assert } from 'node:assert';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { importMeasurements, parseHardwareMetadata } from '../dashboard/importer.mjs';
const dir = process.argv[2];
assert.ok(dir, 'Supply the path of a measured run');
const load = name => readFileSync(join(dir,name), 'utf8');
const hardware = parseHardwareMetadata(load('hardware.json'));
const raw = JSON.parse(load('benchmarks.json'));
const expected = raw.rows.filter(r => r.status === 'ok' && r.correct);
assert.ok(expected.length > 0);
const results = [];
for (const filename of ['benchmarks.json','benchmarks.csv']) {
  const { analysis } = importMeasurements(load(filename), {filename});
  assert.equal(analysis.run_id,hardware.run_id);
  assert.equal(analysis.eligible.length,expected.length);
  assert.equal(analysis.excluded.length,raw.rows.length - expected.length);
  for (const [i,entry] of analysis.eligible.entries()) {
    assert.equal(entry.row.device,hardware.device);
    assert.equal(entry.row.backend,hardware.backend);
    assert.deepEqual(entry.row,expected[i]);
    if (hardware.backend === 'cpu') assert.equal(entry.speedup,null);
  }
  results.push(analysis.eligible.map(e=>[e.index,e.speedup]));
}
assert.deepEqual(...results);
console.log('CSV and JSON agree with native output:',hardware.backend,expected.length,'measurements.');

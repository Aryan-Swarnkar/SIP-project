const fs = require('fs');
const path = require('path');
const params = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const payload = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
require(path.join(__dirname, '..', 'site', 'score_model.js'));
const scores = payload.patients.map((patient) => {
  const copy = Object.assign({}, patient);
  const rowId = copy.row_id;
  delete copy.row_id;
  return {row_id: rowId, score: globalThis.CARP_SCORE.score(params, copy)};
});
fs.writeFileSync(process.argv[4], JSON.stringify(scores));

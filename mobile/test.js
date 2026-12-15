const assert=require('node:assert/strict')
const {phase,parseEvents,totals}=require('./core')
assert.deepEqual(phase(0,30,15,3),{name:'Play',round:1,left:30})
assert.equal(phase(30,30,15,3).name,'Rest')
assert.equal(phase(45,30,15,3).round,2)
assert.equal(phase(119.9,30,15,3).name,'Play')
assert.equal(phase(120,30,15,3).name,'Done')
assert.throws(()=>parseEvents('wrong\n1'))
const input='match_seconds,clip_seconds,kind,decision,hand_estimate\n1,1,hit,counted,Backhand\n2,2,hit,merged,\n3,3,pickup,counted,'
const rows=parseEvents(input)
assert.deepEqual(totals(rows),[1,0,1,1])
rows[0].kind='serve'
assert.deepEqual(totals(rows),[0,1,1,0])
console.log('Timer, CSV, deduplication and correction checks passed.')

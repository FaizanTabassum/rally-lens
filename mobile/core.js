function phase(elapsed, work, rest, rounds) {
  const cycle=work+rest, index=Math.floor(elapsed/cycle), pos=elapsed%cycle
  if(index>=rounds || (index===rounds-1 && pos>=work))return {name:'Done',left:0,round:rounds}
  return {name:pos<work?'Play':'Rest',left:Math.ceil((pos<work?work:cycle)-pos),round:index+1}
}
function parseEvents(csv){
  const lines=csv.trim().split(/\r?\n/)
  const keys=lines.shift().replace(/^\uFEFF/,'').split(',')
  const rows=lines.map(line=>{
    const fields=line.split(',')
    return Object.fromEntries(keys.map((key,i)=>[key,fields[i]]))
  }).filter(r=>r.decision==='counted')
  if(!rows.length || rows.some(r=>!['hit','serve','pickup'].includes(r.kind) ||
    !r.clip_seconds || !(+r.clip_seconds>=0) || !Number.isFinite(+r.clip_seconds) ||
    !Number.isFinite(+r.match_seconds)))throw Error('Choose a Rally Lens events CSV.')
  return rows.map(r=>({t:+r.clip_seconds,match:+r.match_seconds,kind:r.kind,
    shot:r.stroke_estimate||'Unknown',hand:r.hand_estimate||'Unknown'}))
}
function totals(rows){
  const hits=rows.filter(r=>r.kind==='hit')
  return [hits.length,rows.filter(r=>r.kind==='serve').length,rows.filter(r=>r.kind==='pickup').length,
    hits.filter(r=>r.hand==='Backhand').length]
}
if(typeof module!=='undefined')module.exports={phase,parseEvents,totals}

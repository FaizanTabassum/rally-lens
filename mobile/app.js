const el=id=>document.getElementById(id), v=el('video')
const androidHost=location.hostname==='appassets.androidplatform.net'
if(androidHost){
 el('cameraLink').hidden=false
 el('export').textContent='Copy CSV'
}
const clock=t=>Math.floor(t/60)+':'+String(Math.floor(t%60)).padStart(2,'0')
let rows=[],index=0,stopAt=Infinity,source
const types=['Unknown','Smash','Drop','Clear','Lift','Drive','Push','Block','Net shot','Cross-net','Net kill','Serve','Pickup','Ignore']
const describe=r=>r.kind==='hit'?r.shot:r.kind[0].toUpperCase()+r.kind.slice(1)
function render(){
 const r=rows[index]
 el('stats').innerHTML=totals(rows).map((n,i)=>'<div><b>'+n+'</b>'+['Hits','Serves','Pickups','Backhands'][i]+'</div>').join('')
 el('time').textContent=clock(r.match)+' · '+(index+1)+'/'+rows.length
 el('prev').disabled=index===0
 el('next').disabled=index===rows.length-1
 el('prediction').textContent=(r.edited?'Edited · ':'Estimate · ')+describe(r)
 el('shot').replaceChildren(...Array.from(new Set([describe(r),...types])).map(t=>new Option(t,t)))
 el('side').value=r.hand
 el('shot').onchange=()=>el('side').disabled=['Serve','Pickup','Ignore'].includes(el('shot').value)
 el('shot').onchange()
 el('list').replaceChildren()
 const filter=el('filter').value
 rows.forEach((item,i)=>{
  if(filter && !(filter===item.kind || filter==='unknown'&&item.kind==='hit'&&item.shot==='Unknown'))return
  const b=document.createElement('button')
  b.textContent=clock(item.match)+'   ·   '+describe(item)+(item.hand==='Backhand'?' / BH':'')
  if(index===i)b.className='on'
  b.onclick=()=>jump(i)
  el('list').append(b)
 })
}
function jump(i){
 index=i;render()
 v.currentTime=Math.max(0,rows[i].t-1.15)
 stopAt=rows[i].t+1.15
 v.playbackRate=.5
 v.play().catch(()=>el('notice').textContent='Tap play to watch the clip.')
}
v.ontimeupdate=()=>{if(v.currentTime>=stopAt){v.pause();stopAt=Infinity}}
function openSession(data,url,title){
 if(source)URL.revokeObjectURL(source)
 rows=data;index=0;source=url;stopAt=Infinity;v.src=url;v.playbackRate=1
 el('title').textContent=title;el('details').hidden=false;el('import').open=false
 el('notice').textContent=''
 v.onloadedmetadata=()=>{if(rows.some(r=>r.t>v.duration))el('notice').textContent='Check the video. Some events fall outside its duration.'}
 render()
}
el('prev').onclick=()=>jump(index-1)
el('next').onclick=()=>jump(index+1)
el('again').onclick=()=>jump(index)
el('filter').onchange=render
el('apply').onclick=()=>{
 const r=rows[index],s=el('shot').value
 r.kind=['Serve','Pickup','Ignore'].includes(s)?s.toLowerCase():'hit'
 r.shot=r.kind==='hit'?s:''
 r.hand=r.kind==='hit'?el('side').value:'Unknown'
 r.edited=true;render()
}
el('export').onclick=async()=>{
 const csv=['match_seconds,clip_seconds,kind,stroke,hand,edited',...rows.map(r=>[r.match,r.t,r.kind,r.shot,r.hand,!!r.edited].map(value=>'"'+String(value).replace(/^[=+@-]/,"'$&").replaceAll('"','""')+'"').join(','))].join('\n')
 if(androidHost){
  try{await navigator.clipboard.writeText(csv);el('notice').textContent='CSV copied.'}
  catch{
   const box=document.createElement('textarea')
   box.value=csv
   el('notice').textContent='Select and copy this CSV.'
   el('notice').append(box)
   box.select()
  }
  return
 }
 const a=document.createElement('a')
 a.href=URL.createObjectURL(new Blob([csv],{type:'text/csv'}));a.download='Rally-Lens-Review.csv';a.click()
 setTimeout(()=>URL.revokeObjectURL(a.href),30000)
}
el('load').onclick=async()=>{
 try{
  const file=el('movie').files[0],csv=el('csv').files[0]
  if(!file||!csv)throw Error('Choose both files.')
  openSession(parseEvents(await csv.text()),URL.createObjectURL(file),'Session review')
 }catch(e){el('notice').textContent=e.message}
}
const cues=['Return toward your base after each shot.','Choose a target before your overhead swing.','Aim just above the tape and check where the shuttle lands.']
let active=false,elapsed=0,since=0,spoken=0
let historyRows=[]
try{historyRows=JSON.parse(localStorage.getItem('rl-drills')||'[]')}catch{}
function save(){
 try{localStorage.setItem('rl-drills',JSON.stringify(historyRows))}catch{el('notice').textContent='Storage unavailable. History lasts until this page closes.'}
}
function log(){
 el('log').replaceChildren()
 if(!historyRows.length)el('log').textContent='Finish a drill to see it here.'
 historyRows.forEach(r=>{
  const card=document.createElement('div');card.className='panel'
  card.textContent=r.focus+' · '+r.rounds+' rounds · '+clock(r.play)+' active · '+new Date(r.date).toLocaleString()
  el('log').append(card)
 })
}
function mute(){window.speechSynthesis?.cancel()}
function say(text){
 if(!window.speechSynthesis){el('notice').textContent='Voice unavailable in this browser.';return}
 mute();speechSynthesis.speak(new SpeechSynthesisUtterance(text))
}
function pause(){
 if(active){elapsed+=(performance.now()-since)/1000;active=false;el('start').textContent='Resume'}
 mute()
}
function reset(){
 pause();elapsed=0;spoken=0;el('settings').disabled=false;el('end').disabled=true;el('start').textContent='Start drill'
}
function update(){
 const work=+el('work').value,rest=+el('rest').value,rounds=+el('rounds').value
 const t=elapsed+(active?(performance.now()-since)/1000:0)
 const p=phase(t,work,rest,rounds)
 const cue=cues[el('focus').selectedIndex]
 el('cue').textContent=cue
 el('timer').textContent=clock(p.left)
 el('state').textContent=(active?p.name:elapsed?'Paused':'Ready')+' · '+p.round+' / '+rounds
 el('bar').value=t/(rounds*work+(rounds-1)*rest)
 if(!active)return
 if(p.name==='Rest'&&spoken!==p.round){
  spoken=p.round
  if(el('voice').checked&&p.left>6)say(cue)
 }
 if(p.name==='Play'&&spoken){mute();spoken=0}
 if(p.name==='Done'){
  historyRows.unshift({date:Date.now(),focus:el('focus').value,rounds,play:rounds*work})
  save();reset();el('state').textContent='Complete · '+rounds+' rounds';el('start').textContent='Repeat drill'
 }
}
el('settings').onchange=update
el('start').onclick=()=>{
 if(active)pause()
 else{mute();active=true;since=performance.now();el('settings').disabled=true;el('end').disabled=false;el('start').textContent='Pause'}
 update()
}
el('end').onclick=()=>{reset();update()}
el('voice').onchange=()=>{if(!el('voice').checked)mute()}
el('test').onclick=()=>{if(!active)say('Rally Lens audio test.');else el('notice').textContent='Pause your drill before testing audio.'}
el('clear').onclick=()=>{if(confirm('Clear all completed drills?')){historyRows=[];save();log()}}
for(const b of document.querySelectorAll('nav button'))b.onclick=()=>{
 v.pause();pause();update();log()
 for(const tab of document.querySelectorAll('nav button')){
  el(tab.dataset.view).hidden=tab!==b;tab.classList.toggle('on',tab===b)
 }
}
document.addEventListener('visibilitychange',()=>{if(document.hidden){v.pause();pause();update()}})
setInterval(()=>{if(active)update()},150)
update()
if(window.demo){
 const bytes=Uint8Array.from(atob(window.demo.video),c=>c.charCodeAt(0))
 openSession(parseEvents(window.demo.csv),URL.createObjectURL(new Blob([bytes],{type:'video/mp4'})),'Singles review')
 window.demo=null
}else el('import').open=true

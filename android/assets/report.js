const strokes=['Smash attempts','Backhands','Other swings']
const matchClock=s=>Math.floor(s/60)+':'+String(Math.floor(s%60)).padStart(2,'0')
class Match {
  constructor(t){
    this.date=Date.now()
    this.start=t
    this.last=t
    this.tracked=0
    this.visible=false
    this.events=[];this.results=[]
    this.counts=Object.fromEntries(strokes.map(k=>[k,0]))
  }
  frame(t,visible,kind){
    if(this.visible&&visible)this.tracked+=Math.min(.5,t-this.last)
    this.visible=visible
    this.last=t
    if(visible&&strokes.includes(kind)){
      this.events.push([t-this.start,strokes.indexOf(kind)])
      this.counts[kind]++
    }
  }
  finish(t){
    return {date:this.date,reviewFirst:!!this.reviewFirst,duration:t-this.start,tracked:this.tracked,events:this.events,shots:this.results.map(r=>r.shot||"unsure")}
  }
}
function summarize({duration,events}){
  const step=duration<=120?10:duration<=300?30:60*Math.max(1,Math.ceil(duration/1080))
  const bins=Array.from({length:Math.max(1,Math.ceil(duration/step))},()=>[0,0,0])
  const counts=[0,0,0]
  for(const [time,i] of events){
    bins[Math.min(bins.length-1,Math.floor(time/step))][i]++
    counts[i]++
  }
  const totals=bins.map(b=>b.reduce((a,v)=>a+v,0))
  const peak=Math.max(...totals)
  return {step,bins,counts,totals,peak,best:totals.indexOf(peak)}
}
if(typeof module!=='undefined')module.exports={Match,summarize}
else {
  const historyKey='rally.matches.1'
  const get=id=>document.getElementById(id)
  let games=[],failed=false
  try{games=JSON.parse(localStorage.getItem(historyKey)||'[]')}catch{failed=true}
  const historyButton=get('historyBtn'),panel=get('report'),picker=get('picker')
  historyButton.hidden=!games.length
  function render(index){
    const game=games[index],{duration,tracked,events}=game
    get('jump').hidden=!game.picks?.length
    get('jump').textContent='Replays ('+(game.clips||[]).length+')'
    const shots=(game.shots||[]).slice()
    if(game.reviewFirst)shots.fill('unsure')
    for(const clip of game.clips||[])if(clip.review)shots[clip.index]=clip.review
    const mix=new Map()
    for(const shot of shots)mix.set(shot,(mix.get(shot)||0)+1)
    const unreviewed=mix.get('unsure')||0
    if(game.reviewFirst)mix.delete('unsure')
    const summary=[...mix].map(([k,n])=>k+' '+n).join('  /  ')
    get('shotSummary').textContent=!shots.length?'':game.reviewFirst&&!game.picks?.length?
      'Side view · Movement stats only':game.reviewFirst?
      'Side view · '+unreviewed+' unresolved'+(summary?'  /  Confirmed · '+summary:''):
      'Stroke estimates with corrections · '+summary
    window.replays.render(game)
    const {step,bins,counts,totals,peak,best}=summarize(game)
    const total=events.length
    const rate=duration>=1?(total*60/duration).toFixed(1):'—'
    const coverage=duration?Math.round(100*tracked/duration):0
    const metric=(label,value)=>'<div><small>'+label+'</small><strong>'+value+'</strong></div>'
    get('metrics').innerHTML=metric('Swings',total)+metric('Match time',matchClock(duration))+metric('Swings / min',rate)+metric('Target visible',coverage+'%')
    get('mix').innerHTML=counts.map((n,i)=>{
      const pct=total?Math.round(100*n/total):0
      return '<div class="legend"><i class="tone'+i+'"></i>'+strokes[i]+'<b>'+n+'</b><span>'+pct+'%</span></div>'
    }).join('')
    get('interval').textContent='Swings per '+(step<60?step+' sec':step/60+' min')
    get('bars').innerHTML=bins.map((b,j)=>'<div class="column"><b>'+totals[j]+'</b>'+
      b.map((v,i)=>'<div class="tone'+i+'" style="height:'+(74*v/(peak||1))+'%"></div>').join('')+'</div>').join('')
    get('endTime').textContent=matchClock(duration)
    get('peak').textContent=peak?'Busiest interval · '+matchClock(best*step)+' – '+matchClock(Math.min(duration,(best+1)*step))+' · '+peak+' swings':'No swings detected during this match.'
    get('saveNote').textContent=failed?'Storage unavailable. This report may disappear when you close the app.':'Last 10 matches saved on this phone.'
  }
  get('jump').onclick=()=>get('highlights').scrollIntoView({block:'start'})
  function open(){
    picker.replaceChildren(...games.map((g,i)=>new Option(new Date(g.date).toLocaleString(),String(i))))
    picker.selectedIndex=0
    render(0);panel.hidden=false;panel.scrollTop=0
  }
  picker.onchange=()=>render(picker.selectedIndex)
  historyButton.onclick=open
  get('closeReport').onclick=()=>{window.replays.stopPlayer();panel.hidden=true}
  window.clipsChanged=game=>{
    if(!games.includes(game))return
    try{localStorage.setItem(historyKey,JSON.stringify(games));failed=false}catch{failed=true}
    if(!panel.hidden&&games[picker.selectedIndex]===game)render(picker.selectedIndex)
  }
  window.saveMatch=game=>{
    if(games.length>=10)window.replays.expire(games[9])
    games=[game,...games].slice(0,10)
    try{localStorage.setItem(historyKey,JSON.stringify(games));failed=false}catch{failed=true}
    historyButton.hidden=false;open()
  }
  window.replays.restore(games)
}

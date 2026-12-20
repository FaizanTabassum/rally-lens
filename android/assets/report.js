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
  suggestSmash(result){
    if(!result||result.possibleSmash||this.results[result.index]!==result)return false
    const event=this.events[result.index]
    this.counts[strokes[event[1]]]--
    event[1]=0
    this.counts[strokes[0]]++
    result.possibleSmash=true
    return true
  }
  // A tentative group needs both a service-like motion after a pause
  // and a model vote. Never infer short vs long from a weak prediction.
  estimate(r){
    if(this.reviewFirst)return 'unsure'
    if(r.possibleSmash&&r.shot&&r.shot!=='unsure'&&r.shot!=='smash')return 'smash or '+r.shot+'?'
    if(r.shot&&r.shot!=='unsure')return r.shot
    if(r.possibleSmash)return 'possible smash'
    const best=r.ranked?.[0]
    if(r.serveMotion&&r.gap>=2.5&&best?.score>=.5&&best.shot.endsWith('serve'))return 'possible serve'
    return 'unsure'
  }
  finish(t){
    const wide=this.results.filter(r=>r.recovery)
    const footwork=wide.length?{wide:wide.length,returned:wide.filter(r=>r.recovery.halfMs!=null).length}:undefined
    return {date:this.date,footwork,reviewFirst:!!this.reviewFirst,duration:t-this.start,tracked:this.tracked,events:this.events,shots:this.results.map(r=>this.estimate(r))}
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
// Calendar days stay aligned to the phone's local time across daylight saving changes.
function recentActivity(games,today=new Date()){
  const days=Array.from({length:7},(_,i)=>({
    date:new Date(today.getFullYear(),today.getMonth(),today.getDate()-6+i),swings:0
  }))
  let duration=0,count=0
  for(const game of games){
    const matchDay=new Date(game.date).toDateString()
    const day=days.find(d=>d.date.toDateString()===matchDay)
    if(!day)continue
    day.swings+=game.events.length
    duration+=game.duration
    count++
  }
  return {days,duration,count}
}
function reviewRequest(game){
  return {format:'rallylens-request-1',match:game.date,bytes:game.sourceBytes,duration:game.sourceDuration,
    events:game.events.map(([at,kind],i)=>({
      time:game.videoStart+at,anchor:game.anchors[i].slice(0,3),pose:game.anchors[i][3],
      estimate:game.shots[i],overhead:kind===0,serveMotion:game.anchors[i][4]===true
    }))}
}
function readReview(game,result){
  const labels=['smash','clear','drop','net shot','net kill','block','push','lift','drive','serve','cross-net']
  if(result?.format!=='rallylens-review-1'||result.match!==game.date||
    !['vjepa2-vitl-256','vjepa2.1-vitl-384'].includes(result.encoder)||
    !Array.isArray(result.events)||result.events.length!==game.events.length)throw Error('Wrong match')
  return result.events.map((e,i)=>{
    if(!Number.isFinite(e.time)||Math.abs(e.time-game.videoStart-game.events[i][0])>.001||
      e.suggestion!==null&&!labels.includes(e.suggestion))throw Error('Bad result')
    if(!e.suggestion)return null
    const why=e.evidence?.racket===true?'racket and flight':e.evidence?.turn===true?'shuttle turn':'video and overhead flag'
    return {shot:e.suggestion,why}
  })
}
if(typeof module!=='undefined')module.exports={Match,summarize,recentActivity,reviewRequest,readReview}
else {
  const historyKey='rally.matches.1'
  const get=id=>document.getElementById(id)
  let games=[],failed=false
  try{games=JSON.parse(localStorage.getItem(historyKey)||'[]')}catch{failed=true}
  const historyButton=get('historyBtn'),panel=get('report'),picker=get('picker')
  const pages=[
    ['homeTab','dashboard','Rally Lens'],
    ['matchesTab','matches','Matches'],
    ['coachTab','coaching','Coach']
  ]
  function navigate(tab){
    for(const [id,page,title] of pages){
      get(page).hidden=id!==tab
      if(id===tab){
        get(id).setAttribute('aria-current','page')
        get('pageTitle').textContent=title
      }else get(id).removeAttribute('aria-current')
    }
    if(tab==='matchesTab')activity()
    get('pages').scrollTop=0
  }
  for(const [id] of pages)get(id).onclick=()=>navigate(id)
  get('coachLink').onclick=()=>navigate('coachTab')
  get('firstMatch').onclick=()=>window.replays.choose()
  get('drill').onclick=()=>window.replays.choose(true)
  const matchDate=game=>(Number.isFinite(game.videoStart)?'Video · ':'')+new Date(game.date).toLocaleString(undefined,
    {day:'numeric',month:'short',year:'numeric',hour:'numeric',minute:'2-digit'})
  function matchLink(game,index,detail,icon="history"){
    const link=document.createElement('button')
    link.className='card link'
    link.innerHTML='<span class="badge"><svg class="icon" aria-hidden="true"><use href="#'+
      icon+'"/></svg></span><span>'+matchDate(game)+
      '<small>'+detail+'</small></span><svg class="icon" aria-hidden="true"><use href="#arrow"/></svg>'
    link.onclick=()=>open(index)
    return link
  }
  function activity(){
    const {days,duration,count}=recentActivity(games)
    get('activity').hidden=!count
    if(!count)return
    get('weekTotal').textContent=matchClock(duration)+' played · '+count+(count===1?' match':' matches')
    const max=Math.max(1,...days.map(d=>d.swings))
    get('weekBars').innerHTML=days.map(({date,swings})=>
      '<div><b>'+swings+'</b><i class="'+(swings?'':'zero')+'" style="height:'+Math.round(68*swings/max)+'px"></i>'+
      date.toLocaleDateString(undefined,{weekday:'short'})+'</div>').join('')
  }
  function dashboard(){
    const game=games[0]
    historyButton.hidden=get('latest').hidden=!game
    get('welcome').hidden=get('emptyMatches').hidden=!!game
    get('pastDrills').hidden=true
    get('recent').hidden=get('historyLimit').hidden=!game
    if(!get('matches').hidden)activity()
    if(!game)return
    const total=game.events.length
    get('lastDate').textContent=matchDate(game)
    get('lastCount').textContent=total
    get('lastDuration').textContent=matchClock(game.duration)+' played'
    get('lastCoverage').textContent='Visible '+(game.duration?Math.round(game.tracked/game.duration*100):0)+'%'
    // Each arc is a fraction of detected movements, independent of reviewed shot labels.
    let offset=0
    get('lastMix').innerHTML=summarize(game).counts.map((n,i)=>{
      const arc=get('arc'+i),pct=total?100*n/total:0
      arc.style.strokeDasharray=(pct===100?pct:Math.max(pct*.6,pct-1))+' 100'
      arc.style.strokeDashoffset=-offset
      arc.style.display=n?'':'none'
      offset+=pct
      return '<div class="legend"><i class="tone'+i+'"></i>'+strokes[i]+'<b>'+n+'</b></div>'
    }).join('')
    const drills=[]
    get('matchList').replaceChildren(...games.map((g,index)=>{
      const detail=g.events.length+' swings · '+matchClock(g.duration)
      if(!g.reviewFirst&&g.picks?.includes('Lift recovery')){
        const {count}=RecoveryCoach.review(g.clips||[])
        const progress=count<3?count+' of 3 lifts confirmed':count+' lifts · Drill ready'
        if(!drills.length)get('nextCue').textContent=progress
        drills.push(matchLink(g,index,progress,'footwork'))
      }
      return matchLink(g,index,detail+(g.reviewFirst?' · Side view':''))
    }))
    if(!drills.length)get('nextCue').textContent='Try a footwork drill'
    get('pastDrills').hidden=!drills.length
    get('drillList').replaceChildren(...drills)
  }
  dashboard()
  const file=get('reviewFile'),status=get('reviewStatus')
  get('requestReview').onclick=()=>{
    const game=games[picker.selectedIndex]
    const request=JSON.stringify(reviewRequest(game))
    if(game.events.length>5000||request.length>2000000){
      status.textContent='Too many swings for one review. Import a shorter section.'
      return
    }
    window.VideoReview.save(request)
  }
  get('readReview').onclick=()=>file.click()
  file.onchange=async()=>{
    const game=games[picker.selectedIndex],item=file.files[0]
    file.value=''
    if(!item)return
    try{
      if(!game?.anchors||item.size>2000000)throw Error()
      const result=JSON.parse(await item.text())
      const hints=readReview(game,result)
      if(game!==games[picker.selectedIndex])return
      game.videoHints=hints
      game.videoEncoder=result.encoder
      window.clipsChanged(game)
    }catch{
      if(game===games[picker.selectedIndex])status.textContent='Choose the result JSON for this match.'
    }
  }
  function render(index){
    const game=games[index],{duration,tracked,events}=game
    const imported=Number.isFinite(game.videoStart)
    get('videoReview').hidden=!game.anchors?.length||!window.VideoReview||game.reviewFirst
    const hints=game.videoHints||[]
    const trails=game.trails||[]
    status.textContent=hints.length?
      (game.videoEncoder==='vjepa2.1-vitl-384'?'V-JEPA 2.1':'V-JEPA 2')+' · '+hints.filter(Boolean).length+
      ' suggestions for '+events.length+' swings. Check each replay before confirming.':''
    const confirmed=new Set((game.clips||[]).filter(c=>c.review).map(c=>c.index))
    get('videoHints').replaceChildren(...events.flatMap((_,i)=>{
      const h=hints[i],trail=trails[i]
      if((!h&&!trail)||confirmed.has(i))return []
      const row=document.createElement('small')
      row.textContent=matchClock(game.videoStart+events[i][0])+(h?' · Possible '+h.shot+' · '+h.why:' · Shuttle candidate · '+trail)
      return [row]
    }))
    get('sourceNote').hidden=!imported
    get('sourceNote').textContent=imported?'Video from '+matchClock(game.videoStart)+' to '+
      matchClock(game.videoStart+duration)+' · Replay times refer to the original video.':''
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
    const feet=game.footwork
    get('movementSummary').textContent=feet&&!game.reviewFirst?
      'Lateral recovery · On '+feet.returned+' of '+feet.wide+' wide swings you moved at least halfway back to your earlier position within 1.2 s.':''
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
  function open(index){
    picker.replaceChildren(...games.map((g,i)=>new Option(matchDate(g),String(i))))
    picker.selectedIndex=index
    get('home').inert=true
    render(index);panel.hidden=false;panel.scrollTop=0
  }
  picker.onchange=()=>{render(picker.selectedIndex);panel.scrollTop=0}
  historyButton.onclick=()=>open(0)
  get('closeReport').onclick=()=>{window.replays.stopPlayer();panel.hidden=true;get('home').inert=false}
  window.rallyBack=()=>{
    if(!get('live').hidden){
      if(!match||confirm('End this match and see the report?'))window.stopPractice()
    }else if(!get('options').hidden)get('cancelOptions').onclick()
    else if(!panel.hidden){
      if(get('closeReport').disabled)return true
      if(!get('screen').hidden)window.replays.stopPlayer()
      else get('closeReport').onclick()
    }else if(get('dashboard').hidden)navigate('homeTab')
    else return false
    return true
  }
  function persist(){
    try{localStorage.setItem(historyKey,JSON.stringify(games));failed=false}catch{failed=true}
    dashboard()
  }
  window.clipsChanged=game=>{
    if(!games.includes(game))return
    persist()
    if(!panel.hidden&&games[picker.selectedIndex]===game)render(picker.selectedIndex)
  }
  window.saveMatch=game=>{
    if(games.length>=10)window.replays.expire(games[9])
    games=[game,...games].slice(0,10)
    persist();open(0)
  }
  window.replays.restore(games)
}

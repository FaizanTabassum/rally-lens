// A short rolling window, shared by overlapping shots. No sound or full-match recording.
class ReplayBuffer {
  constructor(selected){
    this.selected=selected
    this.ring=[]
    this.pending=[]
  }
  frame(frame){
    this.ring=this.ring.filter(f=>frame.t-f.t<=2)
    this.ring.push(frame)
    for(const c of this.pending)if(frame.t<=c.end)c.frames.push(frame)
  }
  mark(t,at,candidates,result){
    const names=candidates.filter(k=>this.selected.includes(k))
    if(!result&&!names.length&&!this.selected.includes('All swings'))return
    this.pending.push({at,swing:t,result,names,end:t+1.5,label:names.join(' / ')||candidates[0],
      frames:this.ring.filter(f=>t-f.t<=2)})
  }
  take(t){
    const ready=this.pending.filter(c=>c.end<=t)
    this.pending=this.pending.filter(c=>c.end>t)
    return ready
  }
}
if(typeof module!=='undefined')module.exports=ReplayBuffer
else {
 const el=id=>document.getElementById(id)
 const choices=['Smash attempts','Backhands','Serves','Drops','Other swings','All swings','Drives','Pushes','Blocks','Net shots','Uncertain']
 const returns=['drive','push','block','drop','net shot','cross-net']
 const ids=choices.map((_,i)=>'pick'+i)
 let selected=['Smash attempts']
 try{selected=JSON.parse(localStorage.getItem('replayPicks')||'null')||selected}catch{}
 let sideView=false,saveSide=true
 try{
   sideView=localStorage.getItem('cameraView')==='side'
   saveSide=localStorage.getItem('saveSide')!=='no'
 }catch{}
 function showView(){
   const side=el('cameraView').value==='side'
   el('viewHint').textContent=side?'Side view · Only shots you confirm enter the shot summary.':
      'Choose replays to save. Leave all unchecked for stats only.'
   el('sidePicks').hidden=!side
   el('rearPicks').hidden=side
 }
 el('cameraView').onchange=showView
 function choose(){
   el('cameraView').value=sideView?'side':'rear'
   el('sideRecord').checked=saveSide
   ids.forEach((id,i)=>el(id).checked=selected.includes(choices[i]))
   showView()
   el('options').hidden=false
 }
 el('cancelOptions').onclick=()=>el('options').hidden=true
 el('startReplay').onclick=()=>{
   sideView=el('cameraView').value==='side'
   saveSide=el('sideRecord').checked
   selected=choices.filter((c,i)=>el(ids[i]).checked)
   try{
     localStorage.setItem('cameraView',sideView?'side':'rear')
     localStorage.setItem('saveSide',saveSide?'yes':'no')
     localStorage.setItem('replayPicks',JSON.stringify(selected))
   }catch{}
   el('options').hidden=true
   start()
 }
 let session=null,dbPromise,view=0,playback=0,activeURL,exporting=false
 function database(){
   if(!dbPromise)dbPromise=new Promise((resolve,reject)=>{
     const req=indexedDB.open('rally-clips',1)
     req.onupgradeneeded=()=>req.result.createObjectStore('clips')
     req.onsuccess=()=>resolve(req.result)
     req.onerror=()=>reject(req.error)
   })
   return dbPromise
 }
 async function query(method,key,value){
   const db=await database()
   return new Promise((resolve,reject)=>{
     const tx=db.transaction('clips',method==='get'?'readonly':'readwrite')
     const store=tx.objectStore('clips')
     const req=method==='put'?store.put(value,key):store[method](key)
     tx.oncomplete=()=>resolve(req.result)
     tx.onabort=()=>reject(tx.error)
   })
 }
 // Recover interrupted saves and remove orphaned frames after process death.
 async function restore(games){
   if(typeof indexedDB==='undefined')return
   try{
     const db=await database()
     const keys=await new Promise((resolve,reject)=>{
       const req=db.transaction('clips').objectStore('clips').getAllKeys()
       req.onsuccess=()=>resolve(req.result);req.onerror=reject
     })
     const wanted=new Set()
     for(const game of games){
       let changed=false
       for(const c of game.clips||[]){
         if(c.state==='pending'||c.state==='ready'){
           const state=keys.includes(c.id)?'ready':'failed'
           if(c.state!==state){c.state=state;changed=true}
           wanted.add(c.id)
         }
       }
       if(changed)window.clipsChanged(game)
     }
     for(const key of keys)if(!wanted.has(key)&&!session)await query('delete',key)
   }catch{}
 }
 function begin(game){
   game.reviewFirst=sideView
   game.picks=sideView?(saveSide?['All swings']:[]):selected.slice();game.clips=[]
   if(!game.picks.length)return
   const canvas=document.createElement('canvas')
   canvas.width=640;canvas.height=360
   session={game,canvas,buffer:new ReplayBuffer(game.picks),last:-Infinity,writes:[],seq:0}
 }
 function flush(s,t){
   for(const c of s.buffer.take(t)){
     const r=c.result
     const filter={smash:'Smash attempts',drop:'Drops','short serve':'Serves','long serve':'Serves',
       drive:'Drives',push:'Pushes',block:'Blocks','net shot':'Net shots','cross-net':'Net shots',
       unsure:'Uncertain'}[r?.shot||'unsure']
     if(r&&!c.names.length&&!s.game.picks.includes('All swings')&&!s.game.picks.includes(filter))continue
     const id=s.game.date+'-'+s.seq++
     const meta={id,label:c.label,at:c.at,swing:c.swing,state:'pending'}
     if(r)Object.assign(meta,{shot:r.shot||'unsure',score:r.score,index:r.index,hand:r.hand,version:r.version,trainable:!!r.seq})
     if(meta.shot==='unsure'&&r?.ranked?.length)meta.options=r.ranked
     s.game.clips.push(meta)
     s.writes.push(Promise.all(c.frames.map(async f=>({t:f.t,blob:await f.blob}))).then(async frames=>{
       frames=frames.filter(f=>f.blob)
       if(frames.length<2)throw Error('Short clip')
       await query('put',id,r?.seq?{frames,seq:r.seq}:frames)
       meta.state='ready'
     }).catch(()=>meta.state='failed'))
   }
 }
 function capture(video,t){
   const s=session
   if(!s||t-s.last<.06)return
   s.last=t
   try{
     const ctx=s.canvas.getContext('2d')
     const scale=Math.min(640/video.videoWidth,360/video.videoHeight)
     const w=video.videoWidth*scale,h=video.videoHeight*scale
     ctx.fillStyle='black';ctx.fillRect(0,0,640,360)
     ctx.drawImage(video,(640-w)/2,(360-h)/2,w,h)
     const blob=new Promise(resolve=>s.canvas.toBlob(resolve,'image/jpeg',.8)).catch(()=>null)
     s.buffer.frame({t,blob})
     flush(s,t)
   }catch{s.game.captureError=true}
 }
 function mark(t,at,detector,guess,result){
   if(!session)return
   const candidates=detector.candidates.filter(k=>k!=='Serves'||!(result?.gap<2.5))
   const extra={Serve:'Serves',Drop:'Drops',Smash:'Smash attempts'}[guess]
   if(extra&&!(extra==="Serves"&&result?.gap<2.5)&&!candidates.includes(extra))candidates.push(extra)
   session.buffer.mark(t,at,candidates,result)
 }
 function finish(game){
   const s=session;session=null
   if(!s)return
   flush(s,Infinity)
   game.clips=s.game.clips;game.picks=s.game.picks;game.captureError=s.game.captureError
   Promise.all(s.writes).then(()=>window.clipsChanged?.(game))
 }
 function stopPlayer(){
   playback++;el('screen').hidden=true
   if(activeURL)URL.revokeObjectURL(activeURL)
   activeURL=null
   for(const id of ['prevFrame','nextFrame','pauseReplay','speedReplay','jumpSwing'])el(id).onclick=null
   el('still').removeAttribute('src')
 }
 function play(frames,swing){
   el('screen').hidden=false
   let i=0,paused=false,speed=1
   const pause=el('pauseReplay'),rate=el('speedReplay')
   function show(){
     const token=++playback
     if(activeURL)URL.revokeObjectURL(activeURL)
     activeURL=URL.createObjectURL(frames[i].blob)
     el('still').src=activeURL
     const end=i===frames.length-1
     el('frameStamp').textContent=(i+1)+' / '+frames.length+' · '+(frames[i].t-frames[0].t).toFixed(2)+'s'
     pause.textContent=end?'Restart':paused?'Play':'Pause'
     rate.textContent=speed+'×'
     if(!paused&&!end)setTimeout(()=>{
       if(token===playback){i++;show()}
     },Math.max(1,(frames[i+1].t-frames[i].t)*1000/speed))
   }
   const jump=el('jumpSwing')
   jump.hidden=!Number.isFinite(swing)||swing<frames[0].t-.2||swing>frames.at(-1).t+.2
   jump.onclick=()=>{
     i=frames.reduce((best,f,j)=>Math.abs(f.t-swing)<Math.abs(frames[best].t-swing)?j:best,0)
     paused=true;show()
   }
   el('prevFrame').onclick=()=>{paused=true;i=Math.max(0,i-1);show()}
   el('nextFrame').onclick=()=>{paused=true;i=Math.min(frames.length-1,i+1);show()}
   pause.onclick=()=>{
     if(i===frames.length-1){i=0;paused=false}else paused=!paused
     show()
   }
   rate.onclick=()=>{speed=speed===1 ? .5 : speed===.5 ? .25 : 1;show()}
   show()
 }
 function data(blob){
   return new Promise((resolve,reject)=>{
     const reader=new FileReader()
     reader.onload=()=>resolve(reader.result.split(',')[1])
     reader.onerror=reject;reader.readAsDataURL(blob)
   })
 }
 async function save(frames){
   const writer=window.GalleryWriter
   if(!writer?.begin())throw Error('Gallery unavailable')
   for(const f of frames){
     if(!writer.frame(await data(f.blob),Math.round((f.t-frames[0].t)*1000)))throw Error('Invalid frame')
   }
   return new Promise((resolve,reject)=>{
     window.replayResult=ok=>{window.replayResult=null;ok?resolve():reject(Error('Export failed'))}
     if(!writer.finish())window.replayResult(false)
   })
 }
 function reviewRow(c,game,box){
   const div=document.createElement('div')
   div.className='review'
   const select=document.createElement('select')
   select.setAttribute('aria-label','Correct stroke')
   const details=window.strokeDetails||{}
   const manual=['flick serve','drive serve','defensive return','intercept','mishit','other stroke','pickup','no hit','unsure']
   for(const shot of new Set([...window.strokeWeights.labels,...manual]))select.append(new Option(shot,shot))
   select.value=c.review||c.shot
   const side=document.createElement('select')
   side.setAttribute('aria-label','Stroke side')
   for(const name of ['Side unknown','Forehand','Backhand'])side.append(new Option(name,name))
   side.value=c.side||'Side unknown'
   const ok=document.createElement('button'),note=document.createElement('span')
   ok.textContent=c.review?'Update':c.shot==='unsure'?'Submit':'Correct'
   const variation=document.createElement('select')
   variation.setAttribute('aria-label','Shot variation')
   function variants(){
     const key=Object.keys(details).find(name=>name.toLowerCase()===select.value)
     const options=details[key]||[]
     variation.replaceChildren(new Option('Variation unknown',''),...options.map(v=>new Option(v,v)))
     variation.hidden=!options.length
     variation.value=select.value===c.review&&options.includes(c.variation)?c.variation:''
   }
   variants()
   const changed=()=>{ok.textContent='Submit';note.textContent=''}
   select.onchange=()=>{variants();changed()}
   side.onchange=variation.onchange=changed
   note.textContent=c.review&&c.review!=='unsure'?'Reviewed':c.trainable?'':'Limited pose · stats only'
   if((c.review||c.shot)==='unsure'&&c.options?.length){
     const options=document.createElement('div')
     options.className='alternatives'
     options.append('Check the replay')
     for(const choice of c.options){
       if(!window.strokeWeights.labels.includes(choice.shot)||!Number.isFinite(choice.score))continue
       const button=document.createElement('button')
       button.textContent=game.reviewFirst?choice.shot:choice.shot+' · '+Math.round(choice.score*100)+'%'
       button.setAttribute('aria-label','Choose '+choice.shot+' for review')
       button.onclick=()=>{
         select.value=choice.shot;select.onchange()
         note.textContent='Tap Submit to save'
       }
       options.append(button)
     }
     box.append(options)
   }
   div.append(select,side,variation,ok,note);box.append(div)
   ok.onclick=async()=>{
     if(exporting||c.state!=='ready')return
     ok.disabled=true
     try{
       if(c.trainable){
         const data=await query('get',c.id)
         if(!data?.seq||!window.GalleryWriter.review(JSON.stringify({
           id:c.id,match:game.date,at:c.at,hand:c.hand,version:c.version,
           camera:game.reviewFirst?'side':game.reviewFirst===false?'rear':'unknown',predicted:c.shot,shot:select.value,side:side.value,variation:variation.value,seq:data.seq
         })))throw Error('Storage failed')
       }
       c.review=select.value;c.side=side.value;c.variation=variation.value
       window.clipsChanged(game)
     }catch{note.textContent='Could not save. Try again.'}
     finally{ok.disabled=false}
   }
 }
 let currentGame,tab='All'
 function render(game){
   if(currentGame!==game){currentGame=game;tab='All'}
   stopPlayer()
   const token=++view,box=el('clipList')
   box.replaceChildren()
   el('highlights').hidden=!game.picks?.length
   if(!game.picks?.length)return
   const clips=game.clips||[]
   const filters={
     All:clips,
     Uncertain:clips.filter(c=>c.state==='ready'&&(c.review||c.shot)==='unsure'),
     Returns:clips.filter(c=>returns.includes(c.review||c.shot)),
     Reviewed:clips.filter(c=>c.review&&c.review!=='unsure')
   }
   const tabs=el('clipFilters')
   tabs.hidden=!clips.length
   tabs.replaceChildren()
   for(const [key,items] of Object.entries(filters)){
     const button=document.createElement('button')
     button.textContent=key+'  '+items.length
     button.setAttribute('aria-pressed',String(tab===key))
     button.onclick=()=>{
       if(exporting||key===tab)return
       tab=key;render(game)
       el('highlights').scrollIntoView({block:'start'})
     }
     tabs.append(button)
   }
   const visible=filters[tab]
   const message=!clips.length?'No matching movements detected.':
     !visible.length?(tab==='Uncertain'?'No uncertain clips left to review.':'No clips in this view.'):
     tab==='Uncertain'?'Choose a suggestion or a different shot, then tap Submit.':
     tab==='Returns'?'Drives, pushes, blocks, drops and net shots.':
     game.reviewFirst?'Side view · Use the replay to confirm each shot.':
     'Unsaved clips stay with the last 10 matches.'
   el('clipNote').textContent=(game.captureError?'Some frames could not be captured. ':'')+message
   for(const c of visible){
     const row=document.createElement('div')
     row.className='clip'
     let armed=false
     const title=document.createElement('span')
     title.textContent=matchClock(c.at)+' · '+(c.review||c.shot||c.label)+(c.review&&c.review!=='unsure'?' · reviewed':'')+
     (c.variation?' · '+c.variation:'')+(!c.review&&c.shot!=='unsure'&&Number.isFinite(c.score)?' · '+Math.round(c.score*100)+'%':'')
     row.append(title);box.append(row)
     if(c.state!=='ready'){
       row.append({saved:'Saved to Gallery',deleted:'Deleted',pending:'Preparing…',failed:'Clip unavailable'}[c.state])
       continue
     }
     if(c.shot)reviewRow(c,game,box)
     for(const name of ['Play','Keep in Gallery','Delete']){
       const button=document.createElement('button')
       button.textContent=name;row.append(button)
       if(name==='Keep in Gallery')button.className='primary'
       button.onclick=async()=>{
         if(exporting||c.state!=='ready')return
         try{
           if(name==='Delete'){
             if(!armed){
               armed=true;button.textContent='Confirm delete'
               setTimeout(()=>{armed=false;button.textContent='Delete'},3500)
               return
             }
             stopPlayer()
             await query('delete',c.id);c.state='deleted'
           }else{
             const data=await query('get',c.id)
             const frames=data?.frames||data
             if(token!==view||c.state!=='ready')return
             if(!frames)throw Error('Missing clip')
             if(name==='Play'){play(frames,c.swing);el('screen').scrollIntoView({block:'nearest'});return}
             if(exporting)return
             exporting=true;button.textContent='Saving…'
             el('picker').disabled=el('closeReport').disabled=true
             try{await save(frames)}finally{
               exporting=false;el('picker').disabled=el('closeReport').disabled=false
             }
             c.state='saved';query('delete',c.id).catch(()=>{})
           }
           window.clipsChanged(game)
         }catch{
           button.textContent=name
           el('clipNote').textContent='Could not '+name.toLowerCase()+'. Check free space and retry. Gallery requires Android 10 or later.'
         }
       }
     }
   }
 }
 function expire(game){for(const c of game.clips||[])query('delete',c.id).catch(()=>{})}
 window.replays={restore,choose,begin,capture,mark,finish,render,expire,stopPlayer}
}

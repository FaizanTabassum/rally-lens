// Simulated WebView storage and native bridge. Device codecs still need device tests.
const vm=require('node:vm'),fs=require('node:fs'),assert=require('node:assert/strict')
const nodes={},db=new Map(),sent=[]
const element=()=>({children:[],setAttribute(){},removeAttribute(){},scrollIntoView(){},
  append(...items){this.children.push(...items)},replaceChildren(){this.children=[]},
  getContext:()=>({fillRect(){},drawImage(){}}),toBlob(fn){fn('frame')}})
const get=id=>nodes[id]??=element()
const win={strokeDetails:require('../research/review/shots.json'),strokeWeights:require('./../artifacts/mobile.json')}
const env=vm.createContext({window:win,Option:class{},matchClock:String,localStorage:{getItem(){},setItem(){}},
 document:{createElement:element,getElementById:get},setTimeout(){},start(){},
 URL:{revokeObjectURL(){},createObjectURL:()=> 'playback'},FileReader:class{readAsDataURL(blob){this.result='test,'+blob;this.onload()}},
 indexedDB:{open(){
   const r={result:{transaction(){
     const tx={objectStore:()=>({
       put(value,key){db.set(key,value);return {}},
       get(key){return {result:db.get(key)}},delete(key){db.delete(key);return {}}
     })}
     queueMicrotask(()=>tx.oncomplete())
     return tx
   }}}
   queueMicrotask(()=>r.onsuccess());return r
 }}})
for(const file of ['recovery','replay'])vm.runInContext(fs.readFileSync(__dirname+'/assets/'+file+'.js','utf8'),env)
async function test(){
 const api=win.replays,g={date:123}
 api.choose()
 assert(get('pick0').checked)
 get('saveClips').checked=false;get('saveClips').onchange()
 get('startReplay').onclick()
 const statsOnly={}
 api.begin(statsOnly)
 assert.equal(statsOnly.picks.length,0)
 api.finish(statsOnly)
 api.choose()
 assert(!get('saveClips').checked && get('pick0').checked)
 get('saveClips').checked=true;get('saveClips').onchange()
 get('startReplay').onclick()
 api.begin(g)
 for(let i=0;i<50;i++){
   api.capture({videoWidth:640,videoHeight:360},i/10)
   if(i===20||i===35)api.mark(i/10,i/10,{candidates:['Smash attempts']})
 }
 const ready=new Promise(resolve=>win.clipsChanged=resolve)
 api.finish(g)
 await ready
 assert.equal(db.size,2)
 win.clipsChanged=api.render
 api.render(g)
 const row=i=>get('clipList').children[i].children
 g.videoStart=63;api.render(g)
 assert.match(row(0)[0].textContent,/^65 · /,"use original video time in clip title")
 delete g.videoStart;api.render(g)
 assert.match(row(0)[0].textContent,/^2 · /)
 await row(0)[1].onclick()
 assert.equal(get('still').src,'playback')
 get('jumpSwing').onclick()
 assert.match(get('frameStamp').textContent,/^21 .*2.00s/)
 assert.equal(get('pauseReplay').textContent,'Play')
 await row(0)[1].onclick()
 get('nextFrame').onclick()
 assert.match(get('frameStamp').textContent,/^2 /)
 get('prevFrame').onclick()
 assert.match(get('frameStamp').textContent,/^1 /)
 get('speedReplay').onclick()
 assert.equal(get('speedReplay').textContent,'0.5×')
 let success=false
 win.GalleryWriter={begin:()=>true,frame:(b,t)=>{sent.push(t);return b==='frame'},finish:()=>{
   queueMicrotask(()=>win.replayResult(success));return true
 }}
 await row(0)[2].onclick()
 assert.equal(db.size,2);assert.equal(g.clips[0].state,'ready')
 success=true
 await row(0)[2].onclick()
 assert.equal(g.clips[0].state,'saved')
 assert.equal(sent[0],0);assert.equal(sent.at(-1),3500)
 await row(1)[3].onclick()
 assert.equal(g.clips[1].state,'ready')
 await row(1)[3].onclick()
 assert.equal(g.clips[1].state,'deleted')
 assert.equal(db.size,0)
 const game={date:1700000000000}
 api.begin(game)
 const seq=Array.from({length:12},()=>Array(24).fill(.1))
 for(let i=0;i<40;i++){
   api.capture({videoWidth:640,videoHeight:360},i/10)
   if(i===16)api.mark(1.6,1.6,{candidates:['Other swings']},null,
      {index:0,shot:'smash',seq,hand:'right',version:'test'})
 }
 const done=new Promise(resolve=>win.clipsChanged=resolve)
 api.finish(game);await done;api.render(game)
 assert.equal(game.clips.length,1)
 let saved
 win.GalleryWriter.review=payload=>{saved=JSON.parse(payload);return true}
 win.clipsChanged=api.render
 row(1)[0].value='clear';row(1)[1].value='Forehand'
 row(1)[0].onchange()
 assert.equal(row(1)[2].hidden,false)
 row(1)[2].value='High defensive'
 await row(1)[3].onclick()
 assert.equal(saved.variation,'High defensive')
 row(1)[0].value='flick serve';row(1)[0].onchange()
 assert.equal(row(1)[2].value,'')
 assert.equal(row(1)[2].hidden,true)
 assert.equal(saved.shot,'clear');assert.equal(saved.side,'Forehand')
 assert.deepEqual(saved.seq,seq);assert(!('frames' in saved))
 assert.equal(game.clips[0].review,'clear')
 // When a swing is upgraded after the trigger, the pending replay sees
 // the final decision even with only the smash filter selected.
 const delayed={date:1700000000004,estimate:()=> 'possible smash'}
 api.begin(delayed)
 const attempt={index:0,shot:'unsure',hand:'right'}
 for(let i=0;i<36;i++){
   api.capture({videoWidth:640,videoHeight:360},i/10)
   if(i===14)api.mark(1.4,1.4,{candidates:['Other swings']},null,attempt)
   if(i===16)attempt.possibleSmash=true
 }
 const flushed=new Promise(resolve=>win.clipsChanged=resolve)
 api.finish(delayed);await flushed;api.render(delayed)
 assert.equal(delayed.clips.length,1)
 assert.match(row(0)[0].textContent,/possible smash/)
 assert(get('clipFilters').children.some(b=>b.textContent.startsWith('Smashes')))
 delayed.clips[0].review='drop'
 api.render(delayed)
 assert.doesNotMatch(row(0)[0].textContent,/smash/)
 assert(!get('clipFilters').children.some(b=>b.textContent.startsWith('Smashes')))
 // Selecting a suggestion never commits a label or writes training data.
 api.choose()
 get('cameraView').value='side';get('cameraView').onchange()
 assert(get('rearPicks').hidden)
 get('startReplay').onclick()
 const sideGame={date:1700000000001}
 api.begin(sideGame)
 assert(sideGame.reviewFirst)
 assert.equal(sideGame.picks.join(','),'All swings')
 for(let i=0;i<40;i++){
   api.capture({videoWidth:640,videoHeight:360},i/10)
   if(i===14)api.mark(1.4,.4,{candidates:['Other swings']},null,
     {index:0,shot:'unsure',seq,hand:'right',version:'test',ranked:[{shot:'drive',score:.4},{shot:'push',score:.3}]})
 }
 const written=new Promise(resolve=>win.clipsChanged=resolve)
 api.finish(sideGame);await written;api.render(sideGame)
 win.clipsChanged=api.render
 get('clipFilters').children[1].onclick()
 assert.equal(row(1)[2].textContent,'push')
 row(1)[2].onclick()
 assert.equal(row(2)[0].value,'push')
 assert.equal(saved.shot,'clear')
 assert(!sideGame.clips[0].review)
 await row(2)[3].onclick()
 assert.equal(saved.shot,'push')
 assert.equal(saved.camera,'side')
 assert.equal(saved.predicted,'unsure')
 assert.equal(get('clipList').children.length,0)
 get('clipFilters').children[3].onclick()
 assert.equal(row(1)[0].value,'push')
 api.choose();get('saveClips').checked=false;get('startReplay').onclick()
 const stats={}
 api.begin(stats)
 assert.equal(stats.picks.length,0)
 api.finish(stats)
 api.choose()
 get('cameraView').value='rear';get('cameraView').onchange()
 assert(get('pick0').checked)
 assert(!get('pick5').checked)
 assert(!get('saveClips').checked && get('rearPicks').hidden)
 get('saveClips').checked=true;get('saveClips').onchange()
 assert(!get('rearPicks').hidden)
 get('pick0').checked=false;get('pick0').onchange()
 assert(get('startReplay').disabled)
 get('pick8').checked=true;get('pick8').onchange()
 assert(!get('startReplay').disabled)
 get('startReplay').onclick()
 const onlyBlock={date:1700000000002}
 api.begin(onlyBlock)
 for(let i=0;i<40;i++){
   api.capture({videoWidth:640,videoHeight:360},i/10)
   if(i===14||i===20)api.mark(i/10,i/10,{candidates:['Other swings']},null,
      {index:i,shot:i===14?'block':'drive',seq})
 }
 const doneBlock=new Promise(resolve=>win.clipsChanged=resolve)
 api.finish(onlyBlock);await doneBlock
 assert.equal(onlyBlock.clips.length,1)
 assert.equal(onlyBlock.clips[0].shot,'block')
 // A delayed recovery can save a clip on its own. Predictions cannot unlock advice.
 api.choose();get('pick8').checked=false;get('pick11').checked=true
 get('startReplay').onclick()
 const practice={date:1700000000003}
 api.begin(practice)
 const results=[]
 for(let i=0;i<180;i++){
   api.capture({videoWidth:640,videoHeight:360},i/10)
   if(i%40===20){
     const r={index:results.length,shot:'lift'}
     results.push(r);api.mark(i/10,i/10,{candidates:['Other swings']},null,r)
   }
   if(i%40===32&&i<150)results.at(-1).recovery={selection:1,halfMs:i===32?800:null,narrowMs:400}
 }
 const doneCoach=new Promise(resolve=>win.clipsChanged=resolve)
 api.finish(practice);await doneCoach
 assert.equal(practice.clips.length,3)
 win.clipsChanged=api.render
 api.render(practice)
 assert.match(get('recoveryTitle').textContent,/0 of 3/)
 get('recoveryOpen').onclick()
 assert.match(get('clipList').children[1].textContent,/0.80 s/)
 for(const i of [2,5,8])await row(i)[3].onclick()
 assert.match(get('recoveryTitle').textContent,/1 of 3 lifts/)
 assert.match(get('recoveryCue').textContent,/six lifts/)
 row(2)[0].value='no hit';await row(2)[3].onclick()
 assert.match(get('recoveryTitle').textContent,/2 of 3/)
 assert(!get('recoveryCue').textContent.includes('six lifts'))
 api.render(sideGame)
 assert(get('recovery').hidden)
 console.log('Opt-in coaching, review, retraction and side-view isolation passed')
 console.log('Camera view, replay filters, alternatives and manual submission passed')
 console.log('Mobile label and pose-only review passed')
 console.log('Replay storage, playback, export failure/retry and confirmed deletion passed')
}
test().catch(err=>{console.error(err);process.exitCode=1})

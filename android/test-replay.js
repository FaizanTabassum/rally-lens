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
vm.runInContext(fs.readFileSync(__dirname+'/assets/replay.js','utf8'),env)
async function test(){
 const api=win.replays,g={date:123}
 api.choose()
 assert(get('pick0').checked)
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
 await row(0)[1].onclick()
 assert.equal(get('still').src,'playback')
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
 console.log('Mobile label and pose-only review passed')
 console.log('Replay storage, playback, export failure/retry and confirmed deletion passed')
}
test().catch(err=>{console.error(err);process.exitCode=1})

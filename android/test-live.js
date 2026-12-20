const assert=require('node:assert/strict')
const Lock=require('./assets/target'),Detector=require('./assets/motion')
function player(x,wx=0,wy=0,left=false){
  const p=Array.from({length:33},()=>({x,y:.5,visibility:1}))
  p[11].x-=.08;p[12].x+=.08
  p[23].y=p[24].y=.7
  p[left?15:16]={x:x+wx*.16,y:.5+wy*.16,visibility:1}
  return p
}
const l=new Lock(),a=player(.3),b=player(.7),c=player(1.1),d=player(1.5)
assert.equal(l.update([a,b,c,d],0,1),undefined)
assert(l.select(.3,.6))
assert.equal(l.update([d,c,b,a],.1,1),a)
assert.equal(l.update([b],.2,1),undefined)
assert.equal(l.update([b,a],.3,1),a)
assert.equal(l.update([a,player(.35)],.4,1),undefined)
assert(l.lost)
assert.equal(l.update([b],.5,1),undefined)
assert(l.select(.7,.6))
assert.equal(l.update([b],1.3,1),undefined)

const far=new Lock(),small=player(.5)
small[23].y=small[24].y=.64
small[29].y=small[30].y=small[31].y=small[32].y=.87
far.focusAt(1.75,.01,1280,720)
assert.deepEqual(far.area,{left:956,top:0,side:324,width:1280,height:720})
const pixels=new Uint8ClampedArray(324*324*4)
for(let y=270;y<294;y++)for(let x=150;x<175;x++)pixels[4*(324*y+x)]=180
const centre=[1118/720,.57*324/720]
far.update([small],0,1280/720,pixels)
assert(far.inFocus(...centre))
assert(!far.inFocus(.4,.5))
assert(!far.select(.5,.57))
assert(far.select(...centre))
assert(far.redShoes)
const mapped=far.update([small],.07,1280/720,pixels)
assert.equal(mapped[0].x,1118/1280)
assert.equal(mapped[0].y,162/720)
assert.equal(small[0].x,.5)
const plain=new Uint8ClampedArray(pixels.length)
assert.equal(far.update([small],.14,1280/720,plain),undefined)
assert(far.update([small],.21,1280/720,pixels))
assert.equal(far.update([small],.4,1280/720,plain),undefined)
assert.equal(far.update([small],.9,1280/720,plain),undefined)
assert(far.lost)
assert(far.select(...centre))
assert(!far.redShoes)
assert(far.update([small],1,1280/720,plain))
far.clear()
assert.equal(far.area,null)

// A distant player can outrun the location gate. Require consecutive,
// unambiguous footwear matches and discard the old velocity on recovery.
{
 const lock=new Lock(),moved=small.map(q=>({...q,x:q.x+.17}))
 const shoe=new Uint8ClampedArray(pixels.length)
 for(let y=270;y<294;y++)for(let x=205;x<230;x++)shoe[4*(324*y+x)]=180
 lock.focusAt(1.75,.01,1280,720)
 lock.update([small],0,1280/720,pixels)
 assert(lock.select(...centre))
 const sample=(t,poses=[moved],buf=shoe)=>lock.update(poses,t,1280/720,buf)
 assert.equal(sample(.033),undefined)
 assert.equal(sample(.067,[moved,moved]),undefined,'two shoe matches')
 assert.equal(sample(.10),undefined)
 assert.equal(sample(.133,[moved],plain),undefined,'shoe evidence disappeared')
 assert.equal(sample(.167),undefined)
 assert(sample(.20))
 assert(lock.recovered)
 assert.equal(lock.target.vx,0)
 assert(sample(.233))
 assert(!lock.recovered)
 assert.equal(sample(.9),undefined)
 assert(lock.lost)
}
for(const left of [false,true]){
 const det=new Detector()
 const step=(t,x,y)=>{
   const p=player(.5,left?-x:x,y,left)
   p[left?13:14].visibility=.1
   return det.update(t,p,left?'left':'right',1)
 }
 step(0,0,-1)
 assert.equal(step(.15,0,.1),'Smash attempts')
 assert.equal(step(.25,0,-1),undefined)
 step(.55,-.65,0)
 assert.equal(step(.72,.65,0),'Backhands')
 step(1.1,0,0)
 assert.equal(step(1.31,1.2,0),'Other swings')
 step(1.9,0,-1)
 assert.equal(step(2.5,0,.1),undefined)
}
console.log('Lock and repeated swing tests passed')

// Reuse a 324 px crop at an offset from the camera origin, as in the live view.
const area={left:478,top:198,width:1280,height:720,side:324}
function patchAt(x,y=162,size=5){
  const rgba=new Uint8ClampedArray(324*324*4)
  for(let j=y;j<y+size;j++)for(let i=x;i<x+size;i++)
    rgba.set([210,230,50,255],4*(324*j+i))
  return rgba
}
for(const hand of ['left','right']){
  const det=new Detector(),sign=hand==='right'?1:-1
  function step(t,travel,pixels=plain,flip=false){
    const p=player(.5)
    p[11].x=.5+(flip ? .015 : -.015);p[12].x=1-p[11].x
    p[23].y=p[24].y=.575
    p[hand==='right'?16:15].x+=sign*travel*.06*720/1280
    return det.update(t,p,hand,1280/720,area,pixels)
  }
  for(const spot of [plain,patchAt(125),patchAt(125,140,40),patchAt(2,2)]){
    det.reset()
    step(0,0,spot);step(.07,0,spot)
    assert.equal(step(.14,.3,spot),undefined)
  }
  det.reset()
  step(0,0,patchAt(125));step(.07,0,patchAt(145))
  assert.equal(step(.14,0,patchAt(125)),undefined,'colour alone')
  det.reset()
  step(0,0,patchAt(125));step(.07,0,patchAt(145))
  assert.equal(step(.14,.3,patchAt(125)),'Other swings')
  det.reset()
  step(0,-.6)
  assert.equal(step(.1,.6,plain,true),undefined,'shoulder swap')
  det.reset()
  step(0,0);assert.equal(step(.1,1.2),'Other swings')
  det.reset(true)
  assert.equal(det.history.length,0)
  step(.36,1.2)
  assert.equal(step(.5,0),undefined,'follow-through')
  step(.7,0);assert.equal(step(.83,1.2),'Other swings')
  step(1.10,0,patchAt(125));step(1.17,0,patchAt(145))
  assert.equal(step(1.24,.3,patchAt(125)),'Other swings','quick return')
  det.reset()
  step(1.3,0);assert.equal(step(1.4,1.2),'Other swings','new player')
}
console.log('Focused swing timing, mirrored hands, colour checks and follow-through passed')
for(const hand of ['left','right']){
 // A quick upward release may hide the racket wrist for the whole serve.
 function compact(hz,move=true,rising=true){
  const det=new Detector()
  let result
  for(let i=0;i<3;i++){
   const p=player(.5)
   p[23].y=p[24].y=.575
   p[hand==='right'?16:15].visibility=.15
   if(i===2&&move)p[hand==='right'?15:16].x+=.012
   result=det.update(i/hz,p,hand,1280/720,area,
     patchAt([142,145,178][i],[190,199,rising?176:210][i]))
  }
  if(result)assert(det.candidates.includes('Serves'))
  return result
 }
 for(const hz of [15,30]){
  assert.equal(compact(hz),'Other swings')
  assert.equal(compact(hz,false),undefined,'stationary free hand')
  assert.equal(compact(hz,true,false),undefined,'falling shuttle')
 }
 assert.equal(compact(5),undefined,'gap too long')
}
console.log('Fast recovery and compact serves at 15 and 30 Hz passed')
// After duplicate poses, matching shoes alone cannot override a conflicting shirt.
{
 const lock=new Lock()
 function kit(rgb){
   const buf=pixels.slice()
   for(let y=170;y<200;y++)for(let x=145;x<180;x++)buf.set(rgb,4*(324*y+x))
   return buf
 }
 const blue=kit([35,54,110,255]),red=kit([150,20,30,255])
 const step=(t,people=[small],buf=blue)=>lock.update(people,t,1280/720,buf)
 lock.focusAt(1.75,.01,1280,720)
 step(0)
 assert(lock.select(...centre))
 assert.equal(step(.03,[small,small]),undefined)
 assert(lock.crossing&&!lock.lost)
 assert.equal(step(.07),undefined)
 assert.equal(step(.10,[small],red),undefined)
 assert.equal(step(.13),undefined)
 assert(step(.17))
 assert(lock.recovered&&!lock.crossing)
 assert.equal(step(.2,[small,small]),undefined)
 assert.equal(step(.86),undefined)
 assert(lock.lost)
}
{
 const det=new Detector(),p=player(.5)
 p[23].y=p[24].y=.575
 const step=(t,buf)=>det.update(t,p,'right',1280/720,area,buf)
 const patches=x=>{
   const buf=patchAt(200,140,40)
   for(let i=0;i<5;i++)for(let j=0;j<5;j++)buf.set([210,230,50,255],4*((135+i)*324+x+j))
   return buf
 }
 step(0,patches(105));step(.03,patches(105))
 assert.equal(det.trail.length,0,'static patch')
 assert.equal(step(.07,patches(125)),undefined,'moving colour without a swing')
 assert.equal(det.trail.length,3)
 assert.equal(Math.round(det.trail.at(-1).x*720),area.left+127,'ignore the large patch')
 assert.equal(Math.round(det.trail.at(-1).y*720),area.top+137)
 step(.10,patchAt(280,135))
 assert.equal(det.trail.length,0,'disconnected object')
 step(.3,patchAt(260,135))
 assert.equal(det.trail.length,0,'stale observation')
 step(.34,patchAt(240,135))
 assert.equal(det.trail.length,2)
 step(.37,plain)
 assert.equal(det.trail.length,0,'no extrapolation')
 det.reset(true)
 assert.equal(det.trail.length,0)
}
for(const hand of ['left','right']){
 const det=new Detector()
 function step(t,x,y,buf){
   const p=player(.5)
   p[23].y=p[24].y=.575
   const w=p[hand==='right'?16:15]
   w.x+=x*.06*720/1280;w.y+=y*.06
   return det.update(t,p,hand,1280/720,area,buf)
 }
 step(0,0,.5,plain)
 assert.equal(step(.18,1,-.4,patchAt(200,85)),'Other swings')
 assert(det.candidates.includes('Smash attempts'),'high shuttle offers overhead review')
 det.reset()
 step(0,0,.5,plain)
 step(.18,1,-.4,plain)
 assert(!det.candidates.includes('Smash attempts'),'insufficient overhead evidence')
}
// A fast pass by the extended visible hand needs a lunge and a hidden wrist.
for(const hz of [15,30])for(const moving of [true,false]){
 const det=new Detector()
 let result
 for(let i=0;i<3;i++){
   const x=.5+(moving?i*.005:0),p=player(x)
   p[23].y=p[24].y=.575
   p[15].x=x-.04
   p[16].visibility=.2
   result=det.update(i/hz,p,'right',1280/720,area,patchAt(90+28*i,179-22*i))
 }
 assert.equal(result,moving?'Other swings':undefined)
}
console.log('Focused crossing, shirt conflict, shuttle trail, reach and overhead replay tests passed')
const {Match,summarize,recentActivity}=require('./assets/report')
const game=new Match(20)
game.frame(20,true,'Smash attempts')
game.frame(20.2,false,'Other swings')
game.frame(30,true,'Backhands')
game.frame(30.2,true,'Other swings')
game.frame(40,true,'Backhands')
const result=JSON.parse(JSON.stringify(game.finish(40)))
assert.deepEqual(summarize(result).bins,[[1,0,0],[0,2,1]])
assert.equal(summarize(result).peak,3)
assert.deepEqual(Object.values(game.counts),[1,2,1])
assert(result.tracked<1)
assert.equal(summarize(new Match(0).finish(0)).peak,0)
assert.equal(summarize(game.finish(7220)).bins.length,18)
console.log('Match timing, lost lock, interval boundaries, history data and empty report passed')

// A diagonal overhead can land entirely between two decoded images. At a lower
// sample rate the swing itself can also fire one frame before the elbow drops.
for(const left of [false,true]){
 const det=new Detector()
 const step=(t,x,y)=>det.update(t,player(.5,left?-x:x,y,left),left?'left':'right',1)
 step(0,-.3,-.7)
 assert(step(.13,1.05,.26))
 assert(det.candidates.includes('Smash attempts'))
 det.reset()
 step(0,-.7,-.85)
 const early=step(.1,.87,-.19)
 assert(early&&early!=='Smash attempts')
 assert(!det.candidates.includes('Smash attempts'))
 assert.equal(step(.2,.53,.71),undefined)
 assert(det.followThrough)
 const match=new Match(0)
 match.frame(.1,true,early)
 const r={index:0,shot:'unsure',recovery:{halfMs:480}}
 match.results.push(r)
 assert(!match.suggestSmash({...r}))
 assert(match.suggestSmash(r))
 assert(!match.suggestSmash(r))
 assert.deepEqual(Object.values(match.counts),[1,0,0])
 const saved=match.finish(2)
 assert.deepEqual(saved.events,[[.1,0]])
 assert.deepEqual(saved.shots,['possible smash'])
 assert.deepEqual(saved.footwork,{wide:1,returned:1})
 r.shot='clear'
 assert.equal(match.estimate(r),'smash or clear?')
 match.reviewFirst=true
 assert.equal(match.estimate(r),'unsure')
 det.reset()
 step(0,-.7,-.85);step(.1,.87,-.19);det.reset(true);step(.2,.53,.71)
 assert(!det.followThrough,'never combine strokes across an identity gap')
}
{
 const match=new Match(0)
 const r={shot:'unsure',serveMotion:true,gap:4,ranked:[{shot:'long serve',score:.54}]}
 assert.equal(match.estimate(r),'possible serve')
 assert.equal(match.estimate({...r,gap:1}),'unsure')
 assert.equal(match.estimate({...r,serveMotion:false}),'unsure')
 const det=new Detector()
 det.update(0,player(.5,0,1),'right',1)
 assert.equal(det.update(.08,player(.5,1.5,3.1),'right',1),undefined,'unreachable wrist during a crossing')
}
console.log('Early triggers, follow-through, shot uncertainty and recovery summaries passed')
// Load the WebView scripts together, then reopen with only persisted data.
const fs=require('node:fs'),vm=require('node:vm'),storage=new Map()
function boot(){
  const nodes={}
  const node=id=>nodes[id]??={style:{},hidden:['live','options','screen','report','matches','coaching'].includes(id),setAttribute(k,v){this[k]=v},getContext:()=>({clearRect(){}}),pause(){},load(){},
    removeAttribute(){},replaceChildren(...children){this.children=children}}
  const env=vm.createContext({window:{},document:{createElement:()=>({}),getElementById:node,querySelector:s=>node(s.replace(/^#/,''))},
    Option:class{},localStorage:{getItem:k=>storage.get(k),setItem:(k,v)=>storage.set(k,v)},
    performance:{now:()=>20000},cancelAnimationFrame(){}})
  const html=fs.readFileSync(__dirname+'/assets/camera.html','utf8')
  for(const [,src] of html.matchAll(/<script src="([^"]+)"/g)){
    vm.runInContext(src==='weights.js'?'window.strokeWeights='+fs.readFileSync(__dirname+'/../artifacts/mobile.json','utf8'):fs.readFileSync(__dirname+'/assets/'+src,'utf8'),env)
  }
  return {nodes,env}
}
// An unnumbered tap focuses the pose input. A second tap starts the match.
const focused=boot(),screen=focused.nodes.canvas
const patch={width:0,height:0,getContext:()=>({canvas:patch,drawImage(){},getImageData:()=>({data:pixels})})}
focused.env.document.createElement=()=>patch.width?{}:patch
focused.env.window.saveMatch=()=>{}
Object.assign(focused.nodes.video,{videoWidth:1280,videoHeight:720})
Object.assign(screen,{width:1280,height:720,getBoundingClientRect:()=>({left:0,top:0,width:640,height:400})})
const runFocused=code=>vm.runInContext(code,focused.env)
const arcs=[]
runFocused('Object.assign(ctx,{beginPath(){},moveTo(){},lineTo(){},stroke(){}})')
focused.env.arc=(x,y)=>arcs.push([x,y])
runFocused('ctx.arc=arc;drawShuttle([]);drawShuttle([{x:1,y:.25},{x:1.25,y:.5}])')
assert.deepEqual(arcs,[[900,360]],'path coordinates use frame heights, including the crop offset')
runFocused('stream={getTracks:()=>[]}')
screen.onclick({clientX:500,clientY:5})
assert.equal(runFocused('lock.area'),null)
screen.onclick({clientX:500,clientY:180})
assert.equal(runFocused('match'),null)
assert.equal(patch.width,324)
focused.env.engine={detectForVideo:input=>{
  assert.equal(input,patch)
  return {landmarks:[small]}
}}
runFocused('trackFrame(engine,.1)')
screen.onclick({clientX:500,clientY:209})
assert(runFocused('match && lock.redShoes'))
const frame=runFocused('trackFrame(engine,.2)')
assert.equal(frame.pose[0].x,1000/1280)
assert.equal(frame.pixels,pixels)
screen.onclick({clientX:20,clientY:180})
assert(runFocused('match && lock.area && lock.identity && lock.target'),'an accidental tap cannot change player')
focused.nodes.changePlayer.onclick()
assert(runFocused('match && !lock.area && !lock.target'))
runFocused('stopPractice()')
assert(runFocused('!detail && !match'))
console.log('Distant player focus, shoe visibility and reset passed')
const today=new Date(2026,0,3,10)
const session=(day,n)=>({date:+new Date(2026,0,day,23,59),events:Array(n),duration:60})
const week=recentActivity([session(3,4),session(3,2),session(-3,3),session(-4,8)],today)
assert.deepEqual(week.days.map(d=>d.swings),[3,0,0,0,0,0,6])
assert.equal(week.count,3)
assert.equal(week.duration,180)
assert.equal(recentActivity([],today).count,0)
const first=boot()
first.nodes.matchesTab.onclick()
assert(first.nodes.activity.hidden)
first.nodes.homeTab.onclick()
vm.runInContext("match=new Match(0);match.frame(1,true,'Backhands');stopPractice()",first.env)
assert.match(first.nodes.metrics.innerHTML,/Swings<\/small><strong>1</)
const next=boot()
next.nodes.matchesTab.onclick()
assert(!next.nodes.activity.hidden)
assert.match(next.nodes.weekTotal.textContent,/0:20 played · 1 match$/)
next.nodes.homeTab.onclick()
next.nodes.historyBtn.onclick()
assert.equal(next.nodes.bars.innerHTML,first.nodes.bars.innerHTML)
assert.equal(next.nodes.metrics.innerHTML,first.nodes.metrics.innerHTML)
for(let i=0;i<11;i++)next.env.window.saveMatch(new Match(0).finish(40))
assert.equal(next.nodes.picker.children.length,10)
console.log('WebView script integration, report reload and history cap passed')
vm.runInContext("live(true);tracking('Tracking');tracking('Paused')",next.env)
assert.equal(next.nodes.tracking.className,'paused')
assert(next.nodes.home.hidden && next.nodes.video.hidden && !next.nodes.live.hidden)
vm.runInContext('stopPractice()',next.env)
assert(!next.nodes.home.hidden && next.nodes.live.hidden)
assert.equal(next.nodes.tracking.textContent,'Setup')
const ReplayBuffer=require('./assets/replay')
const buffer=new ReplayBuffer(['Smash attempts','Serves'])
for(let i=0;i<=50;i++){
  buffer.frame({t:i/10})
  if(i===15)buffer.mark(1.5,1.5,['Backhands'])
  if(i===30)buffer.mark(3,3,['Smash attempts','Drops'])
  if(i===37)buffer.mark(3.7,3.7,['Other swings','Serves'])
}
assert.equal(buffer.take(4.49).length,0)
const [smash]=buffer.take(4.5)
assert.equal(smash.label,'Smash attempts')
assert.equal(smash.frames[0].t,1)
assert.equal(smash.frames.at(-1).t,4.5)
const [serve]=buffer.take(Infinity)
assert.equal(serve.label,'Serves')
assert.equal(serve.frames.at(-1).t,5)
const all=new ReplayBuffer(['All swings'])
all.mark(1,1,['Other swings'])
assert.equal(all.take(Infinity).length,1)
assert.equal(buffer.pending.length,0)
const actions=new Detector()
actions.update(0,player(.5,0,1),'right',1)
actions.update(.15,player(.5,1.1,.7),'right',1)
assert(actions.candidates.includes('Serves'))
actions.update(.8,player(.5,0,-1),'right',1)
actions.update(.98,player(.5,0,.15),'right',1)
assert(actions.candidates.includes('Drops'))
console.log('Replay filters, overlap, pre-roll, early finish and movement candidates passed')
const Net=require('./assets/classify')
const net=new Net(require('../artifacts/mobile.json'))
for(let i=0;i<=10;i++)net.observe(i/10,player(.4+i/100),1)
const seq=net.sequence(.5)
assert.equal(seq.length,12)
assert.equal(seq[0].length,24)
assert(seq.flat().every(Number.isFinite))
const result9={gap:1}
net.waiting.push({t:.5,result:result9})
net.predict=()=>({shot:'long serve',ranked:[{shot:'long serve'},{shot:'lift'}]})
net.step(1)
assert.equal(result9.shot,'unsure')
assert.deepEqual(result9.ranked,[{shot:'lift'}])
const reviewFirst={gap:Infinity,reviewFirst:true}
net.waiting.push({t:.5,result:reviewFirst})
net.step(1)
assert.equal(reviewFirst.shot,'unsure')
assert.equal(reviewFirst.ranked[0].shot,'long serve')
assert.throws(()=>new Net({kind:'strokes',models:[{kind:'graph'}]}),/Incompatible/)
net.clear()
assert.equal(net.sequence(.5),undefined)
console.log('Skeleton extraction and rapid exchange serve suppression passed')
// A compact waist-height release needs a stable stance and a rally break.
for(const moving of [true,false]){
 const service=new Detector()
 for(let i=0;i<=4;i++)service.update(i/15,player(moving ? .22 : .5,0,1.32),'right',1)
 const signal=service.update(5/15,player(.5,0,.78),'right',1)
 assert.equal(signal,moving?undefined:'Other swings')
 assert.equal(service.candidates.includes('Serves'),!moving)
}
const loadUp=new Detector()
loadUp.update(0,player(.5,0,1),'right',1)
assert.equal(loadUp.update(.22,player(.5,0,-.15),'right',1),undefined)
loadUp.update(.29,player(.5,.8,-.8),'right',1)
assert(loadUp.candidates.includes('Smash attempts'))
assert(!loadUp.candidates.includes('Serves'))
console.log('Compact serve and overhead preparation tests passed')

vm.runInContext('net.waiting.push({t:1,result:{}});lock.target={t:1};pauseTracking(1.08)',next.env)
assert.equal(vm.runInContext('net.waiting.length',next.env),1)
vm.runInContext('pauseTracking(1.3)',next.env)
assert.equal(vm.runInContext('net.waiting.length',next.env),0)
vm.runInContext('net.waiting.push({t:2,result:{}});lock.clear();pauseTracking(2.01)',next.env)
assert.equal(vm.runInContext('net.waiting.length',next.env),0)

// Keep the selected number through detector reordering, a long absence, a
// teammate standing at the last location and a return elsewhere on court.
{
 const lock=new Lock(),navy=[25,45,100],gold=[230,170,30]
 const kit=(...parts)=>{
   const data=new Uint8ClampedArray(100*100*4)
   for(const [x,rgb] of parts)for(let y=0;y<100;y++)for(let i=x-8;i<x+8;i++)data.set([...rgb,255],(y*100+i)*4)
   return {width:100,height:100,data}
 }
 const see=(t,people,view)=>lock.update(people,t,1,null,view)
 const team=kit([30,navy],[70,gold])
 see(0,[a,b],team)
 see(.04,[b,a],team)
 assert.deepEqual(lock.people.map(q=>q.number),[2,1])
 assert(lock.select(.3,.6));assert.equal(lock.identity.number,1)
 assert.equal(see(.1,[a,b],team),a)
 assert.equal(see(.2,[a],kit([30,gold])),undefined)
 see(.85,[])
 assert(lock.lost&&lock.identity&&!lock.target)
 for(const t of [3,3.1,3.2,3.3])assert.equal(see(t,[a],kit([30,gold])),undefined)
 for(const t of [5,5.1,5.2])assert.equal(see(t,[a,b],kit([30,navy],[70,navy])),undefined)
 const swapped=kit([70,navy],[30,gold])
 assert.equal(see(18,[a,b],swapped),undefined)
 assert.equal(see(18.1,[b,a],swapped),undefined)
 assert.equal(see(18.2,[a,b],swapped),b)
 assert(lock.recovered&&!lock.lost)
 assert.equal(lock.target.number,1)
 assert.equal(lock.target.vx,0)
 lock.resize(1920,1080)
 assert(lock.identity&&!lock.target)
 see(19,[b],swapped);see(19.1,[b],swapped)
 assert.equal(see(19.2,[b],swapped),b)
 lock.clear()
 assert(!lock.identity&&!lock.target)
 const alike=kit([30,navy],[70,navy])
 see(20,[a,b],alike);lock.select(.3,.6)
 see(22,[])
 for(const t of [23,23.1,23.2,23.3])assert.equal(see(t,[b],alike),undefined)
 assert(!lock.target,'lookalike teammate must not inherit the badge')
}
console.log('Stable numbers, re-entry, off-screen substitution and ambiguity passed')
{
 const lock=new Lock(),p=player(.5)
 for(const k of [29,30,31,32])p[k].y=.89
 const frame=(t,rgb,red)=>{
   const data=new Uint8ClampedArray(100*100*4)
   for(let i=0;i<10000;i++)data.set([...(red&&i>8100?[190,40,40]:rgb),255],4*i)
   return lock.update([p],t,1,null,{data,width:100,height:100})
 }
 const light=[127,121,129],dark=[38,49,81]
 frame(0,light,true)
 assert(lock.select(.5,.6)&&lock.identity.footwear)
 assert.equal(frame(.26,light,true),p,'a busy decoder does not force a new selection')
 assert.equal(frame(.37,light,false),p,'brief occlusion at the feet')
 lock.update([],1.2,1)
 assert.equal(frame(1.3,dark,false),undefined)
 assert.equal(frame(1.4,dark,true),undefined)
 assert.equal(frame(1.5,dark,true),undefined)
 assert.equal(frame(1.6,dark,true),p)
 assert.equal(lock.target.number,1)
 assert(!lock.follow(1280,720),'near players remain in the full frame')
 const far=new Lock()
 const small=player(.5)
 small[23].y=small[24].y=.56
 far.update([small],0,16/9)
 assert(far.select(8/9,.53))
 assert(far.follow(1280,720))
 const at=far.area.left
 assert(!far.follow(1280,720))
 far.target.x+=.16
 assert(far.follow(1280,720)&&far.area.left>at)
 assert.equal(far.target.number,1)
}
console.log('Full-court footwear recovery and moving focus passed')

// Exercise the worker script and the main thread in separate JS contexts.
{
 const host=boot(),work=vm.createContext({})
 work.self=work
 work.importScripts=file=>{
   assert.equal(file,'weights.js')
   vm.runInContext('window.strokeWeights='+fs.readFileSync(__dirname+'/../artifacts/mobile.json','utf8'),work)
 }
 const messages=[]
 work.postMessage=data=>messages.push(data)
 host.env.Worker=class{
   constructor(path){
     vm.runInContext(fs.readFileSync(__dirname+'/assets/'+path,'utf8'),work)
   }
   postMessage(data){work.onmessage({data})}
   terminate(){}
 }
 const run=code=>vm.runInContext(code,host.env)
 host.env.seq=seq
 run('net.background();net.sequence=()=>seq;net.waiting.push({t:0,result:{gap:5}},{t:.1,result:{gap:1,reviewFirst:true}});net.step(.7)')
 assert.equal(messages.length,2)
 assert.equal(run('net.jobs.size'),2)
 const first=run('net.jobs.get(1).result'),second=run('net.jobs.get(2).result')
 host.env.reply=messages[1]
 run('net.worker.onmessage({data:reply})')
 assert.equal(second.shot,'unsure')
 assert.equal(first.shot,undefined)
 run('net.drain(1.4)')
 assert.equal(first.shot,messages[0].prediction.shot)
 assert.equal(first.score,messages[0].prediction.score)
 host.env.reply={id:1,prediction:{shot:'late'}}
 run('net.worker.onmessage({data:reply})')
 assert.notEqual(first.shot,'late')
 run('net.waiting.push({t:1,result:{gap:3}});net.step(2);net.worker.onerror()')
 assert.equal(run('net.jobs.size'),0)
 assert(!run('net.worker'))
}
console.log('Background classification parity, review-first, timeout, late reply and failure recovery passed')

// Move beyond a distant crop. The wider scan finds the same kit and moves
// the crop, without feeding coordinates from the old crop to the swing model.
{
 const view=boot()
 const vmRun=code=>vm.runInContext(code,view.env)
 const surface=(w,h)=>{
   const data=new Uint8ClampedArray(w*h*4)
   for(let i=0;i<data.length;i+=4)data.set([40,50,100,255],i)
   return {canvas:{width:w,height:h},drawImage(){},getImageData:()=>({width:w,height:h,data})}
 }
 const whole=surface(320,180)
 view.env.document.createElement=()=>({getContext:()=>whole})
 Object.assign(view.nodes.canvas,{width:1280,height:720})
 view.env.crop=surface(324,324)
 view.env.engine={detectForVideo:()=>({landmarks:[small]})}
 vmRun('detail=crop; lock.focusAt(1.75,.01,1280,720);trackFrame(engine,.1)')
 assert(vmRun('lock.select(1.55,.26)'))
 view.env.engine.detectForVideo=()=>({landmarks:[]})
 vmRun('trackFrame(engine,1)')
 assert(vmRun('lock.lost'))
 const wide=player(.15)
 wide[23].y=wide[24].y=.55
 view.env.engine.detectForVideo=input=>{
   assert.equal(input,view.nodes.video)
   return {landmarks:[wide]}
 }
 for(const t of [1.1,1.2,1.3])assert(!vmRun('trackFrame(engine,'+t+').pose'))
 assert(vmRun('lock.target && lock.area.left<100 && lock.identity.number===1'))
}
console.log('Automatic full-court search and focus relocation passed')

// Gradual changes in apparent size cannot take a far-side lock to the front pair.
{
 const lock=new Lock()
 function body(size){
   const p=player(.5)
   p[11].y=p[12].y=.5-size/2
   p[23].y=p[24].y=.5+size/2
   return p
 }
 lock.update([body(.05)],0,1)
 assert(lock.select(.5,.5))
 assert(lock.update([body(.066)],.07,1))
 assert(lock.update([body(.085)],.14,1))
 assert(!lock.update([body(.104)],.21,1))
 assert(lock.update([body(.07)],.28,1))
 assert.equal(lock.target.number,1)
}

// A local pose must map back to the selected athlete in the full image.
// Repeated, ambiguous, stale or unrelated crops must never earn a hit.
{
 const lock=new Lock(),a=player(.4)
 a[27].y=a[28].y=.9
 function view(colour){
   const data=new Uint8ClampedArray(160*90*4)
   for(let i=0;i<data.length;i+=4)data.set([...colour,255],i)
   return {width:160,height:90,data}
 }
 const kit=view([30,50,95])
 lock.update([a],0,16/9,null,kit)
 assert(lock.select(.4*16/9,.6))
 const moved=a.map(p=>({...p,x:p.x+.015}))
 assert(lock.update([moved],.07,16/9,null,kit))
 assert(lock.court.vx>0)
 assert(!lock.update([],.14,16/9,null,kit))
 const crop=lock.court.search(.14,1280,720)
 const local=moved.map(q=>({...q,x:(q.x*1280-crop.left)/crop.side,y:(q.y*720-crop.top)/crop.side}))
 const retry=(poses,thumb=kit)=>lock.retry(poses,crop,.14,1280,720,null,thumb)
 assert(!retry([local],view([200,180,20])))
 assert(!retry([local,local]))
 assert(!lock.court.search(.15,1280,720),'throttle repeat detection')
 const recovered=retry([local])
 assert(Math.abs(recovered[11].x-moved[11].x)<1e-6)
 assert(lock.retried&&lock.target.number===1)
 assert(!lock.court.search(.82,1280,720),'no extrapolation after a long absence')
 lock.update([],.9,16/9,null,kit)
 assert(lock.lost&&!lock.retried&&!retry([local]))
 lock.clear()
 assert.equal(lock.court,null)
}
{
 const host=boot(),run=code=>vm.runInContext(code,host.env)
 const picture={width:320,height:180,data:new Uint8ClampedArray(320*180*4).fill(60)}
 const crop={canvas:{},drawImage(){},getImageData:()=>picture}
 Object.assign(host.nodes.canvas,{width:1280,height:720})
 host.env.frame=player(.5)
 host.env.engine={detectForVideo:()=>({landmarks:[host.env.frame]})}
 host.env.document.createElement=()=>({getContext:()=>crop})
 run("url='blob:match';trackFrame(engine,0);lock.select(8/9,.6)")
 host.env.engine.detectForVideo=()=>({landmarks:[]})
 run('backupEngine={detectForVideo(){throw Error("unavailable")}}')
 assert(!run('trackFrame(engine,.1).pose'))
 assert(run('lock.identity && !backupEngine'))
 host.env.engine.detectForVideo=()=>({landmarks:[host.env.frame]})
 assert(run('trackFrame(engine,.15).pose'))
}
console.log('Court motion, recovery geometry, identity checks and detector fallback passed')

// Import runs through the real setup, tracking and report code. Stand in for
// WebView's file picker, media decoder, camera permission and pose runtime.
async function testImport(){
  const {nodes:n,env}=boot(),win=env.window
  const execute=code=>vm.runInContext(code,env)
  const revoked=[],orientation=[],seen=[]
  let tick,requests=0
  env.requestAnimationFrame=fn=>{tick=fn;return 1}
  env.navigator={mediaDevices:{getUserMedia:()=>{requests++;throw Error('Unexpected camera')}}}
  env.URL={createObjectURL:f=>'blob:'+f.name,revokeObjectURL:x=>revoked.push(x)}
  win.DisplayMode={cameraMode:wide=>orientation.push(wide)}
  const file={name:'<court>.mp4',size:100000,type:'video/mp4'}
  let opened=false
  n.videoFile.click=()=>{opened=true}
  n.importVideo.onclick()
  assert(opened)
  env.document.getElementById("options")
  const pick=f=>{n.videoFile.files=f?[f]:[];n.videoFile.onchange()}
  pick()
  assert(n.options.hidden)
  pick({...file,size:0})
  assert(n.options.hidden)
  pick(file)
  assert.equal(n.startReplay.textContent,'Open video')
  assert(n.fileName.textContent.startsWith(file.name))
  n.cancelOptions.onclick()
  n.camera.onclick()
  assert.equal(n.startReplay.textContent,'Start camera')
  n.cancelOptions.onclick()
  const media=n.video
  Object.assign(media,{videoWidth:3840,videoHeight:2160,duration:160,currentTime:0,readyState:4,paused:true,
    pause(){this.paused=true;this.onpause?.()},
    play(){this.paused=false;this.onplay?.();return Promise.resolve()}})
  n.canvas.getBoundingClientRect=()=>({left:0,top:0,width:640,height:360})
  execute('Object.assign(ctx,{beginPath(){},arc(){},fill(){},stroke(){},fillText(){},moveTo(){},lineTo(){},strokeRect(){}})')
  env.document.createElement=tag=>{
    if(tag!=='canvas')return {}
    const c={getContext:()=>({canvas:c,drawImage(){},getImageData:()=>({width:320,height:180,data:new Uint8ClampedArray(320*180*4)})})}
    return c
  }
  const pose=player(.5)
  env.engine={detectForVideo:source=>{seen.push(source.width);return {landmarks:[pose]}}}
  async function begin(){
    pick(file)
    n.saveClips.checked=false;n.saveClips.onchange()
    execute('loading=Promise.resolve(engine)')
    n.startReplay.onclick()
    await new Promise(resolve=>setImmediate(resolve))
  }
  await begin()
  assert.equal(media.src,'blob:'+file.name)
  const stale=media.onloadeddata
  media.onloadeddata();tick()
  assert.equal(orientation.at(-1),true)
  assert.equal(seen.at(-1),1280)
  assert.equal(media.playbackRate,.5)
  assert(media.paused)
  n.seekVideo.value=93;n.seekVideo.oninput();tick()
  n.canvas.onclick({clientX:320,clientY:216})
  assert(execute('match && lock.identity && match.start===93'))
  assert(!media.paused && n.seekVideo.hidden && !n.videoProgress.hidden)
  n.seekVideo.value=12;n.seekVideo.oninput()
  assert.equal(media.currentTime,93)
  assert.equal(n.videoSpeed.value,'auto')
  for(let i=1;i<=8;i++){media.currentTime=93+.1*i;tick()}
  assert.equal(media.playbackRate,.25)
  media.currentTime=94;tick()
  n.toggleVideo.onclick()
  assert(media.paused)
  env.performance.now=()=>500000
  tick()
  assert.equal(n.elapsed.textContent,'0:01')
  n.videoSpeed.value=1;n.videoSpeed.onchange();n.toggleVideo.onclick()
  for(let i=1;i<=9;i++){media.currentTime=94+.12*i;tick()}
  assert.equal(media.playbackRate,1)
  win.practiceBackground()
  assert(media.paused && execute('!!match'))
  n.toggleVideo.onclick()
  media.currentTime=160;media.onended()
  assert(!n.report.hidden&&n.live.hidden)
  const record=JSON.parse(storage.get('rally.matches.1'))[0]
  assert.equal(record.duration,67)
  assert.equal(record.videoStart,93)
  assert(!JSON.stringify(record).includes(file.name))
  assert.match(n.sourceNote.textContent,/1:33 to 2:40/)
  assert.equal(revoked.length,1)
  n.closeReport.onclick()
  await begin()
  media.onerror()
  stale()
  assert(n.live.hidden&&n.transport.hidden)
  assert.match(n.intro.textContent,/MP4/)
  assert.equal(revoked.length,2)
  await begin()
  media.videoWidth=720;media.videoHeight=1280
  media.onloadeddata()
  assert.equal(orientation.at(-1),false)
  media.onended()
  assert.equal(media.currentTime,0)
  n.stop.onclick()
  assert(!n.home.hidden&&n.report.hidden&&revoked.length===3)
  assert.equal(requests,0)
  console.log('Import, picker cancel, 4K scaling, video clock, pause, background, seek, EOF and cleanup passed')
}
// A two-frame serve needs an occluded wrist, close hands and an outward launch.
for(const hand of ['left','right']){
  const outward=hand==='right'?1:-1
  const launch=(sign,hidden)=>{
    const det=new Detector(),p=player(.5)
    p[23].y=p[24].y=.575
    for(const i of [15,16]){
      p[i].x+=outward*.02
      p[i].y=.55
    }
    p[hand==='right'?16:15].visibility=hidden?.25:.9
    const step=(t,x,y)=>det.update(t,p,hand,16/9,area,patchAt(160+outward*x,y))
    assert.equal(step(0,56,205),undefined)
    const kind=step(.067,56+sign*24,190)
    return kind&&det.candidates.includes('Serves')
  }
  assert(launch(1,true))
  assert(!launch(-1,true))
  assert(!launch(1,false))
}
{
  const det=new Detector(),p=player(.5)
  p[23].y=p[24].y=.575
  p[16].x+=.04
  const step=(t,pixels)=>det.update(t,p,'right',16/9,area,pixels)
  for(let i=0;i<4;i++)assert(!step(.6+i/15,patchAt(301-i*17,118+i*14)))
  assert.equal(step(.6+4/15,plain),'Other swings')
  assert(!step(.6+5/15,plain))
}
async function testVideoReview(){
  const {nodes:n,env}=boot(),win=env.window
  let request
  win.VideoReview={save:text=>{request=JSON.parse(text)}}
  const game={date:100,duration:8,tracked:6,videoStart:30,sourceBytes:123,sourceDuration:60,
    events:[[1,2],[4,0]],shots:['unsure','possible smash'],reviewFirst:false,
    anchors:[[.33,.48,.08,null,true],[.45,.42,.07,'clear',false]],clips:[{index:1,review:'drop'}]}
  win.saveMatch(game)
  assert(!n.videoReview.hidden)
  n.requestReview.onclick()
  assert.equal(request.format,'rallylens-request-1')
  assert.equal(request.bytes,123)
  assert.deepEqual(request.events.map(e=>[e.time,e.serveMotion,e.overhead]),[[31,true,false],[34,false,true]])
  const good={format:'rallylens-review-1',match:100,encoder:'vjepa2-vitl-256',
    events:[{time:31,suggestion:'serve',evidence:{turn:true}},{time:34,suggestion:'smash'}]}
  async function load(result,size=250){
    n.reviewFile.files=[{size,text:async()=>JSON.stringify(result)}]
    await n.reviewFile.onchange()
  }
  for(const wrong of [{match:101},{events:[]},{encoder:'unknown'},
    {events:[{time:33,suggestion:null},good.events[1]]},
    {events:[{time:31,suggestion:'unknown'},good.events[1]]}]){
    await load({...good,...wrong})
    assert(!game.videoHints)
  }
  await load(good,2000001)
  assert(!game.videoHints)
  await load(good)
  assert.equal(n.videoHints.children.length,1)
  assert.match(n.videoHints.children[0].textContent,/0:31 · Possible serve/)
  assert.match(n.shotSummary.textContent,/drop 1/)
  assert.equal(game.shots[0],'unsure')
  assert.equal(JSON.parse(storage.get('rally.matches.1'))[0].videoHints[0].shot,'serve')
  win.saveMatch({...game,reviewFirst:true})
  assert(n.videoReview.hidden)
  console.log('Contact cues, review transfer, invalid files and manual corrections passed')
}
testImport().then(testVideoReview).catch(err=>{console.error(err);process.exitCode=1})

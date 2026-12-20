const assert=require('node:assert/strict')
const RecoveryCoach=require('./assets/recovery')
const Detector=require('./assets/motion')
const fs=require('node:fs')

// The WebView serves only explicitly listed assets.
const html=fs.readFileSync(__dirname+'/assets/camera.html','utf8')
const host=fs.readFileSync(__dirname+'/src/dev/rallylens/PracticeActivity.java','utf8')
for(const [,name] of html.matchAll(/<script src="([^"]+)"/g))assert(host.includes('"/'+name+'"'),name)

function pose(x,span=.16){
 const p=Array.from({length:33},()=>({x,y:.4,visibility:1}))
 p[23].y=p[24].y=.5
 p[27].x-=span/2;p[28].x+=span/2
 p[27].y=p[28].y=.68
 return p
}
function rally(hz,mode='return',sign=1){
 const coach=new RecoveryCoach(),result={}
 for(let i=0;i<=hz*2.4;i++){
   const t=i/hz
   if(mode==='gap'&&t>1.2&&t<1.5)continue
   if(mode==='cut'&&i===hz+2)coach.reset()
   if(mode==='short'&&t>2)break
   const lateral=Math.min(1,Math.max(0,(t-.5)*3))*(mode==='small'?.05:.13)
   const comeback=mode==='hold'?0:mode==='brief'?(i===hz+5?.6:0):Math.min(1,Math.max(0,(t-1.3)*4))
   const p=pose(.5+sign*lateral*(1-comeback),t>=1.2?.09:.16)
   if(mode==='hidden')p[28].visibility=0
   if(mode==='jump'&&i===hz+4)for(const q of p)q.x+=.35
   coach.observe(t,p,1,i===hz?result:mode==='second'&&i===hz+4?{}:null)
 }
 return result.recovery
}
for(const hz of [15,30]){
 for(const sign of [1,-1]){
   const r=rally(hz,'return',sign)
   assert(r.halfMs>=420&&r.halfMs<510)
   assert(r.narrowMs>=190&&r.narrowMs<270)
 }
 assert.equal(rally(hz,'hold').halfMs,null)
 assert.equal(rally(hz,'brief').halfMs,null)
 assert.equal(rally(hz,'hidden').narrowMs,null)
 for(const mode of ['gap','jump','cut','short','second','small'])assert.equal(rally(hz,mode),undefined,mode)
}
const rows=[0,1,2,3].map(i=>({state:'ready',shot:'lift',recovery:{halfMs:i?null:650,selection:i===3?1:0}}))
assert.equal(RecoveryCoach.review(rows).count,0)
rows.forEach(c=>c.review='lift')
assert.equal(RecoveryCoach.review(rows).count,3)
assert.equal(RecoveryCoach.review(rows).crossed,1)
rows[1].review='no hit';rows[2].state='deleted'
assert.equal(RecoveryCoach.review(rows).count,1)
console.log('Recovery timing, visibility, continuity, corrections and player separation passed')

const area={width:720,height:720,side:324,left:198,top:126}
function patch(x,y,size=6,rgb=[235,237,238]){
 const buf=new Uint8ClampedArray(324*324*4)
 for(let j=y;j<y+size;j++)for(let i=x;i<x+size;i++)buf.set(rgb,4*(324*j+i))
 return buf
}
const det=new Detector()
det.white=true
for(const x of [80,80,80,80,80])det.update((det.track.last||0)+.04,pose(.5),'right',1,area,patch(x,100))
assert.equal(det.trail.length,0,'stationary white')
for(let i=0;i<4;i++){
 assert.equal(det.update(.24+i*.04,pose(.5),'right',1,area,patch(110+10*i,100)),undefined)
 if(i<2)assert.equal(det.trail.length,0)
}
assert.equal(det.trail.length,4)
det.update(.4,pose(.5),'right',1,area,patch(240,174))
assert.equal(det.trail.length,0,'trajectory jump')
det.update(.7,pose(.5),'right',1,area,patch(180,130))
assert.equal(det.trail.length,0,'stale frame')
det.reset()
assert.equal(det.track.background,null)
for(const elbow of [1,.1]){
 const d=new Detector(),a=pose(.5),b=pose(.5)
 for(const k of [11,12,23,24])b[k].y-=.025
 b[16].y-=.08;b[16].x+=.02;b[14].y=.38;b[14].visibility=elbow
 d.update(0,a,'right',1,area,patch(0,0,0))
 const event=d.update(.2,b,'right',1,area,patch(190,25,5,[210,230,55]))
 assert.equal(event,elbow===1?'Other swings':undefined)
 assert.equal(d.candidates.includes('Smash attempts'),elbow===1)
}
console.log('White motion and overhead visibility checks passed')

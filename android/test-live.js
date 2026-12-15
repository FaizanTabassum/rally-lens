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

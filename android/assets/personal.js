// Matches trainer/model.py. Experimental suggestions never overwrite counts.
class PersonalTrainer {
  constructor(model){this.model=model;this.samples=[]}
  observe(t,pose,hand,w,h){
    if(!this.model)return
    if(this.hand!==hand||this.last>=t)this.samples=[]
    this.last=t;this.hand=hand
    const s=hand==='Right'?12:11
    let x=null
    if(pose&&[11,12,23,24,s+2,s+4].every(i=>pose[i]?.visibility>=.4)){
      const mean=(i,k)=>(pose[i][k]+pose[i+1][k])/2
      const scale=Math.hypot((mean(11,'x')-mean(23,'x'))*w,(mean(11,'y')-mean(23,'y'))*h)
      if(scale>=2)x=[s+2,s+4].flatMap(i=>[(pose[i].x-pose[s].x)*w/scale*(s===12?1:-1),(pose[i].y-pose[s].y)*h/scale])
    }
    this.samples=this.samples.filter(a=>t-a.t<.6)
    this.samples.push({t,x})
  }
  predict(t){
    const m=this.model
    if(!m||!this.samples.length)return
    const x=[]
    for(let i=0;i<5;i++){
      const target=t-.4+i*.1
      const a=this.samples.reduce((best,r)=>Math.abs(r.t-target)<Math.abs(best.t-target)?r:best)
      if(!a.x||Math.abs(a.t-target)>.085)return
      x.push(...a.x)
    }
    const z=x.map((v,i)=>(Math.max(-4,Math.min(4,v))-m.mean[i])/m.scale[i])
    z.push(1)
    const scores=m.coefficients.map((row,i)=>({label:m.labels[i],score:row.reduce((a,v,j)=>a+v*z[j],0)})).sort((a,b)=>b.score-a.score)
    if(scores[0].score-scores[1].score>.2)return scores[0].label
  }
}
if(typeof module!=='undefined')module.exports=PersonalTrainer

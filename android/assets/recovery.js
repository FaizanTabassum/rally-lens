// One fixed rear camera. Horizontal distances are measured in frame heights.
// Keep only a short window of torso and ankle observations, never the full pose.
class RecoveryCoach {
  constructor(){this.selection=0;this.reset()}
  reset(){
    this.samples=[];this.previousSwing=-Infinity
    this.pending=null
  }
  observe(t,pose,aspect,result){
    if(![11,12,23,24].every(i=>pose?.[i]?.visibility>=.5)){
      if(result)this.reset()
      return
    }
    const mid=(i,k)=>(pose[i][k]+pose[i+1][k])/2
    const scale=Math.hypot((mid(11,'x')-mid(23,'x'))*aspect,mid(11,'y')-mid(23,'y'))
    const x=(mid(11,'x')+mid(23,'x'))*aspect/2
    if(!Number.isFinite(t+x+scale)||scale<.035)return this.reset()
    const last=this.samples.at(-1)
    if(last){
      const gap=t-last.t
      if(gap<=0||gap>.17||Math.abs(x-last.x)>(.65+6*gap)*Math.min(scale,last.scale))this.reset()
    }
    const feet=[27,28].every(i=>pose[i]?.visibility>=.55&&pose[i].y<1&&pose[i].y>0&&pose[i].x>0&&pose[i].x<1)
    const span=feet?Math.abs(pose[27].x-pose[28].x)*aspect/scale:null
    if(result){
      // Do not let a second swing complete the recovery from the first one.
      this.samples=this.samples.filter(s=>s.t>this.previousSwing)
      this.previousSwing=t
      this.pending={t,result}
    }
    this.samples.push({t,x,scale,span})
    const p=this.pending
    if(p&&t-p.t>=1.2-1e-6){
      const evidence=RecoveryCoach.measure(this.samples,p.t)
      if(evidence)p.result.recovery={...evidence,selection:this.selection}
      this.pending=null
    }
    const from=(this.pending?.t??t)-.81
    while(this.samples[0]?.t<from)this.samples.shift()
  }
  // Recompute after every review, correction or deletion. A new tap starts
  // a separate group, even when the player is wearing the same colours.
  static review(clips){
    const candidates=clips.filter(c=>c.state==='ready'&&c.recovery&&
      (!c.review||c.review==='unsure'||c.review==='lift'))
    const groups=new Map()
    for(const c of candidates){
      if(c.review!=='lift')continue
      const key=c.recovery.selection
      if(!groups.has(key))groups.set(key,[])
      groups.get(key).push(c)
    }
    const lifts=[...groups.values()].sort((a,b)=>b.length-a.length)[0]||[]
    const count=lifts.length
    const crossed=lifts.filter(c=>c.recovery.halfMs!=null).length
    return {candidates,lifts,count,crossed}
  }
  static measure(samples,t){
    // Match the desktop half-return definition in research/session_coach.py.
    const median=a=>{
      a.sort((x,y)=>x-y)
      return (a[Math.floor(a.length/2)]+a[Math.floor((a.length-1)/2)])/2
    }
    const setup=samples.filter(p=>p.t>=t-.81&&p.t<=t-.59)
    const hit=samples.filter(p=>Math.abs(p.t-t)<=.101)
    const after=samples.filter(p=>p.t>=t+.05&&p.t<=t+1.200001)
    if(setup.length<2||setup[0].t>t-.68||hit.length<2||!hit.some(p=>Math.abs(p.t-t)<=.061)||
       !after.length||after.at(-1).t<t+1.15)return
    const start=median(setup.map(p=>p.x)),delta=median(hit.map(p=>p.x))-start
    if(Math.abs(delta)<.8*median(hit.map(p=>p.scale)))return
    function sustained(test){
      let since=null
      for(const p of after){
        if(!test(p)){since=null;continue}
        since??=p.t
        if(p.t-since>=.095)return Math.round((since-t)*1000)
      }
      return null
    }
    const halfMs=sustained(p=>(p.x-start)/delta<=.5)
    // Foot spread needs continuous ankle evidence, independent of torso visibility.
    const ankles=hit.filter(p=>p.span>0)
    const wide=ankles.length>=3&&ankles.some(p=>Math.abs(p.t-t)<=.045)&&median(ankles.map(p=>p.span))
    let lastFoot=ankles.at(-1)?.t
    const narrowMs=wide>=1.2?sustained(p=>{
      if(!p.span||p.t<t+.10-1e-6)return false
      if(p.t-lastFoot>.11)return false
      lastFoot=p.t
      return p.span<=.7*wide
    }):null
    return {halfMs,narrowMs}
  }
}
if(typeof module!=='undefined')module.exports=RecoveryCoach

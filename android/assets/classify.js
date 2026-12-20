// Same coordinate order and interpolation as train_mobile.py and predict.features.
class StrokeNet {
  constructor(model){
    this.model=model
    if(model.kind==='strokes'){
      // A motion member augments the same raw 12-joint input on the phone.
      this.nets=model.models.map(m=>{
        if(m.kind!=='tcn'||m.mean.length!==(m.motion?52:24)||m.labels.join('|')!==model.labels.join('|'))
          throw Error('Incompatible phone model')
        return new StrokeNet(m)
      })
    }
    this.clear()
  }
  clear(){this.frames=[];this.waiting=[];this.flight=[]}
  observeFlight(t,detector,target){
    if(detector.white)return
    const q=detector.track.points.at(-1)
    if(!q||q.t!==t)return
    this.flight=this.flight.filter(p=>p.t<t&&t-p.t<=1.1)
    this.flight.push({...q,cy:target.y,size:target.size})
  }
  // Require an approach to the selected wrist and a consistent two-sample
  // departure. A single bright speck or a broken track is insufficient.
  static direction(points){
    for(let i=1;i+2<points.length;i++){
      const a=points[i-1],b=points[i],c=points[i+1],d=points[i+2]
      if(!b.near||!b.linked||!c.linked||!d.linked||Math.abs(b.t)>.16)continue
      if(b.t-a.t>.10||c.t-b.t>.10||d.t-c.t>.10||d.t<=b.t)continue
      const dx=d.x-b.x,dy=d.y-b.y,length=Math.hypot(dx,dy)
      const incoming=Math.hypot(b.x-a.x,b.y-a.y)
      if(incoming<.2*b.size||length<Math.max(.75,7*(d.t-b.t))*b.size)continue
      if((b.x-a.x)*dx+(b.y-a.y)*dy>.45*incoming*length)continue
      if((c.x-b.x)*(d.x-c.x)+(c.y-b.y)*(d.y-c.y)<=0)continue
      const height=(b.cy-b.y)/b.size
      if(dy<-.55*length)return height>1.1?'high contact, rising path':height<.4?'low contact, rising path':null
      if(height>1.2&&dy>.35*length&&length>12*(d.t-b.t)*b.size)return 'high contact, falling path'
    }
    return null
  }
  observe(t,p,aspect){
    const visible=p.filter(q=>q.visibility>.5)
    if(visible.length<10||[11,12,23,24].some(i=>p[i].visibility<.4))return
    const xs=visible.map(q=>q.x*aspect),ys=visible.map(q=>q.y)
    const size=Math.hypot(Math.max(...xs)-Math.min(...xs),Math.max(...ys)-Math.min(...ys))
    if(size<.08)return
    const x=(p[23].x+p[24].x)/2,y=(p[23].y+p[24].y)/2
    const values=[11,12,13,14,15,16,23,24,25,26,27,28].flatMap(i=>[(p[i].x-x)*aspect/size,(p[i].y-y)/size])
    if(!values.every(Number.isFinite))return
    this.frames=this.frames.filter(f=>f.t>=t-1.5)
    this.frames.push({t,values})
  }
  sequence(t){
    const rows=this.frames.filter(f=>Math.abs(f.t-t)<=.65)
    if(rows.length<6||rows[0].t>t-.35||rows.at(-1).t<t+.35)return
    const seq=[]
    for(let i=0;i<12;i++){
      const at=t-.5+i/11
      const hi=rows.findIndex(f=>f.t>=at)
      const a=rows[hi<0?rows.length-1:Math.max(0,hi-1)],b=rows[hi<0?rows.length-1:hi]
      if(b.t-a.t>.25)return
      const f=(at-a.t)/(b.t-a.t||1)
      seq.push(a.values.map((v,j)=>v+(b.values[j]-v)*f))
    }
    return seq
  }
  temporal(x){
    const z=this.model.labels.map(()=>0)
    for(const member of this.model.members){
      let rows=x
      for(let layer=0;layer<member.length;layer++){
        const [w,b]=member[layer],last=layer===member.length-1
        const next=[]
        for(let t=0;t<(last?1:rows.length-2);t++){
          const h=b.slice()
          let k=0
          for(let r=t;r<(last?rows.length:t+3);r++){
            const row=rows[r]
            for(let j=0;j<row.length;j++){
              const weights=w[k++],value=row[j]
              if(value!==0)for(let i=0;i<h.length;i++)h[i]+=value*weights[i]
            }
          }
          if(last)for(let i=0;i<h.length;i++)z[i]+=h[i]/this.model.members.length
          else next.push(h.map(v=>Math.max(0,v)))
        }
        rows=next
      }
    }
    return z
  }
  legacy(x){
    const {kind,params:[w,b,u,c]}=this.model
    if(kind==='graph'){
      const adj=[[1,2,6],[0,3,7],[0,4],[1,5],[2],[3],[0,7,8],[1,6,9],[6,10],[7,11],[8],[9]]
      x=x.map(r=>r.concat(adj.flatMap(ns=>[0,1].map(k=>ns.reduce((sum,j)=>sum+r[2*j+k],0)/ns.length))))
    }
    const z=c.slice()
    const windows=kind==='dense'?[x.flat()]:x.slice(2).map((_,i)=>x.slice(i,i+3).flat())
    windows.forEach((row,j)=>{
      const h=b.slice()
      for(let i=0;i<row.length;i++)for(let k=0;k<h.length;k++)h[k]+=row[i]*w[i][k]
      h.forEach((v,k)=>{
        if(v>0)for(let i=0;i<z.length;i++)z[i]+=v*u[j*h.length+k][i]
      })
    })
    return z
  }
  // Match predict.stroke_motion, including one-sided endpoint differences.
  motion(seq){
    return seq.map((row,t)=>{
      const before=seq[Math.max(0,t-1)],after=seq[Math.min(seq.length-1,t+1)]
      const span=t===0||t===seq.length-1?1:2
      const delta=row.slice(0,12).map((_,j)=>(after[j]-before[j])/span)
      const diff=(a,b)=>row.slice(a,a+4).map((v,j)=>v-row[b+j])
      const lengths=(v,i)=>[Math.hypot(v[i],v[i+1]),Math.hypot(v[i+2],v[i+3])]
      const reach=diff(8,0)
      return row.concat(diff(4,0),diff(8,4),reach,lengths(reach,0),delta,lengths(delta,8))
    })
  }
  logits(seq){
    if(this.nets){
      const {bias,temperature}=this.model
      const votes=this.nets.map(net=>net.logits(seq))
      return bias.map((b,i)=>(b+votes.reduce((sum,v)=>sum+v[i],0)/votes.length)/temperature)
    }
    const {kind,mean,scale}=this.model
    const inputs=this.model.motion?this.motion(seq):seq
    const x=inputs.map(row=>row.map((v,i)=>Math.min(6,Math.max(-6,(v-mean[i])/scale[i]))))
    return kind==='tcn'?this.temporal(x):this.legacy(x)
  }
  predict(seq){
    const {labels}=this.model,z=this.logits(seq)
    const best=Math.max(...z),score=1/z.reduce((sum,v)=>sum+Math.exp(v-best),0)
    const ranked=labels.map((shot,i)=>({shot,score:Math.exp(z[i]-best)*score}))
      .sort((a,b)=>b.score-a.score).slice(0,2)
    const top=ranked[0].shot
    return {top,score,shot:score>=.7?top:'unsure',ranked}
  }
  // A worker receives only a completed 12-frame pose window. The camera
  // thread keeps the model as a fallback for WebViews without worker support.
  background(){
    if(this.worker||typeof Worker==='undefined')return
    this.jobs=new Map()
    this.ticket=0
    try{
      const worker=this.worker=new Worker('classify.js')
      worker.onmessage=({data:{id,prediction}})=>{
        if(worker===this.worker)this.complete(id,prediction)
      }
      worker.onerror=worker.onmessageerror=()=>{
        if(worker!==this.worker)return
        worker.terminate();this.worker=null
        this.drain()
      }
    }catch{this.worker=null}
  }
  complete(id,prediction){
    const job=this.jobs.get(id)
    if(!job)return
    this.jobs.delete(id)
    if(!prediction)prediction=this.classification(job.seq,job.flight)
    this.apply(job.result,job.seq,prediction)
  }
  drain(t=Infinity){
    // Finish before replay filters are applied at +1.5 s or a report is saved.
    if(this.jobs?.size)for(const [id,job] of this.jobs)if(t-job.at>=1.35)this.complete(id)
  }
  classification(seq,flight){
    const vote=this.predict(seq)
    if(flight?.length)vote.flightCue=StrokeNet.direction(flight)
    return vote
  }
  apply(result,seq,prediction){
    Object.assign(result,prediction,{seq})
    if(result.reviewFirst)result.shot='unsure'
    if(result.gap<2.5){
      if(result.shot.endsWith('serve'))result.shot='unsure'
      result.ranked=result.ranked?.filter(r=>!r.shot.endsWith('serve'))
    }
    this.onResult?.(result)
  }
  step(t){
    while(this.waiting.length&&t-this.waiting[0].t>=.5){
      const {t:at,result}=this.waiting.shift()
      const seq=this.sequence(at)
      if(!seq)continue
      const flight=result.anchor?this.flight.filter(p=>Math.abs(p.t-at)<=.36).map(p=>({...p,t:p.t-at})):undefined
      if(!this.worker){this.apply(result,seq,this.classification(seq,flight));continue}
      const id=++this.ticket
      this.jobs.set(id,{at,result,seq,flight})
      try{this.worker.postMessage({id,seq,flight})}catch{this.complete(id)}
    }
  }
}
if(typeof importScripts==='function'){
  self.window=self // The bundled weights assign window.strokeWeights.
  importScripts('weights.js')
  const model=new StrokeNet(self.strokeWeights)
  self.onmessage=({data:{id,seq,flight}})=>self.postMessage({id,prediction:model.classification(seq,flight)})
}
if(typeof module!=='undefined')module.exports=StrokeNet

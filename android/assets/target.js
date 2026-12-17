// Torso coordinates in frame heights. Pose array order can change every frame.
class PlayerLock {
  constructor(){this.clear()}
  clear(){this.target=null;this.lost=false;this.people=[]}
  select(x,y){
    const choices=this.people.map(p=>({p,d:Math.hypot(x-p.x,y-p.y)/p.size})).sort((a,b)=>a.d-b.d)
    if(!choices.length||choices[0].d>1.15||choices[1]?.d-choices[0].d<.22)return false
    this.target=choices[0].p
    this.others=this.people.filter(p=>p!==this.target)
    this.lost=false
    return true
  }
  update(poses,t,aspect){
    this.people=[]
    for(const pose of poses){
      if(![11,12,23,24].every(i=>pose[i]?.visibility>=.35))continue
      const mid=(i,k)=>(pose[i][k]+pose[i+1][k])/2
      const sx=mid(11,'x')*aspect,sy=mid(11,'y'),hx=mid(23,'x')*aspect,hy=mid(23,'y')
      const size=Math.hypot(sx-hx,sy-hy)
      if(size>.035)this.people.push({pose,x:(sx+hx)/2,y:(sy+hy)/2,size,t,vx:0,vy:0})
    }
    const a=this.target
    if(!a)return
    const dt=t-a.t
    const lose=()=>{this.target=null;this.lost=true}
    if(dt>.65||dt<0)return lose()
    const lead=Math.min(dt,.18)
    const ranked=this.people.map(p=>{
      const change=Math.abs(Math.log(p.size/a.size))
      const d=Math.hypot(p.x-a.x-a.vx*lead,p.y-a.y-a.vy*lead)/a.size
      return {p,cost:d+change*1.5,change}
    }).filter(r=>r.change<.43&&r.cost<.49+Math.min(dt*3,.76)).sort((a,b)=>a.cost-b.cost)
    if(!ranked.length)return
    const {p,cost}=ranked[0]
    // Stop on overlap instead of silently inheriting the teammate's track.
    if(ranked[1] && (ranked[1].cost-cost<.32||
      Math.hypot(p.x-ranked[1].p.x,p.y-ranked[1].p.y)<.62*a.size))return lose()
    // Reject a surviving teammate closer to their previous position than ours.
    if(this.others.some(q=>Math.hypot(q.x-p.x,q.y-p.y)/q.size+
      1.5*Math.abs(Math.log(q.size/p.size))+.16<cost))return lose()
    this.others=this.people.filter(q=>q!==p)
    if(dt>0)for(const k of ['x','y'])p['v'+k]=.45*a['v'+k]+.55*(p[k]-a[k])/dt
    this.target=p
    return p.pose
  }
}
if(typeof module!=='undefined')module.exports=PlayerLock

// Torso coordinates in frame heights. Pose array order can change every frame.
class PlayerLock {
  constructor(){this.clear()}
  clear(){
    this.crossing=false;this.pending=null;this.recovered=false;this.target=null
    this.lost=false;this.people=[];this.area=null;this.others=[];this.redShoes=false;this.shirt=0
  }
  focusAt(x,y,width,height){
    this.clear()
    const side=Math.round(.45*height)
    const offset=(v,max)=>Math.max(0,Math.min(max-side,Math.round(v)))
    this.area={left:offset(x*height-side/2,width),top:offset(y*height-.42*side,height),side,width,height}
  }
  inFocus(x,y){
    const {left,top,side,height}=this.area
    return x*height>=left&&x*height<left+side&&y*height>=top&&y*height<top+side
  }
  select(x,y){
    const choices=this.people.map(p=>({p,d:Math.hypot(x-p.x,y-p.y)/p.size})).sort((a,b)=>a.d-b.d)
    if(!choices.length||choices[0].d>(this.area ? .75 : 1.15)||choices[1]?.d-choices[0].d<.22)return false
    this.pending=null
    this.crossing=false
    this.target=choices[0].p
    this.redShoes=this.target.red>=.10
    this.shirt=this.target.shirt
    this.others=this.people.filter(p=>p!==this.target)
    this.lost=false
    return true
  }
  update(poses,t,aspect,pixels){
    const pending=this.pending
    this.pending=null;this.recovered=false
    this.people=[]
    for(const raw of poses){
      let pose=raw
      if(this.area){
        const {left,top,side,width,height}=this.area
        pose=raw.map(q=>({...q,x:(left+q.x*side)/width,y:(top+q.y*side)/height}))
      }
      if(![11,12,23,24].every(i=>pose[i]?.visibility>=.35))continue
      const mid=(i,k)=>(pose[i][k]+pose[i+1][k])/2
      const sx=mid(11,'x')*aspect,sy=mid(11,'y'),hx=mid(23,'x')*aspect,hy=mid(23,'y')
      const size=Math.hypot(sx-hx,sy-hy)
      // The focused view is for distant players. Ignore a larger foreground torso.
      if(!(size>.035)||(this.area&&size>.09))continue
      const red=this.area?shoeRed(raw,pixels,this.area.side,size*this.area.height):0
      const x=(sx+hx)/2,y=(sy+hy)/2
      const shirt=this.area?shirtColour(x,y,size,this.area,pixels):0
      this.people.push({pose,x,y,size,t,vx:0,vy:0,red,shirt})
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
    // Pause ambiguous focused tracks. Without a footwear cue, require a new tap.
    const first=ranked[0],next=ranked[1]
    if(next&&(next.cost-first.cost<.32||
       Math.hypot(first.p.x-next.p.x,first.p.y-next.p.y)<.62*a.size)){
      if(!this.redShoes)return lose()
      this.crossing=true
      return
    }
    // Reject a conflicting shirt even if the feet belong to the selected player.
    const conflicts=q=>Math.abs(this.shirt)>=10&&q.shirt*Math.sign(this.shirt)<-20
    if(this.redShoes&&(this.crossing||!first||first.p.red<.025)){
      const visible=this.people.filter(q=>q.red>=.025)
      if(visible.length!==1||visible[0].red<.10||this.others.some(q=>q.red>=.025))return
      const q=visible[0]
      if(conflicts(q)||Math.abs(Math.log(q.size/a.size))>.28||Math.hypot(q.x-a.x,q.y-a.y)>1.6*a.size||
         this.people.some(o=>o!==q&&Math.hypot(o.x-q.x,o.y-q.y)<.9*q.size))return
      if(!pending||t<=pending.t||t-pending.t>.14||
         Math.abs(q.size-pending.size)>.20*q.size||Math.hypot(q.x-pending.x,q.y-pending.y)>.45*q.size){
        this.pending=q
        return
      }
      this.target=q;this.others=this.people.filter(o=>o!==q)
      this.crossing=false;this.recovered=true
      return q.pose
    }
    if(!first)return
    const {p,cost}=first
    // Reject a surviving teammate closer to their previous position than ours.
    if(this.others.some(q=>Math.hypot(q.x-p.x,q.y-p.y)/q.size+
      1.5*Math.abs(Math.log(q.size/p.size))+.16<cost))return lose()
    this.others=this.people.filter(q=>q!==p)
    if(dt>0)for(const k of ['x','y'])p['v'+k]=.45*a['v'+k]+.55*(p[k]-a[k])/dt
    this.shirt=.7*this.shirt+.3*p.shirt
    this.target=p
    return p.pose
  }
}
// A small central patch gives a signed blue/red contrast in the focus crop.
function shirtColour(x,y,size,{left,top,height,side},pixels){
  const cx=Math.round(x*height-left),cy=Math.round(y*height-top),r=Math.round(size*height*.2)
  let sum=0,n=0
  for(let j=Math.max(0,cy-r);j<=Math.min(side-1,cy+r);j+=2){
    for(let i=Math.max(0,cx-r);i<=Math.min(side-1,cx+r);i+=2){
      const k=4*(j*side+i)
      sum+=pixels[k+2]-pixels[k];n++
    }
  }
  return n?sum/n:0
}
function shoeRed(pose,pixels,side,scale){
  const radius=Math.round(scale*.23)
  let best=0
  for(const k of [29,30]){
    const heel=pose[k],toe=pose[k+2]
    if(Math.min(heel.visibility,toe.visibility)<.45)continue
    const x=Math.round((heel.x+toe.x)*side/2),y=Math.round((heel.y+toe.y)*side/2)
    let red=0
    for(let j=Math.max(0,y-radius);j<=Math.min(side-1,y+radius);j++){
      for(let i=Math.max(0,x-radius);i<=Math.min(side-1,x+radius);i++){
        const n=4*(j*side+i),r=pixels[n]
        if(r>100&&r>pixels[n+1]+40&&r>pixels[n+2]+35)red++
      }
    }
    best=Math.max(best,red/(2*radius+1)**2)
  }
  return best
}
if(typeof module!=='undefined')module.exports=PlayerLock

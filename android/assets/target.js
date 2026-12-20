// Torso coordinates in frame heights. Pose array order can change every frame.
class PlayerLock {
  constructor(){this.clear()}
  clear(){
    this.identity=null;this.returning=null;this.crossing=false;this.pending=null;this.recovered=false;this.target=null
    this.lost=false;this.people=[];this.area=null;this.others=[];this.redShoes=false;this.shirt=0
  }
  focusAt(x,y,width,height){
    this.clear()
    this.moveFocus(x,y,width,height)
  }
  moveFocus(x,y,width,height,span=.45){
    const side=Math.min(width,height,Math.round(span*height))
    const offset=(v,max)=>Math.max(0,Math.min(max-side,Math.round(v)))
    this.area={left:offset(x*height-side/2,width),top:offset(y*height-.42*side,height),side,width,height}
  }
  // Keep room for the racket above the shoulders and the next sideways step.
  // Update only between frames. All pose coordinates stay in the full image.
  follow(width,height){
    const p=this.target,a=this.area
    if(!p||this.crossing||this.lost)return false
    if(!a&&this.identity.size>.075)return false
    const span=Math.max(.45,Math.min(.96,5.4*p.size))
    if(a&&Math.abs(p.x*height-a.left-a.side/2)<.23*a.side&&
       Math.abs(p.y*height-a.top-.42*a.side)<.16*a.side&&span*height<a.side*1.22)return false
    this.moveFocus(p.x,p.y,width,height,span)
    const b=this.area
    return !a||a.left!==b.left||a.top!==b.top||a.side!==b.side
  }
  resize(width,height){
    if(!this.identity){this.clear();return}
    // A resolution change invalidates the old motion coordinates, not the selection.
    if(this.area){
      const {left,top,side,width:w,height:h}=this.area
      this.moveFocus((left+side/2)/w*width/height,(top+.42*side)/h,width,height)
    }
    this.target=this.pending=this.returning=null
    this.people=[];this.lost=true;this.crossing=false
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
    this.lastShoe=this.target.t
    this.shirt=this.target.shirt
    this.others=this.people.filter(p=>p!==this.target)
    // Selection survives a missing pose. Never update the reference from a guessed return.
    this.identity={number:this.target.number||this.people.indexOf(this.target)+1,kit:this.target.kit,size:this.target.size,samples:1,redHits:0,
      x:this.target.x,y:this.target.y,
      footwear:!this.area&&this.target.shoe>=.08&&!this.others.some(p=>p.shoe>=.05),
      rivals:this.others.filter(p=>p.kit).map(p=>({kit:p.kit,red:p.red,size:p.size}))}
    this.returning=null
    this.lost=false
    return true
  }
  // Require a unique clothing match across consecutive detections. With lookalike
  // teammates or a missing appearance sample, stay paused instead of guessing.
  resume(t){
    const id=this.identity,prev=this.returning
    this.returning=null
    if(!id?.kit)return
    const plausible=p=>Math.abs(Math.log(p.size/id.size))<.60
    // A side-on shirt sample can be mostly sleeve. A distinctive pair of
    // shoes and consistent scale allow a different view after a turn.
    const marked=id.footwear&&!this.area
    const cost=p=>kitDistance(id.kit,p.kit,marked)
    const matches=this.people.filter(p=>p.kit&&plausible(p)&&(!this.redShoes||p.red>=.07)&&(!marked||p.shoe>=.055))
      .sort((a,b)=>cost(a)-cost(b))
    const p=matches[0]
    if(!p||cost(p)>(marked?57:this.redShoes?34:23))return
    const tint=rgb=>rgb[2]-rgb[0]
    if(Math.abs(tint(id.kit))>18&&tint(p.kit)*Math.sign(tint(id.kit)) < -15)return
    // If two bodies are plausible, a weak colour match must not override
    // another player still standing by the last known position.
    const distance=q=>Math.hypot(q.x-id.x,q.y-id.y)/id.size
    if(cost(p)>14&&matches.some(q=>distance(q)+1<distance(p)))return
    const rival=q=>(!this.redShoes||q.red>.025)&&kitDistance(q.kit,p.kit)<cost(p)+15
    if(matches.slice(1).some(q=>cost(q)<cost(p)+15)||
       (!marked&&id.rivals.some(q=>plausible(q)&&rival(q)))||
       this.people.some(q=>q!==p&&Math.hypot(p.x-q.x,p.y-q.y)<.85*p.size))return
    const continuous=prev&&t>prev.t&&t-prev.t<.45&&
      Math.hypot(p.x-prev.x,p.y-prev.y)<p.size*(.5+3*(t-prev.t))&&
      Math.abs(Math.log(p.size/prev.size))<.28
    p.streak=continuous?prev.streak+1:1
    if(p.streak<3){this.returning=p;return}
    p.number=id.number;id.samples=6;id.x=p.x;id.y=p.y
    this.target=p;this.others=this.people.filter(q=>q!==p)
    if(marked||this.redShoes)this.lastShoe=t
    this.crossing=this.lost=false;this.recovered=true
    return p.pose
  }
  update(poses,t,aspect,pixels,thumbnail){
    const pending=this.pending,previous=this.people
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
      if(!(size>.035)||(this.area&&size>(this.target?Math.max(.09,1.35*this.target.size):.09)))continue
      const shoe=thumbnail?shoeRed(raw,thumbnail.data,thumbnail.width,size*thumbnail.height,thumbnail.height):0
      const red=this.area&&pixels?shoeRed(raw,pixels,this.area.side,size*this.area.height):this.redShoes?shoe:0
      const x=(sx+hx)/2,y=(sy+hy)/2
      const shirt=this.area&&pixels?shirtColour(x,y,size,this.area,pixels):0
      const kit=this.area?sampleKit(raw,pixels,this.area.side,this.area.side):
        thumbnail&&sampleKit(raw,thumbnail.data,thumbnail.width,thumbnail.height)
      // Two detections of the same torso should not look like a crossing.
      if(!this.area&&this.people.some(q=>Math.hypot(x-q.x,y-q.y)<.22*size&&Math.abs(q.size-size)<.2*size))continue
      this.people.push({pose,x,y,size,t,vx:0,vy:0,red,shoe,shirt,kit})
    }
    const a=this.target
    if(!this.identity){
      // Keep the tap labels attached to nearby bodies even if the detector reorders them.
      const free=new Set([1,2,3,4])
      for(const p of this.people){
        const distance=q=>Math.hypot(p.x-q.x,p.y-q.y)/p.size
        const q=previous.filter(q=>free.has(q.number)&&distance(q)<.9).sort((a,b)=>distance(a)-distance(b))[0]
        if(q){p.number=q.number;free.delete(p.number)}
      }
      for(const p of this.people)if(!p.number){
        p.number=free.values().next().value;free.delete(p.number)
      }
      return
    }
    if(!a)return this.resume(t)
    const dt=t-a.t
    const lose=()=>{this.target=null;this.lost=true;this.crossing=false;return this.resume(t)}
    if(dt>.65||dt<0)return lose()
    const lead=Math.min(dt,.12)
    const ranked=this.people.map(p=>{
      const change=Math.abs(Math.log(p.size/a.size))
      const d=Math.hypot(p.x-a.x-a.vx*lead,p.y-a.y-a.vy*lead)/a.size
      return {p,cost:d+change*1.5,change}
    }).filter(r=>r.change<.43&&r.cost<.49+Math.min(dt*3,.76)).sort((a,b)=>a.cost-b.cost)
    // An ambiguous crossing needs fresh appearance evidence.
    const first=ranked[0],next=ranked[1]
    if(next&&(next.cost-first.cost<.32||
       Math.hypot(first.p.x-next.p.x,first.p.y-next.p.y)<.62*a.size)){
      if(!this.redShoes)return lose()
      this.crossing=true
      return
    }
    // Reject a conflicting shirt even if the feet belong to the selected player.
    const conflicts=q=>Math.abs(this.shirt)>=10&&q.shirt*Math.sign(this.shirt)<-20
    // Shoes can disappear behind a leg. In a short, unambiguous track, use
    // the selected outfit and motion together, never a nearby body alone.
    const marked=this.identity.footwear&&!this.area
    const hasMark=p=>marked&&p.shoe>=.04&&p.kit&&kitDistance(this.identity.kit,p.kit,true)<57
    const matchesKit=p=>hasMark(p)||p.kit&&this.identity.kit&&kitDistance(this.identity.kit,p.kit)<23&&
      !conflicts(p)&&!this.identity.rivals.some(q=>kitDistance(q.kit,p.kit)<kitDistance(this.identity.kit,p.kit)+10)
    const continuous=first&&dt<=.42&&first.cost<.45+Math.min(.55,dt*2.5)&&matchesKit(first.p)&&
      !this.people.some(q=>q!==first.p&&Math.hypot(first.p.x-q.x,first.p.y-q.y)<1.1*first.p.size)
    if(this.redShoes&&(this.crossing||!first||first.p.red<.025&&
       !(continuous&&t-this.lastShoe<=.28&&!this.people.some(q=>q.red>=.07)))){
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
      q.number=this.identity.number;this.identity.x=q.x;this.identity.y=q.y
      this.target=q;this.lastShoe=t;this.others=this.people.filter(o=>o!==q)
      this.crossing=false;this.recovered=true
      return q.pose
    }
    if(!first)return
    const {p,cost}=first
    if(this.redShoes&&this.identity.samples>=4&&conflicts(p))return
    if(marked&&!hasMark(p)&&(t-this.lastShoe>.28||this.people.some(hasMark)))return lose()
    if(!this.area&&this.identity.kit&&p.kit&&!hasMark(p)){
      const error=kitDistance(this.identity.kit,p.kit)
      if(this.identity.rivals.some(q=>kitDistance(q.kit,p.kit)+10<error))return lose()
    }
    // A substitute can enter at exactly the last position before the timeout.
    if(this.identity.kit&&p.kit&&(!this.area||!this.redShoes||p.red<.1)&&
       kitDistance(this.identity.kit,p.kit)>80)return
    if(dt>.20&&this.identity.kit&&!this.area&&!continuous)return lose()
    // Reject a surviving teammate closer to their previous position than ours.
    if(this.others.some(q=>Math.hypot(q.x-p.x,q.y-p.y)/q.size+
      1.5*Math.abs(Math.log(q.size/p.size))+.16<cost))return lose()
    this.others=this.people.filter(q=>q!==p)
    if(dt>.20)this.recovered=true
    else if(dt>0)for(const k of ['x','y'])p['v'+k]=.45*a['v'+k]+.55*(p[k]-a[k])/Math.max(dt,1/60)
    // Average several clean frames after the tap. One partial pose often
    // samples the court or the other player's shoes during an overlap.
    const id=this.identity
    id.x=p.x;id.y=p.y
    if(id.samples<6&&p.kit&&dt<=.2){
      id.samples++
      id.kit=id.kit?id.kit.map((v,i)=>v+(p.kit[i]-v)/id.samples):p.kit
      if(this.area){
        if(p.red>=.10)id.redHits++
        if(id.redHits>=4)this.redShoes=true
      }else if(!id.footwear&&p.shoe>=.08&&!this.others.some(q=>q.shoe>=.05)){
        // A heel can be hidden on the initial tap. Learn only during setup.
        if(++id.redHits>=3)id.footwear=true
      }
    }
    if(p.red>=.025||hasMark(p))this.lastShoe=t
    this.shirt=.7*this.shirt+.3*p.shirt
    p.number=this.identity.number
    this.target=p
    return p.pose
  }
}
// Sample the torso and upper legs separately. Only six colour values are
// retained for the selection, never a face or a saved image.
function sampleKit(pose,pixels,width,height){
  if(!pixels)return
  const at=(i,k)=>(pose[i][k]+pose[i+1][k])/2
  const sx=at(11,'x'),sy=at(11,'y'),hx=at(23,'x'),hy=at(23,'y')
  const patch=(x,y,r)=>{
    const sum=[0,0,0]
    let n=0
    const cx=Math.round(x*width),cy=Math.round(y*height)
    for(let j=Math.max(cy-r,0);j<=Math.min(cy+r,height-1);j++){
      for(let i=Math.max(cx-r,0);i<=Math.min(cx+r,width-1);i++){
        const k=4*(j*width+i)
        if(!pixels[k+3])continue
        for(let c=0;c<3;c++)sum[c]+=pixels[k+c]
        n++
      }
    }
    return n?sum.map(v=>v/n):null
  }
  const scale=Math.hypot((sx-hx)*width,(sy-hy)*height)
  const top=patch(.55*sx+.45*hx,.55*sy+.45*hy,Math.max(1,Math.round(scale*.15)))
  if(!top)return
  const shorts=patch(1.16*hx-.16*sx,1.16*hy-.16*sy,Math.max(1,Math.round(scale*.11)))
  return top.concat(shorts||top)
}
function kitDistance(a,b,footwear=false){
  const delta=(i)=>{
    const r=a[i]-b[i],g=a[i+1]-b[i+1],blue=a[i+2]-b[i+2]
    const light=(r+g+blue)/3
    // A side-on sample can include the bright wall behind a shoulder.
    // Discount brightness only with independent footwear evidence.
    return Math.abs(light)*(footwear ? .35 : .65)+Math.hypot(r-light,g-light,blue-light)*.85
  }
  return .75*delta(0)+.25*delta(3)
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
function shoeRed(pose,pixels,side,scale,height=side){
  const radius=Math.round(scale*.23)
  let best=0
  for(const k of [29,30]){
    const heel=pose[k],toe=pose[k+2]
    if(Math.min(heel.visibility,toe.visibility)<.45)continue
    const x=Math.round((heel.x+toe.x)*side/2),y=Math.round((heel.y+toe.y)*height/2)
    let red=0
    for(let j=Math.max(0,y-radius);j<=Math.min(height-1,y+radius);j++){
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

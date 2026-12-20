// Search the existing focus crop near the racket wrist. Return frame-height units.
function yellowSpot(wrist,torso,area,pixels){
  const {width,height,left,top,side}=area
  const cx=wrist.x*width-left,cy=wrist.y*height-top,r=1.8*torso*height
  const stride=Math.max(1,Math.floor(height/720))
  const x0=Math.max(0,Math.ceil(cx-r)),x1=Math.min(side-1,cx+r)
  const y0=Math.max(0,Math.ceil(cy-r)),y1=Math.min(side-1,cy+r)
  let n=0,sx=0,sy=0,minX=side,maxX=0,minY=side
  for(let y=y0;y<=y1;y+=stride){
    for(let x=x0;x<=x1;x+=stride){
      const k=4*(y*side+x),red=pixels[k],green=pixels[k+1],blue=pixels[k+2]
      if(red<=135||green<=145||green-blue<=45||red-blue<=25||green-red>=65||red-green>=27)continue
      if((x-cx)**2+(y-cy)**2>=r*r)continue
      minX=Math.min(minX,x);maxX=Math.max(maxX,x);minY=Math.min(minY,y)
      // Reject broad patches and widely separated yellow objects.
      if(Math.max(maxX-minX,y-minY)>=.55*torso*height)return null
      n++;sx+=x;sy+=y
    }
  }
  return n>=4?{x:sx/n/height,y:sy/n/height}:null
}

// Times in seconds. Compare wrist travel relative to the player's moving torso.
class SwingDetector {
  constructor(){this.reset()}
  reset(samePlayer=false){
    this.history=[];this.flight=[];this.axis=0;this.candidates=[]
    if(!samePlayer){this.cooldown=-Infinity;this.lastSwing=-Infinity}
  }
  trigger(t){
    this.history=[];this.flight=[];this.cooldown=t+.38;this.lastSwing=t
    return this.candidates[0]
  }
  shuttle(t,wrist,free,torso,hx,hy,shoulder,area,pixels){
    const aspect=area.width/area.height
    let moving=false,turned=false,release=false
    // Use elapsed time so a fast camera still measures shuttle travel over ~65 ms.
    const spot=yellowSpot(wrist,torso,area,pixels)
    this.flight=this.flight.filter(p=>t>p.t&&t-p.t<=.21)
    const b=this.flight.at(-1)
    const a=b&&this.flight.findLast(p=>b.t-p.t>=.05)
    // A short serve can hide the racket wrist. Look for the shuttle leaving
    // the hands quickly while the visible free hand moves away.
    if(spot&&b?.spot&&spot.y<b.spot.y&&free?.visibility>.6&&t-this.lastSwing>2.5&&
       Math.hypot((wrist.x-free.x)*aspect,wrist.y-free.y)<torso&&
       Math.hypot(hx-b.hx,hy-b.hy)<.25*torso){
      const travel=Math.hypot(spot.x-b.spot.x,spot.y-b.spot.y)
      release=travel>.4*torso&&travel>(t-b.t)*7*torso&&
        b.spot.y+area.top/area.height>shoulder+.55*torso&&
        this.flight.some(q=>q.spot&&q.t<b.t&&t-q.t<=.15&&q.free?.visibility>.6&&
          Math.hypot((free.x-q.free.x)*aspect,free.y-q.free.y)>.2*torso)
    }
    this.flight.push({t,spot,free,hx,hy})
    if(a?.spot&&b?.spot){
      const dx=b.spot.x-a.spot.x,dy=b.spot.y-a.spot.y
      moving=Math.hypot(dx,dy)>.2*torso
      turned=moving&&spot&&dx*(spot.x-b.spot.x)+dy*(spot.y-b.spot.y)<0
    }
    return {spot,turned,flight:turned||(moving&&!spot),release}
  }
  update(t,pose,side,aspect,area,pixels){
    const right=side==='right'
    const [s,e,w,o]=right?[12,14,16,11]:[11,13,15,12]
    const prev=this.history.at(-1)
    if(prev&&t<=prev.t)this.reset()
    if(prev&&t-prev.t>.34)this.history=[]
    if(!pose?.[w]||![s,o,23,24].every(i=>pose[i]?.visibility>=.38))return
    const reliable=pose[w]?.visibility>=.38
    const mx=i=>(pose[i].x+pose[i+1].x)*aspect/2
    const my=i=>(pose[i].y+pose[i+1].y)/2
    const torso=Math.hypot(mx(11)-mx(23),my(11)-my(23))
    if(torso<.035)return
    const {spot,turned,flight,release}=area?
      this.shuttle(t,pose[w],pose[right?15:16],torso,mx(23),my(23),my(11),area,pixels):{}
    if(release){
      this.candidates=['Other swings','Serves']
      return this.trigger(t)
    }
    if(!reliable)return
    const span=(pose[s].x-pose[o].x)*aspect
    if(Math.abs(span)>.32*torso)this.axis=Math.sign(span)
    const scale=torso*.8
    // A left/right pose swap can look like a rapid cross-body stroke.
    if(area&&prev?.axis&&prev.axis!==this.axis)this.history=[]
    const sample={t,hx:mx(23),hy:my(23),x:(pose[w].x*aspect-mx(11))/scale,y:(pose[w].y-my(11))/scale,
      axis:this.axis,raised:!(pose[e]?.visibility>=.4)||pose[e].y<my(11)+.4*scale}
    this.history=this.history.filter(p=>t-p.t<=.34 && p.t>=this.cooldown-.14)
    this.history.push(sample)
    if(t<this.cooldown||(area&&!spot&&pose[w].visibility<.6))return
    const quiet=t-this.lastSwing>2.5
    const settled=quiet&&t-this.history[0].t>=.24&&this.history.every(p=>
      Math.hypot(p.hx-sample.hx,p.hy-sample.hy)<.32*torso)
    const serviceReady=settled&&(!area||flight||
      Math.hypot((pose[15].x-pose[16].x)*aspect,pose[15].y-pose[16].y)<torso)
    for(const p of this.history){
      const dt=t-p.t
      // Ignore follow-through unless fresh flight evidence supports a quick return.
      if(dt<.06||(area&&!flight&&p.t-this.lastSwing<.55))continue
      const dx=sample.x-p.x,dy=sample.y-p.y,travel=Math.hypot(dx,dy)
      // Short service actions can finish below the shoulders.
      const launch=serviceReady&&my(23)-my(11)>.8*torso&&p.y>1&&sample.y>.35&&dy<-.45&&dt<=.2&&travel/dt>=3.6
      const brisk=travel>=.85&&travel/dt>=3.6
      const assisted=(spot&&brisk)||(flight&&travel>=(turned ? .2 : .35)&&travel/dt>=1.6)
      if(travel>4.8||(!assisted&&!launch&&!brisk))continue
      // Loading the racket behind the head can fire before the actual stroke.
      if(!assisted&&dy<-.38&&sample.y<.4&&(p.y<1.2||area&&sample.y>0)&&travel/dt<8)continue
      let kind
      if(launch)kind='Other swings'
      else if(p.y<-.5&&p.raised&&dy>.68&&dy>Math.abs(dx)*.65)kind='Smash attempts'
      else if(p.axis===sample.axis&&p.x*p.axis<-.2&&dx*p.axis>.78&&Math.abs(dy)<Math.abs(dx))kind='Backhands'
      else if(assisted||travel>=1.02 && (Math.abs(dx)>.68||dy>0||sample.y>-.45))kind='Other swings'
      if(kind){
        // Broad candidates only. A single overhead can be a drop or smash.
        this.candidates=[kind]
        if(kind!=='Smash attempts'&&sample.raised&&sample.y<-.55&&travel/dt>=7)
          this.candidates.push('Smash attempts')
        if(p.y<-.35 && dy>.4 && travel/dt<10)this.candidates.push('Drops')
        if(quiet&&p.y>.45&&sample.y>0&&dy<.25&&my(23)-my(11)>.8*torso)this.candidates.push('Serves')
        return this.trigger(t)
      }
    }
  }
}
if(typeof module!=='undefined')module.exports=SwingDetector

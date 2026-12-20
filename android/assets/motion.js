// Maximum travel in torso lengths, with a small allowance for pixel noise.
function flightLimit(seconds){return .25+34*seconds}

// Separate nearby objects before using their motion. Sample the focus
// crop at roughly 720p and reuse a padded mask so a flood never wraps rows.
class ShuttleTrack {
  constructor(){this.clear()}
  clear(){this.points=[];this.background=null}
  update(t,area,pixels,torso,sx,sy,wrist,white){
    const {height,left,top,side}=area
    const step=Math.max(1,Math.round(height/720)),pitch=Math.ceil(side/step)+2
    if(this.mask?.length!==pitch*pitch){
      this.mask=new Uint8Array(pitch*pitch)
      this.queue=new Int32Array(pitch*pitch)
      this.offsets=[-pitch-1,-pitch,-pitch+1,-1,1,pitch-1,pitch,pitch+1]
    }
    const {mask,queue,offsets}=this
    // In white mode a bright patch must be new. The first frame provides
    // a background reference, so tape and court lines cannot seed a trail.
    const fresh=white&&this.background?.length===mask.length&&t>this.last&&t-this.last<=.10
    if(white&&!fresh){
      this.points=[]
      if(this.background?.length!==mask.length)this.background=new Uint8Array(mask.length)
    }
    this.last=t
    let count=0
    for(let y=0,row=pitch+1;y<side;y+=step,row+=pitch){
      for(let x=0,j=row;x<side;x+=step,j++){
        const k=4*(y*side+x),r=pixels[k],g=pixels[k+1],b=pixels[k+2]
        if(white){
          const value=Math.min(r,g,b),rise=value-this.background[j]
          this.background[j]=value
          if(fresh&&value>140&&rise>45&&Math.max(r,g,b)-value<65){
            mask[j]=rise;count++
          }
        }else if(r>135&&g>145&&g-b>45&&r-b>25&&g-r<65&&r-g<27){
          mask[j]=g-b;count++
        }
      }
    }
    const prev=this.points.at(-1),dt=prev?t-prev.t:0
    const limit=torso*flightLimit(dt)
    let best,score=-Infinity
    for(let i=pitch+1;count&&i<mask.length;i++){
      if(!mask[i])continue
      let n=1,sum=mask[i],ax=0,ay=0,x0=pitch,y0=pitch,x1=0,y1=0
      queue[0]=i;mask[i]=0
      for(let h=0;h<n;h++){
        const j=queue[h],x=j%pitch,y=Math.floor(j/pitch)
        ax+=x;ay+=y
        x0=Math.min(x0,x);x1=Math.max(x1,x);y0=Math.min(y0,y);y1=Math.max(y1,y)
        for(const off of offsets){
          const k=j+off
          if(mask[k]){sum+=mask[k];mask[k]=0;queue[n++]=k}
        }
      }
      count-=n
      if(n<(white?3:4)||Math.max(x1-x0,y1-y0)*step>=.5*torso*height)continue
      const x=(left+(ax/n-1)*step)/height,y=(top+(ay/n-1)*step)/height
      const strength=sum/n
      if(y>sy+1.8*torso||Math.abs(x-sx)>3.8*torso)continue
      if(strength<65&&Math.hypot(x-sx,y-sy)<.45*torso)continue
      if(white&&(strength<55||n>120||(x1-x0+1)*(y1-y0+1)>n*3))continue
      const distance=prev?Math.hypot(x-prev.x,y-prev.y):Infinity
      let linked=dt>0&&dt<=.10&&distance<limit
      const prior=this.points.at(-2)
      if(white&&linked&&prior){
        const ratio=dt/(prev.t-prior.t)
        const residual=Math.hypot(x-prev.x-(prev.x-prior.x)*ratio,y-prev.y-(prev.y-prior.y)*ratio)
        linked=residual<.35*torso
      }
      if(!linked&&strength<60&&y>sy+torso&&n<15)continue
      const near=Math.hypot(x-wrist.x*area.width/height,y-wrist.y)<1.8*torso
      const rank=strength+Math.min(n,20)+(linked&&distance>.1*torso?20:0)+(near?20:0)
      if(rank>score){score=rank;best={x,y,t,linked,near}}
    }
    this.points=best?.linked?this.points.filter(q=>t-q.t<=.200001):[]
    if(best)this.points.push(best)
    return best
  }
}

// Times in seconds. Compare wrist travel relative to the player's moving torso.
class SwingDetector {
  constructor(){this.track=new ShuttleTrack();this.reset()}
  clearFlight(){this.track.clear();this.flight=[]}
  get trail(){
    const path=this.track.points,p=path.at(-1)
    if(this.white&&path.length<3)return []
    return path.some(q=>Math.hypot(p.x-q.x,p.y-q.y)>.01)?path:[]
  }
  reset(samePlayer=false){
    this.clearFlight();this.history=[];this.axis=0;this.candidates=[]
    this.peak=null;this.followThrough=false
    if(!samePlayer){this.cooldown=-Infinity;this.lastSwing=-Infinity}
  }
  trigger(t){
    // On slower phones the trigger may fall halfway through the descent.
    this.peak=this.history.findLast(p=>p.high&&t-p.t<=.15)
    this.history=[];this.flight=[];this.cooldown=t+.38;this.lastSwing=t
    return this.candidates[0]
  }
  shuttle(t,wrist,free,torso,hx,hy,sx,shoulder,area,pixels){
    const aspect=area.width/area.height
    let moving=false,turned=false,release=false
    // Use elapsed time so a fast camera still measures shuttle travel over ~65 ms.
    const point=this.track.update(t,area,pixels,torso,sx,shoulder,wrist,this.white)
    // White tracking is visual only until it has independent contact validation.
    if(this.white)return {}
    const spot=point?.near?point:null
    this.flight=this.flight.filter(p=>t>p.t&&t-p.t<=.21)
    const b=this.flight.at(-1)
    const a=b&&this.flight.findLast(p=>b.t-p.t>=.05)
    const nearHands=free?.visibility>.6&&Math.hypot((wrist.x-free.x)*aspect,wrist.y-free.y)<torso
    const stable=b&&Math.hypot(hx-b.hx,hy-b.hy)<.25*torso
    // A short serve can hide the racket wrist. Look for the shuttle leaving
    // the hands quickly while the visible free hand moves away.
    if(spot?.linked&&b?.spot&&spot.y<b.spot.y&&nearHands&&stable&&t-this.lastSwing>2.5){
      const dx=spot.x-b.spot.x,rise=b.spot.y-spot.y,travel=Math.hypot(dx,rise)
      release=travel>.4*torso&&travel>(t-b.t)*7*torso&&
        b.spot.y>shoulder+.55*torso&&
        this.flight.some(q=>q.spot&&q.t<b.t&&t-q.t<=.15&&q.free?.visibility>.6&&
          Math.hypot((free.x-q.free.x)*aspect,free.y-q.free.y)>.2*torso)
      // A compact serve can leave wrist range in two frames. Require a
      // low, outward launch while the racket hand is occluded.
      if(b.hidden&&b.spot.y>shoulder+.65*torso&&rise>.12*torso&&
         travel>Math.max(.35,6*(t-b.t))*torso&&Math.abs(b.spot.x-sx)>.8*torso&&
         dx*(b.spot.x-sx)>0)release=true
    }
    // At full stretch the wrist may barely move. Check that a descending
    // trail closes on the hand before disappearing within racket reach.
    const path=this.track.points,start=path[0]
    let incoming=false
    if(spot&&path.length>=3&&t-start.t>=.1&&wrist.visibility>.65&&Math.abs(wrist.x*aspect-sx)>.8*torso){
      const gap=q=>Math.hypot(q.x-wrist.x*aspect,q.y-wrist.y)/torso
      const end=gap(spot)
      incoming=end<1.15&&gap(start)-end>Math.max(.8,4*(t-start.t))&&
        gap(path.at(-2))>end+.15&&spot.y-start.y>.5*torso
    }
    this.flight.push({t,spot,free,hx,hy,incoming,hidden:wrist.visibility<.38})
    if(!point&&b?.incoming&&t-b.t<=.1&&wrist.visibility>.6)return {reach:true}
    if(a?.spot&&b?.spot&&b.t-a.t<=.10){
      // A single missing sample may interrupt a rise. Never join distant
      // objects or infer a turn from an unlinked observation.
      const dx=b.spot.x-a.spot.x,dy=b.spot.y-a.spot.y
      const distance=Math.hypot(dx,dy)
      moving=distance>.2*torso&&distance<torso*flightLimit(b.t-a.t)
      turned=moving&&b.spot.linked&&spot?.linked&&dx*(spot.x-b.spot.x)+dy*(spot.y-b.spot.y)<0
    }
    // A front-facing pose can hide the racket arm at full extension. Look
    // for a fast pass by the outstretched visible hand and a moving torso.
    const speed=path.length>=3?Math.hypot(point.x-start.x,point.y-start.y)/(t-start.t)/torso:0
    const reach=speed>9&&wrist.visibility<.65&&b?.hidden&&free?.visibility>.65&&
      Math.abs(free.x*aspect-sx)>.7*torso&&Math.abs(free.y-shoulder)<torso&&
      Math.hypot(start.x-free.x*aspect,start.y-free.y)<1.35*torso&&
      path.some(q=>Math.hypot(q.x-free.x*aspect,q.y-free.y)<.8*torso)&&
      this.flight.some(q=>q.t>=start.t&&Math.hypot(q.hx-hx,q.hy-hy)>.10*torso)
    // A compact serve can take several frames to clear the player's hands.
    if(stable&&speed>6&&t-this.lastSwing>2.5&&free?.visibility>.6&&
       start.y>shoulder+.45*torso&&point.y<start.y-.55*torso&&
       Math.hypot(start.x-wrist.x*aspect,start.y-wrist.y)<torso&&
       Math.hypot(point.x-free.x*aspect,point.y-free.y)<torso&&
       this.flight.some(q=>q.t>=start.t&&q.free?.visibility>.6&&
         Math.hypot((q.free.x-free.x)*aspect,q.free.y-free.y)>.2*torso))release=true
    return {spot,turned,flight:turned||(moving&&!spot),reach,release}
  }
  // Include diagonal follow-through after an overhead when a frame at contact
  // is missing. Both wrist samples and the raised elbow must be visible.
  descending(peak,sample){
    const dt=sample.t-peak.t
    return peak.high&&sample.visible&&dt>0&&dt<=.200001&&peak.axis===sample.axis&&
      sample.y-peak.y>Math.max(.8,5*dt,.65*Math.abs(sample.x-peak.x))
  }
  update(t,pose,side,aspect,area,pixels){
    this.followThrough=false
    const right=side==='right'
    const [s,e,w,o]=right?[12,14,16,11]:[11,13,15,12]
    const prev=this.history.at(-1)
    if(prev&&t<=prev.t)this.reset()
    if(prev&&t-prev.t>.34)this.history=[]
    if(!area)this.clearFlight()
    if(!pose?.[w]||![s,o,23,24].every(i=>pose[i]?.visibility>=.38))return this.clearFlight()
    const reliable=pose[w]?.visibility>=.38
    const mx=i=>(pose[i].x+pose[i+1].x)*aspect/2
    const my=i=>(pose[i].y+pose[i+1].y)/2
    const torso=Math.hypot(mx(11)-mx(23),my(11)-my(23))
    if(torso<.035)return this.clearFlight()
    const {spot,turned,flight,reach,release}=area?
      this.shuttle(t,pose[w],pose[right?15:16],torso,mx(23),my(23),mx(11),my(11),area,pixels):{}
    if(release){
      this.candidates=['Other swings','Serves']
      return this.trigger(t)
    }
    if(reach&&t-this.lastSwing>.55){
      this.candidates=['Other swings']
      return this.trigger(t)
    }
    // A crossing can put a teammate's hand on the selected player's shoulder.
    // Reject geometrically implausible reaches and weak full-court wrist samples.
    if(!reliable||(!area&&(pose[w].visibility<.6||
       Math.hypot((pose[w].x-pose[s].x)*aspect,pose[w].y-pose[s].y)>1.8*torso)))return
    const span=(pose[s].x-pose[o].x)*aspect
    if(Math.abs(span)>.32*torso)this.axis=Math.sign(span)
    const scale=torso*.8
    // A left/right pose swap can look like a rapid cross-body stroke.
    if(prev?.axis&&prev.axis!==this.axis){this.history=[];this.peak=null}
    const sample={t,hx:mx(23),hy:my(23),x:(pose[w].x*aspect-mx(11))/scale,y:(pose[w].y-my(11))/scale,
      axis:this.axis,raised:!(pose[e]?.visibility>=.4)||pose[e].y<my(11)+.4*scale}
    // A trigger during preparation may precede contact by several frames.
    // Upgrade that same swing only after seeing a fast, downward follow-through.
    sample.visible=pose[w].visibility>=.6
    sample.high=sample.raised&&sample.visible&&pose[e]?.visibility>=.4&&
      (sample.y<-.5||sample.y<-.4&&pose[e].y<my(11)-.1*scale)
    if(t>this.lastSwing&&t-this.lastSwing<=.34){
      const peak=this.peak
      if(peak&&this.descending(peak,sample)){
        this.followThrough=true
        if(!this.candidates.includes('Smash attempts'))this.candidates.push('Smash attempts')
        this.peak=null
      }else if(sample.high&&(!peak||peak.y>sample.y))this.peak=sample
    }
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
      if(dt<.06||(!flight&&(area?p.t:t)-this.lastSwing<.55))continue
      const dx=sample.x-p.x,dy=sample.y-p.y,travel=Math.hypot(dx,dy)
      // A jump can carry the torso and racket upwards together, hiding
      // wrist travel relative to the shoulders. Require a high yellow object
      // within racket reach, upward body movement and a visible raised arm.
      if(t-this.lastSwing>.55&&spot&&pose[e]?.visibility>=.4&&sample.raised&&sample.y<-.6&&pose[w].visibility>=.65&&
         spot.y<my(11)-1.4*torso&&p.hy-sample.hy>.12*torso&&dy<-.2&&
         travel>.5&&travel<4.8&&travel/dt>2.5&&dt<=.25){
        this.candidates=['Other swings','Smash attempts']
        return this.trigger(t)
      }
      // Short service actions can finish below the shoulders.
      const launch=serviceReady&&my(23)-my(11)>.8*torso&&p.y>1&&sample.y>.35&&dy<-.45&&dt<=.2&&travel/dt>=3.6
      const brisk=travel>=.85&&travel/dt>=3.6
      // Ignore the early lift of the racket when the shuttle is still above the torso.
      if(!launch&&!flight&&spot&&spot.y<pose[w].y-.65*torso&&
         dy<-.38&&sample.y>-.35&&Math.abs(spot.x-mx(11))<.7*torso)continue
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
        // A low, downward reset without a shuttle is often a return to ready.
        if(area&&!flight&&!launch&&sample.y>1&&dy>.45&&p.y>-.35)continue
        // In a full-court view there is no shuttle trail to distinguish
        // returning the racket to waist level from a second hit.
        if(!area&&kind==='Other swings'&&sample.y>.5&&t-this.lastSwing<.72&&
           (this.candidates.includes('Smash attempts')||this.candidates.includes('Serves')))continue
        // Broad candidates only. A single overhead can be a drop or smash.
        this.candidates=[kind]
        const highContact=spot&&spot.y<my(11)-1.2*torso&&sample.y<-.28
        const downswing=this.history.some(q=>this.descending(q,sample)||
          area&&q.raised&&q.y<-.35&&t-q.t<.18&&sample.y-q.y>.8&&sample.y-q.y>Math.abs(sample.x-q.x))
        if(kind!=='Smash attempts'&&(sample.raised&&(sample.y<-.55&&travel/dt>=7||highContact&&brisk)||downswing))
          this.candidates.push('Smash attempts')
        if(p.y<-.35 && dy>.4 && travel/dt<10)this.candidates.push('Drops')
        if(quiet&&p.y>.45&&sample.y>0&&dy<.25&&my(23)-my(11)>.8*torso)this.candidates.push('Serves')
        return this.trigger(t)
      }
    }
  }
}
if(typeof module!=='undefined')module.exports=SwingDetector

// Times in seconds. Compare wrist travel relative to the player's moving torso.
class SwingDetector {
  constructor(){this.reset()}
  reset(){this.history=[];this.cooldown=-Infinity;this.axis=0;this.lastSwing=-Infinity;this.candidates=[]}
  update(t,pose,side,aspect){
    const right=side==='right'
    const [s,e,w,o]=right?[12,14,16,11]:[11,13,15,12]
    const prev=this.history.at(-1)
    if(prev&&t<=prev.t)this.reset()
    if(prev&&t-prev.t>.34)this.history=[]
    if(!pose||![s,o,w,23,24].every(i=>pose[i]?.visibility>=.38))return
    const mx=i=>(pose[i].x+pose[i+1].x)*aspect/2
    const my=i=>(pose[i].y+pose[i+1].y)/2
    const torso=Math.hypot(mx(11)-mx(23),my(11)-my(23))
    if(torso<.035)return
    const span=(pose[s].x-pose[o].x)*aspect
    if(Math.abs(span)>.32*torso)this.axis=Math.sign(span)
    const scale=torso*.8
    const sample={t,hx:mx(23),hy:my(23),x:(pose[w].x*aspect-mx(11))/scale,y:(pose[w].y-my(11))/scale,
      axis:this.axis,raised:!(pose[e]?.visibility>=.4)||pose[e].y<my(11)+.4*scale}
    this.history=this.history.filter(p=>t-p.t<=.34 && p.t>=this.cooldown-.14)
    this.history.push(sample)
    if(t<this.cooldown)return
    const quiet=t-this.lastSwing>2.5
    const settled=quiet&&t-this.history[0].t>=.24&&this.history.every(p=>
      Math.hypot(p.hx-sample.hx,p.hy-sample.hy)<.32*torso)
    for(const p of this.history){
      const dt=t-p.t
      if(dt<.06)continue
      const dx=sample.x-p.x,dy=sample.y-p.y,travel=Math.hypot(dx,dy)
      // Short service actions can finish below the shoulders.
      const launch=settled&&my(23)-my(11)>.8*torso&&p.y>1&&sample.y>.35&&dy<-.45&&dt<=.2&&travel/dt>=3.6
      if(travel>4.8||(!launch&&(travel<.85||travel/dt<3.6)))continue
      // Loading the racket behind the head can fire before the actual stroke.
      if(dy<-.38&&sample.y<.4&&p.y<1.2&&travel/dt<8)continue
      let kind
      if(launch)kind='Other swings'
      else if(p.y<-.5&&p.raised&&dy>.68&&dy>Math.abs(dx)*.65)kind='Smash attempts'
      else if(p.axis===sample.axis&&p.x*p.axis<-.2&&dx*p.axis>.78&&Math.abs(dy)<Math.abs(dx))kind='Backhands'
      else if(travel>=1.02 && (Math.abs(dx)>.68||dy>0||sample.y>-.45))kind='Other swings'
      if(kind){
        // Broad candidates only. A single overhead can be a drop or smash.
        this.candidates=[kind]
        if(kind!=='Smash attempts'&&sample.raised&&sample.y<-.55&&travel/dt>=7)
          this.candidates.push('Smash attempts')
        if(p.y<-.35 && dy>.4 && travel/dt<10)this.candidates.push('Drops')
        if(quiet&&p.y>.45&&sample.y>0&&dy<.25&&my(23)-my(11)>.8*torso)this.candidates.push('Serves')
        this.lastSwing=t
        this.history=[];this.cooldown=t+.38;return kind}
    }
  }
}
if(typeof module!=='undefined')module.exports=SwingDetector

// Distances in shoulder widths. Timers in seconds. Stroke estimates are heuristic.
class SwingDetector {
  constructor(){this.reset()}
  reset(){this.history=[];this.cooldown=0}
  update(t, pose, side, aspect){
    const arm=side==='right'?[12,14,16,11]:[11,13,15,12];
    if(!pose || arm.some(i=>!pose[i] || pose[i].visibility<.55)){this.history=[];return}
    const [s,e,w,o]=arm.map(i=>pose[i]);
    const width=Math.hypot((s.x-o.x)*aspect,s.y-o.y);
    if(width<.045){this.history=[];return}
    const axis=Math.sign(s.x-o.x);
    const sample={t,x:(w.x-(s.x+o.x)/2)*aspect*axis/width,y:(w.y-s.y)/width,
      elbow:(e.y-s.y)/width};
    const prev=this.history.at(-1);
    if(prev && (t-prev.t>.32 || t<=prev.t))this.history=[];
    this.history.push(sample);
    this.history=this.history.filter(p=>t-p.t<.48);
    if(t<this.cooldown || this.history.length<3)return;
    for(const p of this.history){
      const dt=t-p.t;
      if(dt<.075)continue;
      const dx=sample.x-p.x,dy=sample.y-p.y;
      if(Math.hypot(dx,dy)<.85 || Math.hypot(dx,dy)/dt<4)continue;
      let kind;
      if(p.y<-.55 && p.elbow<.3 && dy>.68 && dy>Math.abs(dx)*.65)kind='Smash attempts';
      else if(p.x<-.22 && dx>.8 && Math.abs(dy)<Math.abs(dx))kind='Backhands';
      else if(Math.abs(dx)>1.25 || dy>1.25)kind='Other swings';
      if(kind){this.history=[sample];this.cooldown=t+.52;return kind}
    }
  }
}

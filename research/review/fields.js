const box=document.querySelector('textarea'), save=document.querySelector('#save')
const zones=['Front left','Front centre','Front right','Mid left','Mid centre','Mid right','Rear left','Rear centre','Rear right']
const groups={
 'Stroke and contact':{
  side:['Racket side','Forehand','Backhand','Around the head'],
  swing:['Swing','Overhead','Sidearm','Underarm','Compact finger action'],
  feet:['Footwork at contact','Standing','Lunge','Scissor kick','Jump','China jump','Dive','Off balance'],
  contact:['Contact height','Above head','Head','Shoulder','Chest','Waist','Below waist','Near floor'],
  timing:['Contact position','In front','Level with body','Behind body'],
  cut:['Racket action','Clean','Slice','Reverse slice','Brush','Hold and flick','Double action'],
  quality:['Contact quality','Solid','Frame','Mishit']
 },
 'Court and shuttle · left/right as seen on screen':{
  origin:['Player position',...zones],direction:['Direction','Straight','Cross-court','Middle','Body','Wide','T'],
  landing:['Observed landing',...zones,'Out long','Out wide','Net'],
  flight:['Flight','High arc','Rising','Flat','Shallow descent','Steep descent','Tight over net'],
  pace:['Relative pace','Slow','Medium','Fast']
 },
 'Rally and recovery':{
  phase:['Rally phase','Serve return','Third shot','Attack','Neutral','Defence','Transition'],
  pressure:['Pressure','Time available','Rushed','Stretched'],
  recovery:['Recovery','Back to base','Ready in position','Moving at next shot','Off balance at next shot'],
  result:['Outcome','Rally continues','Winner','Opponent error','Into net','Out long','Out wide','Fault','Let']
 }
}
const cards=[...document.querySelectorAll('article')]
function field(parent,key,[title,...options],value){
 const label=document.createElement('label')
 label.textContent=title
 const el=document.createElement(key==='notes'?'input':'select')
 el.name=key
 if(key!=='notes'){
  el.add(new Option(key==='shot'?'Unsure':'Unknown',''))
  for(const option of options)el.add(new Option(option,option))
 }
 el.value=value||''
 label.append(el)
 parent.append(label)
 return el
}
for(const card of cards){
 const row=prior.find(r=>r.t===Number(card.dataset.time)&&r.source===source&&r.player===player)||{}
 const shot=field(card,'shot',['Stroke',...Object.keys(shots)],row.shot)
 const panel=document.createElement('div')
 card.append(panel)
 function render(values){
  panel.replaceChildren()
  const type=shot.value
  if(!type)return
  if(shots[type].length)field(panel,'variation',['Variation',...shots[type]],values.variation)
  if(!['No hit','Pickup'].includes(type)){
   if(type==='Serve')field(panel,'serviceCourt',['Serving court','Left','Right'],values.serviceCourt)
   for(const [title,fields] of Object.entries(groups)){
    const section=document.createElement('details')
    section.innerHTML='<summary></summary><div class="fields"></div>'
    section.querySelector('summary').textContent=title
    for(const [key,options] of Object.entries(fields)){
     if(type==='Serve'&&key==='phase')continue
     field(section.lastChild,key,options,values[key])
    }
    panel.append(section)
   }
  }
  field(panel,'notes',['Coaching notes'],values.notes)
 }
 render(row)
 const accept=card.querySelector('.accept')
 if(accept){
  accept.disabled=!!shot.value
  accept.onclick=()=>{
   if(shot.value||!Object.hasOwn(shots,card.dataset.auto))return
   shot.value=card.dataset.auto
   render({variation:card.dataset.variation})
   accept.disabled=true
   update()
  }
 }
 shot.onchange=()=>{
  if(accept)accept.disabled=!!shot.value
  const values=read(card)
  delete values.variation
  render(values)
 }
}
function read(card){
 const row={source,player,t:Number(card.dataset.time)}
 for(const el of card.querySelectorAll('select,input'))if(el.value.trim())row[el.name]=el.value.trim()
 return row
}
function update(){
 const rows=cards.map(read).filter(r=>r.shot)
 document.querySelector('#count').textContent=rows.length+' of '+cards.length+' labeled'
 box.value=JSON.stringify(rows,null,2)
 save.disabled=!rows.length
}
document.oninput=document.onchange=update
save.onclick=()=>{
 const a=document.createElement('a')
 a.href=URL.createObjectURL(new Blob([box.value],{type:'application/json'}))
 a.download=document.body.dataset.download||'navy-reviewed.json'
 a.click()
 setTimeout(()=>URL.revokeObjectURL(a.href),1000)
}
update()

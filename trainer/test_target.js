const assert=require('node:assert/strict')
const html=require('node:fs').readFileSync(__dirname+'/index.html','utf8')
const elements={choices:{children:[{},{}]},person:{}}
const buttons=['Near','Far','Left','Right'].map(side=>({dataset:{side},setAttribute(k,v){this[k]=v}}))
const context={
  mode:'online', $:id=>elements[id]??={},
  document:{querySelectorAll:()=>buttons}
}
const source=html.slice(html.indexOf('const positions='),html.indexOf('for(const b of document.querySelectorAll(\'[data-side]\'))b.onclick'))
require('node:vm').runInNewContext(source,context)
for(const side of ['','Near','Far','Left','Right','']){
 context.target(side)
 assert.equal(elements.person.value,side)
 assert.equal(buttons.filter(b=>b['aria-pressed']==='true').length,side?1:0)
 assert.ok(elements.choices.children.every(b=>b.disabled===!side))
}
context.mode='local'
context.target('Near')
assert.equal(elements.pick.hidden,true)
assert.equal(elements.personRow.hidden,false)

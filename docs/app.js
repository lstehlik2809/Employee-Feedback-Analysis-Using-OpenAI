'use strict';
const $ = selector => document.querySelector(selector);
const { rows, summary } = feedbackData;
const categories = Object.keys(summary).sort();
const tones = ['Negative','Positive','Mixed','Neutral'];
const colors = Object.fromEntries(tones.map(t => [t,getComputedStyle(document.documentElement).getPropertyValue('--'+t)]));
const mentions = n => n+' mention'+(n===1?'':'s');
const pct = n => +(n*100).toFixed(1)+'%';
const category = $('#category');
const sort = $('#sort');
function element(tag,parent,text) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  parent.append(node);
  return node;
}
function dot(node,t) {
  const icon = document.createElement('i');
  icon.style.setProperty('--color',colors[t]);
  node.prepend(icon);
}
for (const t of tones) dot(element('span',$('#key'),t),t);
for (const c of categories) category.add(new Option(c,c));
$('#help').onclick = () => $('dialog').showModal();

function bars() {
  const [field,mode] = sort.value.split('.');
  const value = c => mode ? summary[c][field][mode] : summary[c].total;
  const format = mode === 'share' ? pct : String;
  $('#metric').textContent = mode ? field.slice(0,3)+'.'+(mode==='share'?' %':'') : 'Total';
  $('#orderNote').textContent = 'Bar length shows total mentions. '+(mode==='share' ? 'Shares use the total in each category.' : 'Scroll to see all 26 categories.');
  $('#bars').replaceChildren();
  for (const c of [...categories].sort((a,b) => value(b)-value(a))) {
    const b = element('button',$('#bars'));
    b.className = 'rank';
    b.dataset.category = c;
    b.setAttribute('aria-pressed',c===category.value);
    const stats = summary[c];
    b.title = [c,mentions(stats.total),...tones.map(t=>t+' '+stats[t].count+' ('+pct(stats[t].share)+')')].join(' · ');
    b.setAttribute('aria-label',b.title);
    element('span',b,c);
    const track = element('span',b);
    track.className = 'track';
    for (const t of tones) {
      const part = element('span',track);
      part.style.width = (100*stats[t].count/180)+'%';
      part.style.setProperty('--color',colors[t]);
    }
    element('b',b,format(value(c)));
    b.onclick = () => {
      category.value = c;
      changeCategory();
      if (matchMedia('(max-width:1050px)').matches) $('#explore').scrollIntoView();
    };
  }
  $('#bars').scrollTop=0;
}
sort.onchange=bars;

// Keep the coordinates fixed within each category when filtering sentiment.
const map = $('#map'), viewport = $('#viewport');
let anchor;
let pinned=false, drag=null;
let points, visible, chosen, zoom, filter, bounds;
function changeCategory() {
  points=rows.filter(r=>r.category===category.value);
  filter='';
  zoom=1;
  bounds=['x','y'].map(k=>{
    const v=points.map(r=>r[k]);
    return [Math.min(...v), Math.max(...v)];
  });
  document.querySelectorAll('#bars button').forEach(b=>b.setAttribute('aria-pressed',b.dataset.category===category.value));
  applyTone();
}
category.onchange=changeCategory;
function applyTone() {
  pinned=false;
  const stats=summary[category.value];
  $('#breakdown').replaceChildren();
  for (const t of tones) {
    const b=element('button',$('#breakdown'),t+' '+stats[t].count+' · '+pct(stats[t].share));
    dot(b,t);
    b.disabled=!stats[t].count;
    b.setAttribute('aria-pressed',filter===t);
    b.onclick=()=>{filter=filter===t?'':t;applyTone();$('#breakdown').children[tones.indexOf(t)].focus({preventScroll:true});};
  }
  visible=points.filter(r=>!filter||r.sentiment===filter);
  $('#shown').textContent=visible.length+' of '+mentions(points.length);
  $('#back').disabled=$('#next').disabled=visible.length===1;
  selectPoint(visible[0]);
  draw();
  center();
}
function selectPoint(r) {
  const changed=chosen!==r;
  chosen=r;
  $('#topic').textContent=r.topic;
  $('#sentiment').textContent=r.sentiment;
  dot($('#sentiment'),r.sentiment);
  $('#position').textContent=(visible.indexOf(r)+1)+' / '+visible.length;
  $('#quote').textContent='“'+r.excerpt+'”';
  if(changed) $('#whole').open=false;
  $('#whole p').textContent=r.comment;
  map.querySelector('[aria-pressed=true]')?.setAttribute('aria-pressed','false');
  const g=map.querySelector('#m'+r.id);
  if(g){
    g.setAttribute('aria-pressed','true');
    const ring=$('#ring');
    ring.setAttribute('cx',g.firstChild.getAttribute('cx'));
    ring.setAttribute('cy',g.firstChild.getAttribute('cy'));
  }
}
function step(n){
  pinned=true;
  selectPoint(visible[(visible.indexOf(chosen)+n+visible.length)%visible.length]);
  center();
}
$('#back').onclick=()=>step(-1);
$('#next').onclick=()=>step(1);
function center(){
  anchor=null;
  const ring=$('#ring');
  if(!ring)return;
  viewport.scrollTo(ring.cx.baseVal.value-viewport.clientWidth/2,ring.cy.baseVal.value-viewport.clientHeight/2);
}
function svg(tag,parent,attrs,text){
  const n=document.createElementNS(map.namespaceURI,tag);
  for(const [k,v] of Object.entries(attrs))n.setAttribute(k,v);
  if(text)n.textContent=text;
  parent.append(n);
  return n;
}
const measure=document.createElement('canvas').getContext('2d');
measure.font='bold 12px Arial';
function draw() {
  if (!viewport.clientWidth) return;
  // Use the outer size so scrollbars appearing at higher zoom do not shift the plot.
  const w=(viewport.offsetWidth-2)*zoom,h=(viewport.offsetHeight-2)*zoom;
  const pad=18*zoom;
  viewport.classList.toggle('zoomed',zoom>1);
  map.replaceChildren();
  map.setAttribute('width',w);
  map.setAttribute('height',h);
  $('#minus').disabled=zoom===1;
  $('#plus').disabled=zoom===5;
  const norm=(v,[lo,hi])=>lo===hi ? 0.5 : (v-lo)/(hi-lo);
  const coords=visible.map(r=>({r,x:pad+norm(r.x,bounds[0])*(w-2*pad),y:pad+(1-norm(r.y,bounds[1]))*(h-2*pad)}));
  // Skip labels that would cover points or other labels, never move a point.
  const boxes=coords.map(({x,y})=>[x-8,y-8,x+8,y+8]);
  const labelled=new Set();
  for(const {r,x,y} of coords) {
    const g=svg('g',map,{id:'m'+r.id,role:'button',tabindex:0,'aria-label':[r.topic,r.sentiment,r.excerpt].join(', ')});
    svg('circle',g,{cx:x,cy:y,r:5,fill:colors[r.sentiment],stroke:'white','stroke-width':1});
    svg('title',g,{},r.topic+' · '+r.sentiment+'\n'+r.excerpt);
    g.onclick=()=>{pinned=true;selectPoint(r);};
    g.onpointerenter=e=>{if(!pinned&&!drag&&e.pointerType==='mouse')selectPoint(r);};
    g.onfocus=()=>selectPoint(r);
    g.onkeydown=e=>{if(['Enter',' '].includes(e.key)){e.preventDefault();selectPoint(r);}};
    if(labelled.has(r.topic) && zoom===1)continue;
    const width=measure.measureText(r.topic).width;
    for(const [a,b] of [[x+11,y],[x-width-11,y],[x-width/2,y-17],[x-width/2,y+17]]) {
      if(a<2||a+width>w-2||b<10||b>h-10)continue;
      if(boxes.some(([l,t,right,bottom])=>a-2<right&&a+width+2>l&&b-9<bottom&&b+9>t))continue;
      boxes.push([a-2,b-9,a+width+2,b+9]);
      svg('text',g,{x:a,y:b+4,fill:({Negative:'#ab382d',Positive:'#066b60',Mixed:'#855800',Neutral:'#495c75'})[r.sentiment],'font-family':'Arial','font-size':12,'font-weight':'bold'},r.topic);
      labelled.add(r.topic);
      break;
    }
  }
  svg('circle',map,{id:'ring',r:8,stroke:'#172e36',fill:'none','stroke-width':2,'pointer-events':'none'});
  selectPoint(chosen);
}
viewport.onpointerdown=e=>{
  if(zoom===1 || e.pointerType!=='mouse' || e.button!==0 || e.target!==map)return;
  drag=[e.clientX+viewport.scrollLeft,e.clientY+viewport.scrollTop];
  viewport.setPointerCapture(e.pointerId);
  viewport.classList.add('dragging');
};
viewport.onpointermove=e=>{if(drag)viewport.scrollTo(drag[0]-e.clientX,drag[1]-e.clientY);};
viewport.onlostpointercapture=()=>{drag=null;viewport.classList.remove('dragging');};
// Scroll offsets are rounded by some browsers. Reuse the unrounded anchor
// until the cursor moves or the viewport is panned.
function magnify(n, pointer) {
  const previous=zoom;
  zoom=n<=1.000001?1:n>=4.999999?5:n;
  if(zoom===previous)return;
  draw();
  if(!pointer){center();return;}
  const left=pointer.u*zoom-pointer.x,top=pointer.v*zoom-pointer.y;
  viewport.scrollTo(left,top);
  anchor={...pointer,left:viewport.scrollLeft,top:viewport.scrollTop};
  if(zoom===1||Math.abs(left-anchor.left)>1||Math.abs(top-anchor.top)>1)anchor=null;
}
viewport.addEventListener('wheel',event=>{
  if(event.ctrlKey||event.metaKey||event.shiftKey||!event.deltaY||drag)return;
  if(zoom===1 && event.deltaY>0)return; // Let the page scroll below the map.
  event.preventDefault();
  const rect=viewport.getBoundingClientRect();
  const x=event.clientX-rect.left,y=event.clientY-rect.top;
  const left=viewport.scrollLeft,top=viewport.scrollTop;
  if(!anchor||anchor.x!==x||anchor.y!==y||anchor.left!==left||anchor.top!==top){
    anchor={x,y,u:(left+x)/zoom,v:(top+y)/zoom};
  }
  const unit=event.deltaMode===1?32:event.deltaMode===2?viewport.clientHeight:1;
  const delta=Math.max(-240,Math.min(240,event.deltaY*unit));
  magnify(zoom*Math.exp(-delta*0.0025),anchor);
},{passive:false});
$('#plus').onclick=()=>magnify(zoom+1);
$('#minus').onclick=()=>magnify(zoom-1);
$('#reset').onclick=changeCategory;
new ResizeObserver(()=>{if(points){draw();center();}}).observe(viewport,{box:'border-box'});
$('#png').onclick=async()=>{
  const canvas=document.createElement('canvas');
  const w=map.width.baseVal.value,h=map.height.baseVal.value;
  canvas.width=Math.max(w,530)*2;
  canvas.height=(h+80)*2;
  const ctx=canvas.getContext('2d');
  ctx.scale(2,2);
  ctx.fillStyle='white';ctx.fillRect(0,0,canvas.width,canvas.height);
  ctx.fillStyle='#172e36';ctx.font='bold 17px Arial';
  ctx.fillText(category.value,12,25,canvas.width/2-24);
  ctx.font='14px Arial';
  tones.forEach((t,i)=>{
    ctx.fillStyle=colors[t];ctx.fillRect(12+i*126,42,10,10);
    ctx.fillStyle='#172e36';ctx.fillText(t+' '+visible.filter(r=>r.sentiment===t).length,28+i*126,52);
  });
  const image=new Image();
  image.src='data:image/svg+xml;charset=utf-8,'+encodeURIComponent(new XMLSerializer().serializeToString(map));
  await image.decode();
  ctx.drawImage(image,0,65);
  const a=document.createElement('a');
  a.href=canvas.toDataURL();a.download='topic-map.png';a.click();
};

const fields={category:'Topic category',topic:'Topic',sentiment:'Sentiment',excerpt:'Relevant excerpt',comment:'Full comment'};
const keys=Object.keys(fields);
const checked=new Set();
let page=0, sortKey='', direction=1, results=[];
const filters={},headers={};
const master=element('input',element('th',$('#head')));
master.type='checkbox';
master.setAttribute('aria-label','Select this page');
for(const [k,name] of Object.entries(fields)){
  const label=element('label',$('#filters'),name);
  const choices=k==='category'?categories:k==='sentiment'?tones:null;
  const control=filters[k]=element(choices?'select':'input',label);
  if(choices){
    control.add(new Option('All',''));
    choices.forEach(v=>control.add(new Option(v,v)));
  }else{
    control.type='search'; control.placeholder='Contains…';
  }
  control.id='filter-'+k;
  control.oninput=refresh;
  const th=element('th',$('#head'));
  const button=headers[k]=element('button',th,name);
  button.onclick=()=>{
    direction=sortKey===k?-direction:1;
    sortKey=k;
    refresh();
  };
}
function matches(text,q){
  const value=text.toLowerCase();
  return q.toLowerCase().trim().split(/\s+/).every(word=>value.includes(word));
}
function refresh(){
  results=rows.filter(r=>matches(keys.map(k=>r[k]).join(' '),$('#search').value)&&keys.every(k=>{
    const f=filters[k];
    return !f.value||(f.tagName==='SELECT'?r[k]===f.value:matches(r[k],f.value));
  }));
  if(sortKey)results.sort((a,b)=>direction*a[sortKey].localeCompare(b[sortKey],'en',{numeric:true}));
  for(const k of keys){
    headers[k].textContent=fields[k]+(k===sortKey?(direction===1?' ↑':' ↓'):' ↕');
    headers[k].parentNode.setAttribute('aria-sort',k!==sortKey?'none':direction===1?'ascending':'descending');
  }
  page=0;
  renderTable();
}
function updateSelection(){
  const selected=results.filter(r=>checked.has(r.id)).length;
  $('#selected').textContent=selected+' selected'+(checked.size>selected?' · '+(checked.size-selected)+' hidden':'');
  $('#uncheck').disabled=!checked.size;
  $('#copy').disabled=!results.length||(!selected&&checked.size>0);
  $('#copy').textContent=checked.size?'Copy selected':'Copy filtered';
  const boxes=[...document.querySelectorAll('tbody input')];
  master.disabled=!boxes.length;
  master.checked=boxes.length>0&&boxes.every(x=>x.checked);
  master.indeterminate=!master.checked&&boxes.some(x=>x.checked);
  $('#message').textContent='';
}
function renderTable(){
  const limit=Number($('#limit').value);
  const offset=page*limit;
  const current=results.slice(offset,offset+limit);
  $('#count').textContent=current.length?(offset+1)+'–'+(offset+current.length)+' of '+mentions(results.length):'No matching mentions. Try clearing filters.';
  $('#prev').disabled=$('#prev2').disabled=!page;
  $('#forward').disabled=$('#forward2').disabled=offset+limit>=results.length;
  $('tbody').replaceChildren();
  for(const r of current){
    const tr=element('tr',$('tbody'));
    const box=element('input',element('td',tr));
    box.type='checkbox';box.checked=checked.has(r.id);
    box.setAttribute('aria-label','Select mention '+(r.id+1));
    box.onchange=()=>{box.checked?checked.add(r.id):checked.delete(r.id);updateSelection();};
    for(const k of keys){
      const td=element('td',tr,r[k]);
      td.dataset.label=fields[k];
      if(k==='sentiment')dot(td,r[k]);
    }
    tr.onclick=e=>{if(e.target!==box&&!window.getSelection().toString())box.click();};
  }
  master.onchange=()=>{
    for(const r of current)master.checked?checked.add(r.id):checked.delete(r.id);
    renderTable();
  };
  updateSelection();
}
function clearFilters(){
  for(const f of Object.values(filters))f.value='';
  $('#search').value='';
}
$('#clear').onclick=()=>{clearFilters();refresh();};
$('#uncheck').onclick=()=>{checked.clear();renderTable();};
$('#search').oninput=$('#limit').onchange=refresh;
for(const id of ['prev','forward','prev2','forward2']){
  $('#'+id).onclick=()=>{
    page+=id.startsWith('prev')?-1:1;
    renderTable();
    if(id.endsWith('2'))$('.pages').scrollIntoView();
  };
}
$('#copy').onclick=async()=>{
  const data=checked.size?results.filter(r=>checked.has(r.id)):results;
  const text=[Object.values(fields),...data.map(r=>keys.map(k=>r[k].replace(/[\r\n\t]+/g,' ').replace(/^(?=\s*[=+@-])/,"'")))].map(a=>a.join('\t')).join('\n');
  try {
    await navigator.clipboard.writeText(text);
    $('#message').textContent='Copied '+data.length+(data.length===1?' row.':' rows.');
  } catch {
    const area=element('textarea',document.body);
    area.value=text;area.select();
    if(document.execCommand('copy')){area.remove();$('#message').textContent='Copied '+data.length+(data.length===1?' row.':' rows.');}
    else $('#message').textContent='Copy the selected text below.';
  }
  $('#selected').textContent=$('#message').textContent;
};
function view(name){
  for(const b of document.querySelectorAll('[data-view]')){
    const active=b.dataset.view===name;
    b.setAttribute('aria-pressed',active);
    $('#'+b.dataset.view).hidden=!active;
  }
  $('#key').hidden=name!=='overview';
}
for(const b of document.querySelectorAll('[data-view]'))b.onclick=()=>view(b.dataset.view);
$('#read').onclick=()=>{
  clearFilters();
  checked.clear();
  filters.category.value=category.value;
  filters.sentiment.value=filter;
  refresh();
  view('comments');
  $('.tabs').scrollIntoView();
  $('#search').focus({preventScroll:true});
};
$('#app').hidden=false;
bars();
changeCategory();
refresh();
$('#error').hidden=true;

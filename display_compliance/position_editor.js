// Streamlit v2 component. No remote scripts and no untrusted HTML insertion.
export default function(component) {
  const {parentElement, data, setTriggerValue} = component;
  const root = parentElement.querySelector('.placement-editor');
  root.replaceChildren();
  const ns = 'http://www.w3.org/2000/svg';
  const toolbar = document.createElement('div');
  toolbar.style.cssText = 'display:flex;gap:8px;flex-wrap:wrap;margin:8px 0';
  root.append(toolbar);
  let mode = 'select', selected = null, drag = null;
  let boxes = data.boxes.map(b => ({id:b.id, bbox:[...b.bbox]}));
  const makeButton = (label, action) => {
    const b = document.createElement('button'); b.textContent = label;
    b.onclick = action; toolbar.append(b); return b;
  };
  const note = document.createElement('p'); note.setAttribute('aria-live','polite');
  note.textContent = 'Select a box to move it. Drag its corner handles to resize. Choose Draw missing box to add a lane. Changes are unsaved until Save corrections.';
  root.append(note);
  const viewport = document.createElement('div');
  viewport.style.cssText = 'width:100%;max-height:700px;overflow:auto;border:1px solid #888';
  const svg = document.createElementNS(ns,'svg');
  svg.setAttribute('viewBox',`0 0 ${data.width} ${data.height}`);
  svg.style.cssText = 'width:100%;height:auto;display:block;touch-action:none;user-select:none';
  svg.setAttribute('aria-label','Placement map visual editor');
  const image = document.createElementNS(ns,'image');
  image.setAttribute('href',data.image); image.setAttribute('width',data.width); image.setAttribute('height',data.height);
  svg.append(image);
  const layer = document.createElementNS(ns,'g'); svg.append(layer);
  viewport.append(svg); root.append(viewport);
  function render() {
    layer.replaceChildren();
    boxes.forEach((b,i) => {
      const [x,y,w,h] = b.bbox;
      const rect = document.createElementNS(ns,'rect');
      for(const [k,v] of Object.entries({x,y,width:w,height:h,fill:'transparent',stroke:b.id===selected?'#ffea00':'#00ff8c','stroke-width':Math.max(2,data.width/450)})) rect.setAttribute(k,v);
      rect.dataset.id=b.id; layer.append(rect);
      const text = document.createElementNS(ns,'text');
      text.setAttribute('x',x+3); text.setAttribute('y',y+Math.max(15,data.width/50));
      text.setAttribute('font-size',Math.max(14,data.width/50)); text.setAttribute('fill','#fff');
      text.setAttribute('stroke','#000'); text.setAttribute('stroke-width','0.6');
      text.style.pointerEvents='none'; text.textContent=String(i+1); layer.append(text);
      if(b.id===selected) {
        for(const [corner,px,py] of [['nw',x,y],['ne',x+w,y],['sw',x,y+h],['se',x+w,y+h]]) {
          const handle=document.createElementNS(ns,'rect'), size=data.width/65;
          for(const [k,v] of Object.entries({x:px-size/2,y:py-size/2,width:size,height:size,fill:'#ffea00'})) handle.setAttribute(k,v);
          handle.dataset.id=b.id; handle.dataset.corner=corner;
          layer.append(handle);
        }
      }
    });
  }
  makeButton('Select / move',()=>{mode='select'; note.textContent='Select a box; drag to move or use a corner handle to resize.';});
  makeButton('Draw missing box',()=>{mode='draw'; note.textContent='Drag across the missing front-facing product lane.';});
  makeButton('Delete selected',()=>{boxes=boxes.filter(b=>b.id!==selected);selected=null;render();});
  makeButton('Reset unsaved edits',()=>{boxes=data.boxes.map(b=>({id:b.id,bbox:[...b.bbox]}));selected=null;render();});
  makeButton('Save corrections',()=>{
    if(boxes.some(b=>b.bbox[2]<1||b.bbox[3]<1)){note.textContent='Remove or resize empty boxes before saving.';return;}
    // SVG viewBox coordinates are original pixels even at browser zoom/scroll.
    setTriggerValue('edits',{coordinate_space:'display_pixels_xywh',width:data.width,height:data.height,
      side_id:data.side_id,revision:data.revision,boxes:boxes.map(b=>({id:b.id,bbox:b.bbox}))});
  });
  const zoom = document.createElement('input'); zoom.type='range';zoom.min='100';zoom.max='300';zoom.value='100';
  zoom.setAttribute('aria-label','Image zoom');
  zoom.oninput=()=>{svg.style.width=zoom.value+'%';}; toolbar.append(zoom);
  const point = e => {
    const p=svg.createSVGPoint();p.x=e.clientX;p.y=e.clientY;
    const q=p.matrixTransform(svg.getScreenCTM().inverse());
    return [Math.max(0,Math.min(data.width,q.x)),Math.max(0,Math.min(data.height,q.y))];
  };
  svg.onpointerdown=e=>{
    if(e.button!==0) return;
    const [x,y]=point(e); svg.setPointerCapture(e.pointerId);
    if(mode==='draw') {
      const b={id:'new:'+crypto.randomUUID(),bbox:[x,y,0,0]}; boxes.push(b);selected=b.id;
      drag={kind:'draw',start:[x,y],box:b};
    } else {
      const id=e.target.dataset.id;selected=id||null;
      const b=boxes.find(b=>b.id===id);
      if(b) drag={kind:e.target.dataset.corner?'resize':'move',corner:e.target.dataset.corner,start:[x,y],initial:[...b.bbox],box:b};
    }
    render(); e.preventDefault();
  };
  svg.onpointermove=e=>{
    if(!drag) return;
    const [x,y]=point(e), [sx,sy]=drag.start;
    if(drag.kind==='draw') drag.box.bbox=[Math.min(sx,x),Math.min(sy,y),Math.abs(x-sx),Math.abs(y-sy)];
    else {
      const [bx,by,bw,bh]=drag.initial;
      if(drag.kind==='move') drag.box.bbox=[Math.max(0,Math.min(data.width-bw,bx+x-sx)),Math.max(0,Math.min(data.height-bh,by+y-sy)),bw,bh];
      else {
        const ax=drag.corner.includes('w')?bx+bw:bx, ay=drag.corner.includes('n')?by+bh:by;
        drag.box.bbox=[Math.min(ax,x),Math.min(ay,y),Math.abs(x-ax),Math.abs(y-ay)];
      }
    }
    render();
  };
  svg.onpointerup=e=>{svg.onpointermove(e);if(drag?.kind==='draw') mode='select';drag=null;};
  svg.onpointercancel=()=>{drag=null;};
  render();
  return ()=>{svg.onpointerdown=null;svg.onpointermove=null;svg.onpointerup=null;svg.onpointercancel=null;};
}

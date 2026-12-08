// Bundled editor behavior with a minimal SVG DOM; no network or image-quality claim.
const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

function fixture() {
  const values=[];
  let scale=.5, left=20, top=30;
  class Element {
    constructor(tag) {this.tag=tag; this.children=[]; this.style={}; this.dataset={}; this.attrs={};}
    append(el) {this.children.push(el);}
    replaceChildren() {this.children=[];}
    setAttribute(k,v) {this.attrs[k]=v;}
    setPointerCapture(id) {this.captured=id;}
    createSVGPoint() {return {x:0,y:0,matrixTransform(){return {x:(this.x-left)/scale,y:(this.y-top)/scale};}};}
    getScreenCTM() {return {inverse(){return {};}};}
  }
  const root = new Element('div');
  const source=fs.readFileSync('display_compliance/position_editor.js','utf8').replace('export default function','function renderEditor');
  const context=vm.createContext({document:{createElement:t=>new Element(t),createElementNS:(_,t)=>new Element(t)},crypto:{randomUUID:()=> 'test-uuid'}});
  vm.runInContext(source,context);
  const data={image:'data:image/png;base64,test',width:800,height:1000,revision:5,side_id:'front',boxes:[{id:'stable-id',bbox:[100,200,200,300]}]};
  context.renderEditor({parentElement:{querySelector:()=>root},data,setTriggerValue:(name,value)=>values.push({name,value})});
  const toolbar=root.children[0], viewport=root.children[2], svg=viewport.children[0];
  const button=label=>toolbar.children.find(b=>b.textContent===label);
  const event=(x,y,target=svg)=>({clientX:x*scale+left,clientY:y*scale+top,target,pointerId:1,button:0,preventDefault(){}});
  const drag=(from,to,target=svg)=>{svg.onpointerdown(event(...from,target));svg.onpointerup(event(...to,target));};
  const save=()=>{button('Save corrections').onclick();return JSON.parse(JSON.stringify(values.at(-1).value));};
  const layer=svg.children[1];
  return {button,drag,save,layer,svg,toolbar,scale(v){scale=v;},values};
}

test('draw uses inverse SVG transform including browser scaling, offsets, and zoom',()=>{
  for(const scale of [.25,.5,1.5]) {
    const f=fixture(); f.scale(scale); f.button('Draw missing box').onclick();
    f.drag([400,500],[600,800]);
    const saved=f.save();
    assert.deepEqual(saved.boxes[1],{id:'new:test-uuid',bbox:[400,500,200,300]});
    assert.equal(saved.revision,5); assert.equal(saved.side_id,'front');
    assert.equal(saved.width,800); assert.equal(saved.height,1000);
    assert.equal(saved.coordinate_space,'display_pixels_xywh');
  }
});

test('select, move, resize and delete preserve IDs and do not emit until save',()=>{
  const f=fixture(), rect=f.layer.children[0];
  f.drag([150,250],[200,300],rect);
  assert.equal(f.values.length,0);
  assert.deepEqual(f.save().boxes[0],{id:'stable-id',bbox:[150,250,200,300]});
  const corner=f.layer.children.find(n=>n.dataset.corner==='se');
  f.drag([350,550],[400,650],corner);
  assert.deepEqual(f.save().boxes[0],{id:'stable-id',bbox:[150,250,250,400]});
  f.button('Delete selected').onclick(); assert.deepEqual(f.save().boxes,[]);
  f.button('Reset unsaved edits').onclick();
  assert.deepEqual(f.save().boxes[0],{id:'stable-id',bbox:[100,200,200,300]});
});

test('draw and move clamp to original image bounds and zoom remains local',()=>{
  const f=fixture(); f.button('Draw missing box').onclick();
  f.drag([700,900],[1200,1300]);
  assert.deepEqual(f.save().boxes[1].bbox,[700,900,100,100]);
  const zoom=f.toolbar.children.find(n=>n.type==='range'); zoom.value='200';zoom.oninput();
  assert.equal(f.svg.style.width,'200%');
});

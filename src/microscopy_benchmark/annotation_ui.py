"""Browser canvas for user-reviewed native-plane nuclear training crops."""

import base64
import hashlib
import io
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

from microscopy_benchmark.annotation import apply_edit, save_annotation
from microscopy_benchmark.multichannel import bundle_run
from microscopy_benchmark.panels import display_scale

CANVAS_JS = r"""
export default function({parentElement, data, setTriggerValue}) {
  const canvas=parentElement.querySelector('canvas'), ctx=canvas.getContext('2d');
  const tool=parentElement.querySelector('[data-tool]');
  const selected=parentElement.querySelector('[data-label]');
  const status=parentElement.querySelector('[data-status]');
  const image=new Image(); let points=[],drawing=false;
  canvas.width=data.width; canvas.height=data.height;
  const idAt=(x,y)=>data.labels[Math.floor(y)*data.width+Math.floor(x)] || 0;
  function draw() {
    ctx.clearRect(0,0,canvas.width,canvas.height); ctx.drawImage(image,0,0);
    const pixels=ctx.getImageData(0,0,data.width,data.height);
    for(let y=0;y<data.height;y++) for(let x=0;x<data.width;x++) {
      const id=idAt(x,y); if(!id)continue;
      const edge=x===0||y===0||x===data.width-1||y===data.height-1||
        idAt(x-1,y)!==id||idAt(x+1,y)!==id||idAt(x,y-1)!==id||idAt(x,y+1)!==id;
      const i=(y*data.width+x)*4;
      if(edge){ pixels.data[i]=255; pixels.data[i+1]=(id*71)%160; pixels.data[i+2]=255; }
    }
    ctx.putImageData(pixels,0,0);
    if(points.length) {
      ctx.strokeStyle='#00ffff';ctx.fillStyle='#00ffff';ctx.lineWidth=1;
      ctx.beginPath();ctx.moveTo(...points[0]);points.slice(1).forEach(p=>ctx.lineTo(...p));ctx.stroke();
      points.forEach(p=>{ctx.beginPath();ctx.arc(...p,1.5,0,Math.PI*2);ctx.fill();});
    }
  }
  function coordinate(e) {
    const box=canvas.getBoundingClientRect();
    return [Math.max(0,Math.min(data.width-1,(e.clientX-box.left)*data.width/box.width)),
            Math.max(0,Math.min(data.height-1,(e.clientY-box.top)*data.height/box.height))];
  }
  canvas.onpointerdown=e=>{
    const p=coordinate(e);canvas.setPointerCapture(e.pointerId);
    if(tool.value==='select'){
      selected.value=idAt(...p);status.textContent='Selected label '+selected.value;return;
    }
    points.push(p);drawing=tool.value==='split';draw();
  };
  canvas.onpointermove=e=>{
    const p=coordinate(e);
    if(drawing){points.push(p);draw();}
    status.textContent=`x=${Math.floor(p[0])}, y=${Math.floor(p[1])}, label=${idAt(...p)}`;
  };
  canvas.onpointerup=()=>{drawing=false;};
  canvas.onpointercancel=()=>{drawing=false;};
  tool.onchange=()=>{points=[];draw();};
  parentElement.querySelector('[data-clear]').onclick=()=>{points=[];draw();};
  parentElement.querySelector('[data-apply]').onclick=()=>{
    setTriggerValue('edit',{tool:tool.value,points,label_id:Number(selected.value),
      case_id:data.case_id,nonce:crypto.randomUUID()});
  };
  image.onload=draw;image.src=data.image;
  return ()=>{canvas.onpointerdown=null;canvas.onpointermove=null;canvas.onpointerup=null;};
}
"""

EDITOR = st.components.v2.component(
    "nuclear_instance_editor",
    html="""<div class="tools"><label>Tool <select data-tool>
    <option value="select">Select label</option><option value="add">Add polygon</option>
    <option value="redraw">Redraw selected label</option>
    <option value="merge">Merge clicked labels</option>
    <option value="delete">Delete clicked label</option>
    <option value="split">Split with line</option>
    </select></label><label>Label ID <input data-label type="number" min="0" value="0"></label>
    <button data-clear>Clear pending points</button><button data-apply>Apply edit</button></div>
    <p data-status>Choose a tool. Changes are applied only with Apply edit.</p>
    <canvas aria-label="Nuclear annotation canvas"></canvas>""",
    css=""".tools{display:flex;gap:10px;flex-wrap:wrap;align-items:center}
    select,input,button{font:inherit;padding:6px;border-radius:5px}input{width:70px}
    canvas{width:min(100%,768px);height:auto;image-rendering:pixelated;touch-action:none;
    border:1px solid #777;cursor:crosshair}p{font-size:13px} """,
    js=CANVAS_JS,
)


def render_annotation(channels, result, path, selection, panel, settings, fingerprint, project):
    with st.expander("Correct DAPI / nuclei masks for training", expanded=False):
        nuclei = [m.name for m in panel.markers if "nuclei" in m.roles and m.name in channels]
        if not nuclei:
            st.info("Assign a nuclear marker and analyze the selected plane first.")
            return
        marker = st.selectbox("Nuclear marker to annotate", nuclei, key="ann_marker")
        height, width = channels[marker].shape
        cols = st.columns(3)
        size = cols[0].selectbox("Crop size (pixels)", [128, 256, 512], index=1, key="ann_size")
        size = min(size, height, width)
        x = cols[1].number_input(
            "Crop left X", 0, width - size, min(256, width - size), key="ann_x"
        )
        y = cols[2].number_input(
            "Crop top Y", 0, height - size, min(256, height - size), key="ann_y"
        )
        initial = result["masks"][marker][y : y + size, x : x + size]
        token = hashlib.sha256(
            (fingerprint + marker + str((x, y, size))).encode() + initial.tobytes()
        ).hexdigest()
        state = st.session_state.get("annotation_draft")
        replace = True
        if state and state["edits"]:
            replace = st.checkbox(
                "Discard the current edits and restart from this prediction",
                key=f"ann_replace_{state['case_id']}_{state['revision']}",
            )
        if st.button("Start correction crop", key="ann_start", disabled=not replace):
            state = {
                "case_id": token,
                "labels": initial.copy(),
                "edits": [],
                "undo": [],
                "revision": 0,
            }
            st.session_state["annotation_draft"] = state
        if not state or state["case_id"] != token:
            st.info(
                "Choose a crop and click Start correction crop. "
                "Changing the plane or settings requires a new draft."
            )
            return
        st.caption(
            "Select: click to read a label ID. Add/Redraw: click polygon vertices, then Apply. "
            "Merge: click each fragment. Delete: click one object. Split: drag across one "
            "object, extending past both boundaries. All edits have Undo."
        )
        native = channels[marker][y : y + size, x : x + size]
        stream = io.BytesIO()
        Image.fromarray((display_scale(native) * 255).astype(np.uint8)).save(stream, format="PNG")
        editor = EDITOR(
            data={
                "width": size,
                "height": size,
                "labels": state["labels"].ravel().tolist(),
                "case_id": token,
                "image": "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode(),
            },
            key=f"ann_canvas_{token}_{state['revision']}",
            on_edit_change=lambda: None,
        )
        event = editor.edit
        if (
            event
            and event.get("case_id") == token
            and event.get("nonce") != state.get("last_nonce")
        ):
            state["last_nonce"] = event.get("nonce")
            try:
                updated = apply_edit(state["labels"], event)
                state["undo"].append(state["labels"].copy())
                state["undo"] = state["undo"][-20:]
                state["labels"] = updated
                state["edits"].append(event)
                state["revision"] += 1
                st.rerun()
            except ValueError as error:
                st.error(str(error))
        if st.button("Undo last edit", key="ann_undo", disabled=not state["undo"]):
            state["labels"] = state["undo"].pop()
            state["edits"].pop()
            state["revision"] += 1
            st.rerun()
        st.write(
            f"{len(np.unique(state['labels'][state['labels'] > 0]))} instances • "
            f"{len(state['edits'])} edits"
        )
        reviewer = st.text_input("Reviewer name / initials", key="ann_reviewer")
        mouse = st.text_input(
            "Mouse ID (same animal = same ID across files/slices)", key="ann_mouse"
        )
        partition = st.selectbox(
            "Dataset partition", ["development", "validation", "test"], key="ann_partition"
        )
        reviewed = st.checkbox(
            "I reviewed the entire crop, including missed and false detections",
            key=f"ann_reviewed_{token}_{state['revision']}",
        )
        destination = st.text_input(
            "Annotation output folder", str(Path(project) / "results/annotations"), key="ann_output"
        )
        if st.button("Save reviewed annotation", key="ann_save"):
            try:
                with Path(path).open("rb") as handle:
                    source_hash = hashlib.file_digest(handle, "sha256").hexdigest()
                metadata = {
                    "source": str(path),
                    "source_sha256": source_hash,
                    "selection": selection,
                    "marker": marker,
                    "panel": panel.model_dump(mode="json"),
                    "initial_settings": settings.model_dump(mode="json"),
                    "crop": {"x0": x, "y0": y, "x1": x + size, "y1": y + size},
                    "reviewer": reviewer,
                    "mouse_id": mouse,
                    "partition": partition,
                    "reviewed": reviewed,
                }
                # Save only the reviewed crop; outside pixels are not reviewed negatives.
                saved = save_annotation(
                    native, state["labels"], metadata, Path(destination), edits=state["edits"]
                )
                st.session_state["annotation_saved"] = (
                    token,
                    state["revision"],
                    str(saved),
                    bundle_run(saved),
                )
            except (ValueError, OSError) as error:
                st.error(str(error))
        saved = st.session_state.get("annotation_saved")
        if saved and saved[:2] == (token, state["revision"]):
            st.success(f"Saved reviewed crop: {saved[2]}")
            st.download_button(
                "Download annotation ZIP",
                saved[3],
                "reviewed-annotation.zip",
                mime="application/zip",
            )
        st.caption(
            "Training has not started. Corrections are user-reviewed labels; model accuracy "
            "will be tested on separately reserved mice. Never train on the test partition."
        )

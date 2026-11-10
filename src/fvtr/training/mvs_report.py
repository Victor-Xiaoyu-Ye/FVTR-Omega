"""Self-contained fixed-window GT review from published, numeric run artifacts."""

import base64
import html
import json
from pathlib import Path

import numpy as np

from fvtr.io.artifacts import atomic_json
from fvtr.io.storage import join


DATASET_LABELS = {
    "mvs_synth": {
        "name": "MVS-Synth",
        "schema": "fvtr-mvs-review-v1",
        "supervision": "合成场景 GT；仅有限正深度和非 padding 区域有效",
        "interpretation": "Synthetic GT, same fixed windows; normalized scene coordinates, no ICP or per-output scale fit. Not an unseen-data or SOTA claim.",
    },
    "scannetpp": {
        "name": "ScanNet++ v2",
        "schema": "fvtr-scannetpp-review-v1",
        "supervision": "扫描网格渲染 GT；仅有限正深度、匿名掩码允许区域和非 padding 区域有效",
        "interpretation": "ScanNet++ v2 rendered mesh GT with anonymization-valid masks, same fixed windows; metric source depth but scene-normalized evaluation, no ICP or per-output scale fit. Internal adaptation split, not an unseen-data or SOTA claim.",
    },
}


def _read(storage, roots, relative, *, control=False):
    errors = []
    for root in roots:
        try:
            reader = storage.read_control if control else storage.read_bytes
            return reader(join(root, relative))
        except Exception as exc:
            errors.append({"root": root, "path": relative, "error": str(exc)})
    raise IOError(f"Missing required comparison artifact: {errors}")


def cloud_vertices(payload, limit=3000):
    """Decode only our bounded XYZ/RGB PLY format; never execute source data."""
    marker = b"end_header\n"
    end = payload.find(marker, 0, 4096)
    if end < 0:
        raise ValueError("Missing bounded PLY header")
    header = payload[:end].decode("ascii")
    lines = header.splitlines()
    properties = [line for line in lines if line.startswith("property ")]
    if "format binary_little_endian 1.0" not in lines or properties != [
        "property float x",
        "property float y",
        "property float z",
        "property uchar red",
        "property uchar green",
        "property uchar blue",
    ]:
        raise ValueError("Unsupported preview point-cloud layout")
    counts = [
        int(line.split()[-1]) for line in lines if line.startswith("element vertex ")
    ]
    if len(counts) != 1 or not 0 < counts[0] <= 1_000_000:
        raise ValueError("Invalid preview vertex count")
    dtype = np.dtype(
        [
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ]
    )
    raw = payload[end + len(marker) :]
    if len(raw) != counts[0] * dtype.itemsize:
        raise ValueError("Truncated or oversized PLY payload")
    data = np.frombuffer(raw, dtype=dtype)
    data = data[:: max(1, int(np.ceil(len(data) / limit)))]
    xyz = np.column_stack([data[k] for k in ("x", "y", "z")])
    if not np.isfinite(xyz).all():
        raise ValueError("Nonfinite preview cloud")
    rgb = np.column_stack([data[k] for k in ("red", "green", "blue")])
    return np.column_stack([np.round(xyz, 5), rgb]).tolist()


def build_report(storage, roots, output, *, expected_dataset=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    run = json.loads(_read(storage, roots, "run.json", control=True))
    contract = run["contract"]
    config = run["config"]
    dataset = config["data"].get("dataset")
    if dataset not in DATASET_LABELS:
        raise ValueError("This review requires an MVS-Synth or ScanNet++ data contract")
    if expected_dataset is not None and dataset != expected_dataset:
        raise ValueError(f"Review dataset differs: {dataset} != {expected_dataset}")
    description = DATASET_LABELS[dataset]
    if config["data"].get("views") not in (2, 4, 8, 16):
        raise ValueError(
            "This before/after report requires a two/four/eight/sixteen-view primary protocol"
        )
    metrics = [
        json.loads(line)
        for line in _read(storage, roots, "metrics.jsonl", control=True).splitlines()
        if line
    ]
    primary = sorted(
        [row for row in metrics if row.get("phase") == "val"],
        key=lambda row: row["step"],
    )
    steps = [row["step"] for row in primary]
    if not steps or steps[0] != 0 or len(steps) != len(set(steps)):
        raise ValueError(
            "Review needs one fixed-window evaluation at each step, including 0"
        )
    final = max(steps)
    if final <= 0:
        raise ValueError("No post-initialization evaluation is available")
    indices = config["evaluation"]["preview_sample_indices"]
    world = contract["world_size"]
    cases = []
    for index in indices:
        rank = index % world
        prefix = "" if rank == 0 else f"workers/rank{rank}/"
        versions = []
        for step in (0, final):
            folder = f"{prefix}samples/step_{step:08d}/sample_{index:06d}"
            sample = json.loads(
                _read(storage, roots, folder + "/sample.json", control=True)
            )
            if sample["step"] != step or sample["sample_index"] != index:
                raise ValueError("Preview identity differs from requested fixed window")
            image = _read(storage, roots, folder + "/comparison.png")
            if not image.startswith(b"\x89PNG\r\n\x1a\n"):
                raise ValueError("Preview is not a PNG")
            versions.append(
                dict(
                    sample=sample,
                    image="data:image/png;base64," + base64.b64encode(image).decode(),
                    predicted=cloud_vertices(
                        _read(storage, roots, folder + "/predicted_scene.ply")
                    ),
                    target=cloud_vertices(
                        _read(storage, roots, folder + "/target_scene.ply")
                    ),
                )
            )
        before, after = versions
        identity_keys = (
            "scene_id",
            "frame_ids",
            "reference_index",
            "network_resolution",
        )
        if any(before["sample"][key] != after["sample"][key] for key in identity_keys):
            raise ValueError(
                "Cannot compare different scene/frame/reference identities"
            )
        if not np.allclose(
            before["sample"]["depth_color_range"],
            after["sample"]["depth_color_range"],
            rtol=1e-6,
            atol=1e-8,
        ):
            raise ValueError("Before/after depth color ranges differ")
        if before["target"] != after["target"]:
            raise ValueError("Before/after normalized GT clouds differ")
        cases.append(dict(index=index, before=before, after=after))
    summary = dict(
        schema=description["schema"],
        dataset=dataset,
        initial_step=0,
        final_step=final,
        contract_sha256=run["contract_sha256"],
        initialization=contract.get("initialization"),
        data=config["data"],
        training=config["train"],
        model=contract["model"],
        evaluations=primary,
        extra_evaluations=[r for r in metrics if r.get("phase", "").startswith("val_")],
        evaluation=config["evaluation"],
        preview_indices=indices,
        source_roots=roots,
        interpretation=description["interpretation"],
    )
    atomic_json(output / "summary.json", summary)
    (output / "report.html").write_text(_render(summary, cases), encoding="utf-8")
    return summary


def _render(summary, cases):
    description = DATASET_LABELS[summary["data"]["dataset"]]
    dataset_name = html.escape(description["name"])
    supervision = html.escape(description["supervision"])
    height, width = summary["data"].get(
        "content_resolution", summary["data"]["resolution"]
    )
    net_h, net_w = summary["data"]["resolution"]
    before, after = summary["evaluations"][0], summary["evaluations"][-1]
    labels = {
        "depth_absrel": "AbsRel ↓",
        "depth_delta1": "δ1 ↑",
        "camera_relative_rotation_deg": "相对旋转误差 ° ↓",
        "camera_translation_l1": "归一化相机平移 L1 ↓",
        "scene_point_l1": "归一化点 L1 ↓",
        "scene_point_l2": "归一化点 L2 ↓",
        "depth_edge_absrel": "边缘 AbsRel ↓",
        "surface_normal_loss": "有效连续表面法向误差 ↓",
        "coarse_depth_absrel": "细化前 AbsRel ↓",
        "valid_fraction": "监督有效比例",
    }
    rows = []
    for key, label in labels.items():
        a, b = before.get(key), after.get(key)
        show = lambda x: f"{x:.5f}" if isinstance(x, (int, float)) else "未提供"
        rows.append(f"<tr><td>{label}</td><td>{show(a)}</td><td>{show(b)}</td></tr>")
    nested = []
    extra_rows = summary.get("extra_evaluations", [])
    for phase in sorted({r["phase"] for r in extra_rows}):
        values = sorted(
            [r for r in extra_rows if r["phase"] == phase], key=lambda r: r["step"]
        )
        if (
            not values
            or values[0]["step"] != 0
            or values[-1]["step"] != summary["final_step"]
        ):
            raise ValueError("Additional evaluation needs both step0 and final results")
        body = []
        for key, label in labels.items():
            a, b = values[0].get(key), values[-1].get(key)
            show = lambda x: (
                f"{x:.5f}" if isinstance(x, (int, float)) else "不适用/未提供"
            )
            body.append(
                f"<tr><td>{label}</td><td>{show(a)}</td><td>{show(b)}</td></tr>"
            )
        independent = any(
            x.get("data_override") and "val_" + x["name"] == phase
            for x in summary.get("evaluation", {}).get("additional", [])
        )
        anchor_label = "沿用 4 帧阶段固定窗口的" if independent else "嵌套"
        nested.append(
            f"<h3>{anchor_label} {html.escape(phase.removeprefix('val_'))} 验证</h3>"
            "<table><tr><th>指标</th><th>step 0</th><th>final</th></tr>"
            + "".join(body)
            + "</table>"
        )
    cards = []
    for n, case in enumerate(cases):
        info = case["before"]["sample"]
        cards.append(f'''<section class="case"><h2>场景 {html.escape(info["scene_id"])}
        <small>固定窗口 {case["index"]} · {html.escape(" / ".join(info["frame_ids"]))}</small></h2>
        <p class="columns">每行依次：RGB　｜　GT 深度　｜　预测深度（全图）　｜　AbsRel 误差（蓝 0 → 红 ≥1）</p>
        <h3>完整父权重初始化 · step 0</h3><img src="{case["before"]["image"]}" alt="初始化预测与GT">
        <h3>{dataset_name} 微调 · step {summary["final_step"]}</h3><img src="{case["after"]["image"]}" alt="微调预测与GT">
        <div class="clouds"><div>GT<canvas data-case="{n}" data-kind="target"></canvas></div>
        <div>初始化预测<canvas data-case="{n}" data-kind="before"></canvas></div>
        <div>微调预测<canvas data-case="{n}" data-kind="after"></canvas></div></div>
        <p class="note">拖动旋转，滚轮缩放；同组共用视角。GT 有效区、原像素步长 8，显示最多 3000 点；
        共享归一化参考坐标，无 ICP 或独立尺度拟合。完整数值与 PLY 保存在 samples。</p></section>''')
    clouds = []
    for case in cases:
        target = case["before"]["target"]
        xyz = np.asarray(target)[:, :3]
        lo, hi = np.quantile(xyz, [0.02, 0.98], axis=0)
        clouds.append(
            dict(
                target=target,
                before=case["before"]["predicted"],
                after=case["after"]["predicted"],
                center=((lo + hi) / 2).tolist(),
                extent=float(max(np.max(hi - lo), 1e-4)),
            )
        )
    settings = {
        key: summary[key] for key in ("initialization", "data", "training", "model")
    }
    page = (
        """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>__DATASET__ · FVTR-Ω</title>
<style>body{margin:0;background:#f3f5f7;color:#183045;font:16px/1.6 system-ui,"Microsoft YaHei",sans-serif}
main{max-width:1320px;margin:auto;padding:36px 24px}h1{font-size:36px;margin-bottom:6px}h2{font-size:24px}
.lead{color:#566e7b}section,header{background:white;padding:28px;margin-bottom:24px;border-radius:14px}
small{display:block;color:#647786;font-weight:400;font-size:14px}img{display:block;width:100%;height:auto;border:1px solid #e0e8ec}
table{border-collapse:collapse;width:100%;max-width:760px}td,th{text-align:left;padding:10px 16px;border-bottom:1px solid #e1e7eb}
th{background:#eef4f5}.clouds{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-top:22px}
canvas{display:block;width:100%;height:300px;background:#0d1726;touch-action:none;border-radius:8px;cursor:grab}
.note,.columns{color:#58717d;font-size:14px}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px}
@media(max-width:760px){main{padding:12px}.clouds{grid-template-columns:1fr}h1{font-size:27px}section,header{padding:16px}}
</style><main><header><small>FVTR-Ω / __DATASET__ / 固定窗口对比</small><h1>原生分辨率 · 双帧重建微调</h1>
<p class="lead">1920×1080 内容，上下各补 4 像素至 1920×1088；FastViT → 可学习恢复 → Ω / DPT；SP=1。</p>
<p>比较同一模型微调前后的表现。监督来自__SUPERVISION__。源深度为米制，评价深度与点坐标按场景尺度归一化。
当前使用内部适应划分，本页不代表未见场景泛化、Ω/DA3 对比或推理加速结论。</p></header>
<section><h2>固定验证集</h2><table><thead><tr><th>指标</th><th>初始化 step 0</th><th>微调 step """
        + str(summary["final_step"])
        + """</th></tr></thead><tbody>"""
        + "".join(rows)
        + """</tbody></table>
<p class="note">数值来自完整固定验证窗口；下方为预先指定的定性样例，不按效果挑图。</p>"""
        + "".join(nested)
        + '<p class="note">不同帧数指标覆盖的帧集合不同，场景归一化尺度也可能不同；分别比较同协议 step 0 与 final。'
        "嵌套验证不替代相同预算的双帧续训对照，不能把全部增益归因增加帧数。</p></section>"
        + "".join(cards)
        + """<section><details><summary>模型、数据、初始化与训练设置</summary><pre>"""
        + html.escape(json.dumps(settings, ensure_ascii=False, indent=2))
        + """</pre></details></section></main>
<script>const clouds="""
        + json.dumps(clouds, separators=(",", ":")).replace("<", "\\u003c")
        + """;
const states=clouds.map(()=>({yaw:0,pitch:0,zoom:1}));
function drawGroup(index){document.querySelectorAll(`canvas[data-case="${index}"]`).forEach(draw)}
function draw(canvas){const index=Number(canvas.dataset.case), group=clouds[index],state=states[index];
const dpr=devicePixelRatio||1,w=canvas.clientWidth,h=canvas.clientHeight;canvas.width=w*dpr;canvas.height=h*dpr;
const ctx=canvas.getContext('2d');ctx.scale(dpr,dpr);ctx.fillStyle='#0d1726';ctx.fillRect(0,0,w,h);
const cy=Math.cos(state.yaw),sy=Math.sin(state.yaw),cp=Math.cos(state.pitch),sp=Math.sin(state.pitch);
const scale=Math.min(w,h)*.85*state.zoom/group.extent;
const points=group[canvas.dataset.kind].map(p=>{const x=p[0]-group.center[0],y=p[1]-group.center[1],z=p[2]-group.center[2];
const xx=cy*x+sy*z,zz=-sy*x+cy*z;return [w/2+xx*scale,h/2+(cp*y-sp*zz)*scale,sp*y+cp*zz,p[3],p[4],p[5]]}).sort((a,b)=>b[2]-a[2]);
for(const p of points){ctx.fillStyle=`rgb(${p[3]},${p[4]},${p[5]})`;ctx.fillRect(p[0],p[1],1.8,1.8)}}
document.querySelectorAll('canvas').forEach(c=>{let last=null;const i=Number(c.dataset.case);
c.onpointerdown=e=>{last=[e.clientX,e.clientY];c.setPointerCapture(e.pointerId)};
c.onpointermove=e=>{if(!last)return;states[i].yaw+=(e.clientX-last[0])*.008;states[i].pitch+=(e.clientY-last[1])*.008;last=[e.clientX,e.clientY];drawGroup(i)};
c.onpointerup=()=>last=null;c.onpointercancel=()=>last=null;
c.addEventListener('wheel',e=>{e.preventDefault();states[i].zoom=Math.max(.1,Math.min(12,states[i].zoom*Math.exp(-e.deltaY*.001)));drawGroup(i)},{passive:false});draw(c)});
window.addEventListener('resize',()=>clouds.forEach((_,i)=>drawGroup(i)));
</script></html>"""
    )
    return (
        page.replace("__DATASET__", dataset_name)
        .replace("__SUPERVISION__", supervision)
        .replace(
            "原生分辨率 · 双帧重建微调",
            f"{width}×{height} · {summary['data']['views']}帧重建微调",
        )
        .replace(
            "1920×1080 内容，上下各补 4 像素至 1920×1088；",
            f"{width}×{height} 内容，网络输入 {net_w}×{net_h}；",
        )
    )

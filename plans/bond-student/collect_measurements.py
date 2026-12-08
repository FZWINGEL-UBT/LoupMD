"""Collect source-bound native metrics, alternating-order timings and training outcomes."""
import hashlib
import json
import re
from pathlib import Path

dest=Path(__file__).resolve().parent
tmp=dest.parents[1]/".tmp_o"
lab=tmp/"design_local"
def identity(p):
    return {"path":p.relative_to(tmp.parent).as_posix(),"sha256":hashlib.sha256(p.read_bytes()).hexdigest()}
def table(p):
    return {f"{split}.{precision}":dict(frames=int(nf),atoms=int(na),energy=float(e),force=float(f),stress=float(s))
            for split,precision,nf,na,e,f,s in re.findall(
            r"^EFS (\w+)\.(\w+) (\d+) frames (\d+) atoms ([\d.e+-]+) ([\d.e+-]+) ([\d.e+-]+)",
            p.read_text(),re.M|re.I)}
def result(p,key):
    rows=[s[len(key)+1:] for s in p.read_text(errors="replace").splitlines() if s.startswith(key+" ")]
    return json.loads(rows[-1]) if rows else None
def collect_logs(files, key):
    return {p.stem:dict(source=identity(p),result=row) for p in sorted(files)
            if (row:=result(p,key)) is not None}
report={"native_units":{"energy":"meV/atom","force":"meV/angstrom","stress":"meV/angstrom^3"},
        "timing_unit":"ns/atom-step, RTX 5060 Ti","efs":{},"weights":{}}
orig=tmp/"design_resid/exports"
sets={"original":orig/"s23n05w/efs/export.log","balanced":orig/"water_balanced_tail/efs/export.log",
      "wave":tmp/"design_wave15/efs_wave_1.log","close_aware":lab/"efs/closeaware/log",
      "wave_balanced":lab/"efs/wavebalanced/log"}
for p in (lab/"efs").glob("*/log"):
    if p not in sets.values(): sets[p.parent.name]=p
for p in (lab/"fresh").glob("*/log"):
    sets["independent_"+p.parent.name]=p
for name,p in sets.items():
    if p.is_file() and (rows:=table(p)):
        report["efs"][name]=dict(source=identity(p),metrics=rows)
report["timings"]=collect_logs((lab/"bench").glob("*.log"),"RESULT_WS_MD")
report["wave_timings"]=collect_logs((tmp/"design_wave15").glob("md_*.log"),"RESULT_WS_MD")
compact=tmp/"design_compact"
report["compact_timings"]=collect_logs((compact/"bench").glob("*.log"),"RESULT_WS_MD")
report["compact_efs"]={p.parent.name:dict(source=identity(p),metrics=table(p))
                      for p in (compact/"qualify").glob("*/eval.log") if table(p)}
report["training"]={p.parent.name:dict(source=identity(p),result=r) for p in (lab/"warm").glob("*/log")
                    if (r:=result(p,"RESULT")) is not None}
report["deployed_teacher"]={}
for p in (list(lab.glob("dg_*.json"))+list((lab/"matched").glob("*.json"))
          +list((tmp/"design_wave15").glob("probe_*.json"))+list(compact.glob("*_deployed_valid.json"))):
    record=json.loads(p.read_text())
    report["deployed_teacher"][p.stem]=dict(source=identity(p),result={
        k:record[k] for k in ("split","frames","atoms","model","dg","native_teacher","engine_teacher","engine_native")})
for p in (dest/"weights").glob("*.loupt"):
    report["weights"][p.stem]=identity(p)
report["fresh_trajectory"]=json.loads((lab/"fresh/independent.json").read_text())
rank=tmp/"design_rank4"
report["readout_compression"]={
    p.parent.name:dict(source=identity(p),metrics=table(p))
    for p in (lab/"prune").glob("*/log") if table(p)}
report["shared_radial"]={
    "validation":{p.stem:dict(source=identity(p),result=json.loads(p.read_text()))
                  for p in (rank/"score").glob("*_valid.json")},
    "timings":collect_logs((rank/"score").glob("md_*.log"),"RESULT_WS_MD"),
    "calibrated_validation":{p.stem:dict(source=identity(p),result=json.loads(p.read_text()))
                             for p in (rank/"calibrated").glob("compact_*.json")},
    "calibrated_timings":collect_logs((rank/"calibrated").glob("md_*.log"),"RESULT_WS_MD"),
    "initial":{p.parent.name:dict(source=identity(p),metrics=table(p))
               for p in (rank/"initial").glob("*/log") if table(p)},
    "training":{},
}
for p in (dest/"weights").glob("*_basis.txt"):
    report["shared_radial"]["deployed_basis"]=identity(p)
for key,p in (("factor_checks",rank/"native_checks.json"),("initial_parity",rank/"engine/smoke.json")):
    if p.is_file():
        report["shared_radial"][key]=dict(source=identity(p),result=json.loads(p.read_text()))
for key,p in (("compact_fixed",compact/"p43fit/fixed_transfer.json"),("deployed_fit_sample",lab/"dgfit/source.json")):
    if p.is_file():
        report[key]=dict(source=identity(p),result=json.loads(p.read_text()))
report["deployed_fresh"]={p.stem:dict(source=identity(p),result=json.loads(p.read_text()))
                          for p in (lab/"fresh/deployed").glob("*.json")}
for p in (rank/"warm").glob("*/log"):
    if (r:=result(p,"RESULT")) is not None:
        report["shared_radial"]["training"][p.parent.name]=dict(source=identity(p),result=r)
oxide=tmp/"design_diag"
report["oxide_ramps"]={}
for p in list((oxide/"ramps").glob("*/seed-*.log"))+list((oxide/"cap").glob("*/*/seed-*.log")):
    record=result(p,"RESULT_MD")
    if record:
        report["oxide_ramps"][p.relative_to(oxide).as_posix()]=dict(source=identity(p),result={
            k:record[k] for k in ("N","T0","T1","blocks","blown","onset_T","rmin","fmax","steps")})
temp=dest/"measurements.new"
temp.write_text(json.dumps(report,indent=2)+"\n")
temp.replace(dest/"measurements.json")

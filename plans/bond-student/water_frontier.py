"""Plot matched water force and whole-MD measurements. Run with Python + Matplotlib."""
from dataclasses import dataclass
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


HERE = Path(__file__).resolve().parent
LOCAL = HERE.parents[1] / ".tmp_o" / "design_local"
RECORDS = json.loads((HERE / "measurements.json").read_text())


@dataclass
class Point:
    label: str
    error: float
    times: list[float]
    color: str
    marker: str


def validation(record):
    assert (record["split"], record["frames"], record["atoms"], record["dg"]) == ("valid", 30, 19440, 2)
    return record["engine_teacher"]


def whole_md(record):
    assert (record["N"], record["steps"], record["dt"], record["graph"]) == (331776, 300, 1, 1)
    assert (record["skin_out"], record["skin_l2"], record["skin_l1"]) == (2.5, 0.85, 0.4)
    assert record["n_outer"] > 0
    return record["whole_md_ns"]


def known(label, accuracy_key, timing_group, timing_keys, color, marker):
    force = validation(RECORDS["deployed_teacher"][accuracy_key]["result"])
    times = [whole_md(RECORDS[timing_group][key]["result"]) for key in timing_keys]
    return Point(label, force, times, color, marker)


def matching_results(tag, checkpoint_prefix, load_path=None):
    # Optional newer runs appear in the raw workspace before the manifest refresh.
    # Calibration-only training scores never enter this figure.
    candidates = []
    for key, entry in RECORDS["deployed_teacher"].items():
        if key.endswith(f"_{tag}_valid"):
            candidates.append(entry["result"])
    for path in sorted((LOCAL/"matched").glob(f"*_{tag}_valid.json")):
        candidates.append(json.loads(path.read_text()))
    if not candidates:
        return None
    for record in candidates:
        assert record["model"].startswith(checkpoint_prefix)
    forces = [validation(r) for r in candidates]
    if max(forces) - min(forces) > 0.05:
        raise ValueError(f"{tag}: inconsistent direct force measurements {forces}")

    times = {}
    for key, entry in RECORDS["timings"].items():
        if key.startswith(("matched_", "compare_", "final_", "dfit_")) and key.endswith("_"+tag):
            times[key] = whole_md(entry["result"])
    for path in sorted((LOCAL/"bench").glob("*_"+tag+".log")):
        if not path.stem.startswith(("matched_", "compare_", "final_", "dfit_")):
            continue
        lines = path.read_text().splitlines()
        outputs = [line for line in lines if line.startswith("RESULT_WS_MD ")]
        if not outputs:
            continue
        assert any((load_path or checkpoint_prefix) in line and "loaded " in line for line in lines)
        row = json.loads(outputs[-1].split(" ", 1)[1])
        assert row["name"] == tag
        times[path.stem] = whole_md(row)
    return (mean(forces), list(times.values())) if len(times) >= 2 else None


def compressed_wave():
    # The readout was selected by direct DG2 validation, then timed under a common tag.
    force = {}
    for tag in ("wave16imitate","h16continue"):
        key = f"prune_{tag}_valid"
        entry = RECORDS["deployed_teacher"].get(key)
        path = LOCAL/"matched"/(key+".json")
        if entry is None and not path.exists():
            return None
        record = entry["result"] if entry else json.loads(path.read_text())
        assert record["model"] == tag+".loupt"
        force[tag] = validation(record)
    winner = min(force,key=force.get)
    path = LOCAL/"prune/selected_weight.txt"
    if path.exists():
        assert Path(path.read_text().strip()).stem == winner
    times = []
    for index in (1,2):
        key = f"prune_{index}_h16selected"
        path = LOCAL/"bench"/(key+".log")
        entry = RECORDS["timings"].get(key)
        if path.exists():
            lines = path.read_text().splitlines()
            results = [l for l in lines if l.startswith("RESULT_WS_MD ")]
            if not results:
                return None
            assert any("loaded " in l and winner+".loupt" in l for l in lines)
            row = json.loads(results[-1].split(" ",1)[1])
        elif entry:
            row = entry["result"]
        else:
            return None
        times.append(whole_md(row))
    return Point("Wave 15 · 16-unit readout",force[winner],times,"#6F538A","v")


def shared_radial(calibrated=False):
    section = RECORDS.get("shared_radial",{})
    prefix = "calibrated_" if calibrated else ""
    probe = "compact_valid" if calibrated else "rank_valid"
    tag = "rankcal" if calibrated else "rank"
    entry = section.get(prefix+"validation",{}).get(probe)
    score = LOCAL.parent/"design_rank4"/("calibrated" if calibrated else "score")
    if entry:
        validation_row = entry["result"]
    elif (score/(probe+".json")).exists():
        validation_row = json.loads((score/(probe+".json")).read_text())
    else:
        return None
    r = validation_row
    assert (r["split"],r["frames"],r["atoms"],r["dg"]) == ("valid",30,19440,2)
    times = []
    for key in (f"md_2_{tag}",f"md_3_{tag}"):
        path = score/(key+".log")
        entry = section.get(prefix+"timings",{}).get(key)
        if path.exists():
            lines = path.read_text().splitlines()
            results = [l for l in lines if l.startswith("RESULT_WS_MD ")]
            if not results: return None
            assert any(r["weights"] in l and "loaded " in l for l in lines)
            assert any(r["basis"] in l and "ws rank4:" in l for l in lines)
            row = json.loads(results[-1].split(" ",1)[1])
        elif entry:
            row = entry["result"]
        else:
            return None
        times.append(whole_md(row))
    label = "Shared radial + pressure fit" if calibrated else "Four shared radial functions"
    return Point(label,r["teacher_force_rmse"],times,"#913956","P" if calibrated else "*")


def measurements():
    blue, orange, teal, purple = "#20567A", "#AB4C26", "#07796F", "#6F538A"
    compact = "compact_timings"
    original43 = ["p43_a","p43_d"]
    calibrated43 = "p43cal_deployed_valid" in RECORDS["deployed_teacher"] and all(
        key in RECORDS[compact] for key in ("p43cal_orig_a","p43cal_orig_d","p43cal_b","p43cal_c")
    )
    if calibrated43:
        # Include the same-checkpoint controls from both compact ABBA blocks.
        original43.extend(["p43cal_orig_a","p43cal_orig_d"])
    fast = [
        known("4.3 Å projected", "p43e160_deployed_valid", compact, original43, orange, "D"),
        known("4.5 Å projected", "p45e160_deployed_valid", compact, ["p45_b","p45_c"], orange, "D"),
        known("4.5 Å historical, continued", "h45e160_deployed_valid", compact,
              ["best45_b2_h45e160","best45_c2_h45e160"], blue, "o"),
        known("4.8 Å reference", "dg_base_valid", compact, ["base_a","base_d"], blue, "o"),
        known("4.8 Å pair-table refit", "dg_balanced_valid", "timings", ["wt_ab_b1","wt_ab_b2"], teal, "s"),
    ]
    high = [
        known("s29n04w8 reference", "probe_anchor_valid", "wave_timings", ["md_anchor_1","md_anchor_2"], blue, "o"),
        known("s31n19w · Wave 15", "probe_wave_valid", "wave_timings", ["md_wave_1","md_wave_2"], purple, "^"),
    ]
    # This additional compact A–B–B–A came after the original two cutoff comparisons.
    if calibrated43:
        fast.append(known("4.3 Å projected + refit","p43cal_deployed_valid",compact,
                          ["p43cal_b","p43cal_c"],orange,"P"))
    for group, tag, prefix, path, label, color, marker in [
        (fast,"doublerad320","doublerad320.loupt",None,"4.8 Å, both layers widened",teal,"s"),
        (fast,"wide320","wide320.loupt",None,"4.8 Å, outer layer widened",teal,"s"),
        (fast,"s22n40w","s22n40w.loupt",None,"s22n40w reference",blue,"o"),
        (fast,"s30n07w","s30n07w_",None,"s30n07w reference",blue,"o"),
        (fast,"widecal","fixed.loupt","widefit/fixed.loupt","Outer layer widened + refit",teal,"P"),
        (fast,"doublecal","fixed.loupt","doublefit/fixed.loupt","Both layers widened + refit",teal,"P"),
        (high,"wavebalanced","water_balanced_tail.loupt","wavefit/water_balanced_tail.loupt",
         "Wave 15 + pair-table refit",purple,"P"),
        (high,"dgaware","deployed_pair.loupt","dgfit/deployed_pair.loupt",
         "Wave 15 · deployed-force fit",purple,"D"),
    ]:
        result = matching_results(tag, prefix, path)
        if result is not None:
            force, times = result
            group.append(Point(label,force,times,color,marker))
    readout = compressed_wave()
    if readout:
        high.append(readout)
    for calibrated in (False,True):
        shared = shared_radial(calibrated)
        if shared:
            fast.append(shared)
    return fast, high


def panel(ax, points, title):
    points = sorted(points, key=lambda p:p.error)
    times = [t for p in points for t in p.times]
    xlo, xhi = min(times), max(times)
    ylo, yhi = points[0].error, points[-1].error
    width, height = xhi-xlo, yhi-ylo
    ax.set_xlim(xlo - 0.10*width, xhi + 0.12*width)
    ax.set_ylim(ylo - 0.14*height, yhi + 0.14*height)
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", pad=15)
    ax.set_axisbelow(True)
    ax.grid(color="#DBE1E3", linewidth=0.65)
    ax.spines[["top","right"]].set_visible(False)
    ax.spines[["bottom","left"]].set_color("#8B989F")
    ax.tick_params(length=0, pad=5, labelsize=10, colors="#344753")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3, steps=[1, 2, 2.5, 5, 10]))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=8, min_n_ticks=3, steps=[1, 2, 2.5, 5, 10]))
    # Spread adjacent force labels within a separate gutter, keeping their order.
    ybounds = ax.get_ylim()
    targets = [(p.error-ybounds[0])/(ybounds[1]-ybounds[0]) for p in points]
    gap = 0.057
    for i in range(1,len(targets)):
        targets[i] = max(targets[i], targets[i-1]+gap)
    for i in range(len(targets)-1,-1,-1):
        upper = 0.96 if i==len(targets)-1 else targets[i+1]-gap
        targets[i] = min(targets[i], upper)
    for p, label_y in zip(points,targets):
        x = mean(p.times)
        ax.hlines(p.error,min(p.times),max(p.times),color=p.color,linewidth=2,zorder=3)
        ax.plot([min(p.times),max(p.times)],[p.error,p.error],linestyle="none",marker="|",
                markersize=5,markeredgewidth=1.1,color=p.color,zorder=3)
        ax.scatter(x,p.error,s=51,marker=p.marker,c=p.color,edgecolors="white",linewidths=.65,zorder=4)
        ax.annotate(p.label,xy=(x,p.error),xytext=(1.055,label_y),textcoords="axes fraction",
                    va="center",ha="left",fontsize=9.0,color=p.color,annotation_clip=False,
                    arrowprops=dict(arrowstyle="-",color=p.color,alpha=.50,lw=.8,linestyle=(0,(1.2,2.1)),
                                    shrinkA=3,shrinkB=5,connectionstyle="arc3"))
    ax.set_xlabel("Whole MD (ns/atom-step)",fontsize=10,labelpad=9)


def main():
    fast,high = measurements()
    plt.rcParams.update({"font.family":"DejaVu Sans","text.color":"#192F3D","axes.labelcolor":"#243A46",
                         "axes.titlecolor":"#192F3D","savefig.facecolor":"white"})
    fig = plt.figure(figsize=(12.7,6))
    left = fig.add_axes([.071,.223,.324,.53])
    right = fig.add_axes([.630,.223,.197,.53])
    panel(left,fast,"Faster checkpoints")
    panel(right,high,"Higher-accuracy checkpoints")
    left.set_ylabel("Deployed force RMSE (meV/Å)",fontsize=10,labelpad=8)
    fig.text(.071,.935,"Speed and force error of selected water students",fontsize=21,weight="bold")
    fig.text(.071,.867,"RTX 5060 Ti  ·  331,776 atoms  ·  300 whole NVE steps at 1 fs",fontsize=11.2,color="#455A67")
    fig.text(.071,.078,"Force error uses the DG2 engine against MACE-OFF24-medium on 30 validation cells. Points show mean step time. Capped bars span timing repeats.",
             fontsize=9.1,color="#455A67")
    fig.text(.071,.035,"Panels use different axis limits. Each point pairs force and timing measurements from the same checkpoint.",
             fontsize=9.1,color="#455A67")
    out = HERE/"water_frontier.png"
    fig.savefig(out,dpi=240)
    plt.close(fig)
    for p in [*fast,*high]:
        print(f"{p.label:29s} {mean(p.times):8.4f} ns/atom-step   {p.error:8.4f} meV/Å   {len(p.times)} runs")


if __name__=="__main__":
    main()

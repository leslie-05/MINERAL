"""Generate publication figures and resource tables from measured release rows."""
import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mineral.config import ASSETS, STUDY
from mineral.dashboard import read_replay, reference_view, replay_files
from mineral.navigation import DATABASES
from mineral.geometry import delta_lon
from mineral.imagery import read_gray, read_json, save_json

OUT = STUDY/"figures"
PALETTE = {"dense":"#82ddc7", "orb":"#ebb979"}
plt.rcParams.update({"figure.facecolor":"#111a26", "axes.facecolor":"#111a26",
                     "axes.edgecolor":"#6a8094", "axes.labelcolor":"#f0f4f7",
                     "xtick.color":"#d8e3ef", "ytick.color":"#d8e3ef", "text.color":"#f0f4f7",
                     "grid.color":"#344858", "font.size":11, "axes.spines.top":False,
                     "axes.spines.right":False, "legend.frameon":False})


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=155, bbox_inches="tight")
    plt.close(fig)


def paired(path, threshold):
    df = pd.read_csv(path if path.is_file() else path/"results.csv")
    if "reference" not in df:
        df["reference"] = df["source"]
    keys = ["id","source","reference","variant","mode","width"]
    if df.duplicated(keys+["algorithm"]).any():
        raise ValueError("Duplicate benchmark keys")
    selected = df.groupby(keys)["algorithm"].transform("nunique").eq(2)
    df = df[selected].copy()
    df["catalog"] = df["source"].where(df["source"].eq(df["reference"]), df["source"] + " → " + df["reference"])
    df["localized"] = df.surface_error_km.le(threshold)
    df["false_fix"] = df.surface_error_km.gt(threshold)
    return df


def group_bars(ax, df, field, categories, value, label):
    x = np.arange(len(categories))
    for i, (method, color) in enumerate(PALETTE.items()):
        group = df[df.algorithm.eq(method)].groupby(field)[value].mean().reindex(categories)
        ax.bar(x+(.17 if i else -.17), group, width=.33, label=method.upper(), color=color)
    ax.set_xticks(x, [str(x).replace("_"," ") for x in categories])
    ax.set_ylabel(label)
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=.55)
    ax.set_axisbelow(True)


def stages(ax, df, columns, names, metric, scale):
    for y, stage in enumerate(columns):
        for i, (method,color) in enumerate(PALETTE.items()):
            subset = df[df.algorithm.eq(method)]
            value = subset[stage].dropna().median() if stage in subset else np.nan
            if np.isfinite(value):
                ax.barh(y+(.16 if i else -.16),value/scale,height=.3,color=color,
                        label=method.upper() if y == 0 else None)
    ax.set_yticks(range(len(names)),names)
    ax.invert_yaxis()
    ax.set_xlabel(metric)
    ax.grid(axis="x",alpha=.5)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", bbox_to_anchor=(1,1.01), ncol=2, fontsize=9)


def disk_plot(out):
    fig, ax = plt.subplots(figsize=(8,3.5))
    records = []
    for source in ("MI","TC"):
        dense = read_json(DATABASES/"dense"/f"{source}.json")
        orb = read_json(DATABASES/f"{source}_96"/"database.json")
        records.extend([
            {"instrument":source,"algorithm":"dense","intensity":dense["files"][f"{source}.bin"]["bytes"],
             "detail":sum(v["bytes"] for k,v in dense["files"].items() if k.endswith(".p4"))},
            {"instrument":source,"algorithm":"orb","descriptor suffix":orb["descriptor_suffix_bytes"],
             "coordinates/panel":orb["coordinate_and_panel_bytes"],"prefix index":orb["bucket_index_bytes"]}])
    frame = pd.DataFrame(records).fillna(0)
    start = np.zeros(len(frame))
    for col,color in zip(frame.columns[2:],["#82ddc7","#5b9bb1","#e9b776","#ab775c","#b6a5d8"]):
        mb = frame[col]/1e6
        ax.barh(range(len(frame)),mb,left=start,color=color,label=col)
        start += mb
    ax.set_yticks(range(len(frame)),frame.instrument+"  "+frame.algorithm.str.upper())
    ax.set_xlabel("Bank payload (MB)")
    ax.legend(ncol=3,loc="upper center",bbox_to_anchor=(.55,-.21),fontsize=9)
    save(fig,out/"database-components.png")
    return records


def paths_plot(out, tracking):
    tracks = sorted(tracking.trajectory.unique())
    catalogs = sorted(tracking.catalog.unique())
    fig, axes = plt.subplots(len(tracks),len(catalogs),figsize=(5*len(catalogs),3.0*len(tracks)), squeeze=False)
    for name, row_axes in zip(tracks,axes):
        for ax,catalog in zip(row_axes,catalogs):
            cohort = tracking[tracking.catalog.eq(catalog) & tracking.trajectory.eq(name)].sort_values("frame")
            base = cohort[cohort.algorithm.eq("dense")]
            if base.empty:
                continue
            origin = base.truth_lon.iloc[0]
            ax.plot(delta_lon(base.truth_lon,origin),base.truth_lat,color="#edf4f9",label="Truth",lw=2.4)
            for method,color in PALETTE.items():
                rows = cohort[cohort.algorithm.eq(method)]
                ax.plot(delta_lon(rows.estimate_lon,origin),rows.estimate_lat,".-",ms=3,
                        color=color,label=method.upper())
                failed = rows[rows.estimate_lat.isna()]
                ax.scatter(delta_lon(failed.truth_lon,origin),failed.truth_lat,marker="x",color=color,s=20)
            ax.set_title(f"{catalog} · {name}")
            ax.set_xlabel("Longitude relative to start (°)")
            ax.set_ylabel("Latitude (°)")
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
            ax.grid(alpha=.45)
    next(ax for ax in axes.flat if ax.lines).legend()
    fig.suptitle("Tracked positions and simulated ground tracks · crosses denote rejections")
    save(fig,out/"trajectory-estimates.png")


def examples(out, benchmark, frames, threshold):
    shards = {}
    for path, member in replay_files(benchmark):
        for item in read_replay(path,member):
            r = item["row"]
            shards[(r["id"],r.get("reference",r["source"]),r["variant"],r["mode"],r["algorithm"])] = item["result"]
    conditions = [("Accepted within threshold",frames.localized),
                  ("Rejected / ambiguous",frames.status.eq("rejected")),
                  ("Accepted outside threshold",frames.false_fix)]
    fig, axes = plt.subplots(len(conditions),2,figsize=(7.3,8.3))
    for i,(title, mask) in enumerate(conditions):
        examples = frames[mask & frames.apply(
            lambda r: (r.id,r.reference,r.variant,r["mode"],r.algorithm) in shards,axis=1)]
        ax,bx=axes[i]
        ax.set_title(title)
        for tile in (ax,bx):
            tile.set_xticks([])
            tile.set_yticks([])
        if examples.empty and i == 2:
            archive = STUDY/"figures"
            file = archive/"orb-heldout-false-fix.json"
            if file.is_file():
                old = read_json(file)
                ax.set_title("Archived cross-instrument false fix")
                ax.imshow(read_gray(archive/"orb-heldout-observation.png"),cmap="gray",vmin=0,vmax=255)
                bx.imshow(read_gray(archive/"orb-heldout-reference.png"),cmap="gray",vmin=0,vmax=255)
                ax.set_xlabel(f"{old['source']} observation · legacy ORB gate")
                bx.set_title(f"{old['reference']} reference candidate")
                bx.set_xlabel(f"{old['surface_error_km']:,.0f} km · historical holdout")
                continue
        if examples.empty:
            bx.text(.5,.5,"No such case in this run",ha="center",va="center",transform=bx.transAxes)
            continue
        row = examples.iloc[0]
        result = shards[(row.id,row.reference,row.variant,row["mode"],row.algorithm)]
        im = read_gray(ASSETS/row.image)
        if im is None:
            ax.text(.5,.5,"Observation asset absent",ha="center",transform=ax.transAxes)
            continue
        ax.imshow(cv2.resize(im,(360,360),interpolation=cv2.INTER_AREA),cmap="gray",vmin=0,vmax=255)
        if result["matched_xy"]:
            xy = np.asarray(result["matched_xy"])*360/row.width
            ax.scatter(*xy.T,s=11,facecolors="none",edgecolors=PALETTE[row.algorithm])
        ax.set_xlabel(f"{row.id} · {row.algorithm.upper()}")
        centre = result["pose"] or next(iter(result["candidates"]),None)
        if centre is None:
            bx.text(.5,.5,"No reference candidate",ha="center",transform=bx.transAxes)
            continue
        im, xy = reference_view(DATABASES,row.reference,centre["lon"],centre["lat"],
                                centre.get("altitude_km",row.altitude_km),result["reference_lonlat"])
        bx.imshow(im,cmap="gray",vmin=0,vmax=255)
        if xy:
            bx.scatter(*(np.asarray(xy)*360).T,s=11,facecolors="none",edgecolors=PALETTE[row.algorithm])
        error = row.surface_error_km
        bx.set_title(f"{row.reference} reference candidate")
        bx.set_xlabel(f"{error:.3f} km error" if np.isfinite(error) else "No accepted pose")
    save(fig,out/"match-examples.png")


def generate(benchmark, tracking_results, output, threshold_km=1):
    """Export the shared scientific figures for CLI, notebook and PowerPoint."""
    if not np.isfinite(threshold_km) or threshold_km <= 0:
        raise ValueError("Threshold must be finite and positive")
    df = paired(benchmark,threshold_km)
    if tracking_results is None:
        tracking = df[df["mode"].eq("tracking") & df.altitude_km.eq(120)
                      & df.variant.eq("original")]
        if tracking.empty:
            tracking = df[df["mode"].eq("tracking") & df.variant.eq("original")]
    else:
        tracking = paired(tracking_results,threshold_km)
    if df.empty or tracking.empty:
        raise ValueError("The report requires paired rows")
    fig, axes = plt.subplots(2,2,figsize=(10.8,6.9))
    catalog_title = "Observation → reference" if df.source.ne(df.reference).any() else "Imaging instrument"
    for ax, field, labels in zip(axes.flat, ["altitude_km","catalog","variant","mode"],
                                ["Altitude (km)",catalog_title,"Observation variant","Navigation mode"]):
        group_bars(ax,df,field,sorted(df[field].unique()),"localized",f"Within {threshold_km:g} km")
        ax.set_xlabel(labels)
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper right",ncol=2)
    fig.suptitle(f"Localization across {len(df)//2:,} paired navigation cases",x=.38)
    save(fig,output/"localization.png")
    fig, ax = plt.subplots(figsize=(7.7,3.8))
    entries = df.melt(id_vars=["algorithm"],value_vars=["top1","top3","top5"],
                      var_name="rank",value_name="retrieved")
    group_bars(ax,entries,"rank",["top1","top3","top5"],"retrieved","Correct centre panel fraction")
    ax.legend()
    save(fig,output/"panel-retrieval.png")

    fig, axes = plt.subplots(1,2,figsize=(11.7,4.3))
    stages(axes[0],df,["load_ms","preprocessing_ms","features_ms","reference_ms","matching_ms","panel_ms","pose_ms"],
           ["Decode","Preprocess","ORB features + packing","Reference reads","Match","Geographic voting","Pose verification"],
           "Median stage time (ms)",1)
    # Native stage checkpoints are endpoint readings. ORB values are sampled stage peaks.
    stages(axes[1],df,["baseline_rss_bytes","rss_sampled_mean_bytes","rss_sampled_peak_bytes"],
           ["Starting RSS","Sampled query mean","Sampled query peak"],"Median across queries (MB)",1e6)
    save(fig,output/"online-resources.png")
    fig,ax = plt.subplots(figsize=(8.2,4))
    for i,(method,color) in enumerate(PALETTE.items()):
        col = (["load_rss_bytes","matching_rss_bytes","pose_rss_bytes"] if method=="dense"
               else ["load_peak_rss_bytes","matching_peak_rss_bytes","pose_peak_rss_bytes"])
        medians = [df.loc[df.algorithm.eq(method),c].dropna().median()/1e6 for c in col]
        ax.bar(np.arange(3)+(i-.5)*.32,medians,width=.32,color=color,
               label="Dense stage endpoint" if method=="dense" else "ORB sampled stage peak")
    ax.set_xticks(range(3),["Decode","Search","Pose"])
    ax.set_ylabel("Median stage RSS (MB)")
    ax.legend()
    save(fig,output/"stage-memory.png")

    fig, ax = plt.subplots(figsize=(10.6,2.6))
    for color_index, altitude in enumerate(sorted(df.altitude_km.unique())):
        selected = df[df.altitude_km.eq(altitude)].drop_duplicates(["trajectory","frame"])
        for index, (_, track) in enumerate(selected.groupby("trajectory")):
            ordered = track.sort_values("frame")
            lon = ordered.truth_lon.to_numpy()
            breaks = np.flatnonzero(np.abs(np.diff(lon))>180)+1
            ax.plot(np.insert(lon,breaks,np.nan),np.insert(ordered.truth_lat.to_numpy(),breaks,np.nan),
                    "o-",ms=2.8,lw=1.2,
                    label=f"{int(altitude)} km" if index == 0 else None,
                    color=f"C{color_index}")
    moon = read_gray(ASSETS/"basemap/MI.png")
    ax.imshow(moon,cmap="gray",extent=[0,360,-10,10],aspect="auto",alpha=.64)
    ax.set(xlim=(0,360),ylim=(-10,10),xlabel="East longitude (°)",ylabel="Latitude (°)",
           title="Kaguya reference corridor and north–south benchmark coverage")
    ax.set_xticks(range(0,361,60))
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.36),ncol=5,fontsize=9)
    save(fig,output/"coverage-overview.png")

    track_groups = []
    for (algorithm, source, reference, trajectory, variant), group in df[df["mode"].eq("tracking")].groupby(
            ["algorithm","source","reference","trajectory","variant"]):
        ordered = group.sort_values("frame")
        errors = ordered.surface_error_km
        last = errors.iloc[-1]
        track_groups.append({"algorithm":algorithm,"source":source,"reference":reference,
                             "trajectory":trajectory,"variant":variant,
                             "frames":len(group),"successful":int(group.localized.sum()),
                             "rejected":int(errors.isna().sum()),"max_error_km":errors.max(),
                             "mean_error_km":errors.mean(),"first_error_km":errors.iloc[0],"last_error_km":last,
                             "drift_end_minus_first_km":last-errors.iloc[0],
                             "reacquisition_attempts":int(group.recovery_attempt.sum()),
                             "reacquisitions_within_1km":int(group.recovery_success_1km.sum())})
    pd.DataFrame(track_groups).to_csv(output/"trajectory_metrics.csv",index=False)
    disk = disk_plot(output)
    paths_plot(output,tracking)
    examples(output,benchmark,df,threshold_km)
    stats = {"paired_cases":len(df)//2,"threshold_km":threshold_km,"algorithms":{},"disk":disk,
             "latitude_span_deg":[float(df.truth_lat.min()),float(df.truth_lat.max())]}
    for method, rows in df.groupby("algorithm"):
        error = rows.surface_error_km.dropna()
        track = tracking[tracking.algorithm.eq(method)]
        stats["algorithms"][method] = {
            "n":len(rows),"retrieval":{str(i):float(rows[f"top{i}"].mean()) for i in (1,3,5)},
            "success_rate":float(rows.localized.mean()),"false_fix_rate":float(rows.false_fix.mean()),
            "within_100m_rate":float(rows.surface_error_km.le(.1).mean()),
            "rejected":int(rows.status.eq("rejected").sum()),
            "median_accepted_error_km":float(error.median()) if len(error) else None,
            "mean_accepted_error_km":float(error.mean()) if len(error) else None,
            "p95_accepted_error_km":float(error.quantile(.95)) if len(error) else None,
            "median_query_ms":float(rows.total_ms.median()),
            "median_peak_rss_bytes":float(rows.rss_sampled_peak_bytes.median()),
            "max_peak_rss_bytes":int(rows.rss_sampled_peak_bytes.max()),
            "mean_sampled_rss_bytes":float(rows.rss_sampled_mean_bytes.mean()),
            "median_cpu_percent_one_core":float(rows.cpu_percent_one_core.median()),
            "tracking_cases":len(track),"tracking_successes":int(track.localized.sum()),
            "tracking_recovery_attempts":int(track.recovery_attempt.sum()),
            "tracking_recoveries":int(track.recovery_success_1km.sum()),
            "tracking_final_error_km": {s:(float(value) if pd.notna(value) else None)
                for s,value in track.sort_values("frame").groupby("catalog").tail(1)
                .set_index("catalog").surface_error_km.items()}}
    save_json(output/"figure_metrics.json",stats)
    columns = ("n", "success_rate", "within_100m_rate", "false_fix_rate", "rejected", "median_accepted_error_km",
               "p95_accepted_error_km", "median_query_ms", "mean_sampled_rss_bytes", "max_peak_rss_bytes")
    comparison = []
    for method, values in stats["algorithms"].items():
        comparison.append({"method":method, "threshold_km":threshold_km, **{key:values[key] for key in columns},
                           **{f"top{rank}":score for rank,score in values["retrieval"].items()}})
    pd.DataFrame(comparison).to_csv(output/"method_comparison.csv",index=False)

    fig, ax = plt.subplots(figsize=(7.6,4.2))
    for method,color in PALETTE.items():
        current = df[df.algorithm.eq(method) & df.confidence.notna()].copy()
        current["bin"] = pd.qcut(current.confidence,4,duplicates="drop")
        bins = current.groupby("bin",observed=True)["localized"].agg(["mean","size"])
        x = np.arange(1,len(bins)+1)
        if len(bins):
            ax.plot(x,bins["mean"],"o-", color=color,label=method.upper())
    ax.set_ylim(0,1.05)
    ax.set_xticks(range(1,5))
    ax.set_xlabel("Within-method confidence bin (low to high)")
    ax.set_ylabel(f"Observed fraction within {threshold_km:g} km")
    ax.legend()
    save(fig,output/"confidence-reliability.png")

    return stats


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark",type=Path,default=STUDY)
    p.add_argument("--tracking",type=Path,help="Optional separately measured tracking CSV")
    p.add_argument("--output",type=Path,default=OUT)
    p.add_argument("--threshold-km",type=float,default=1)
    args = p.parse_args(argv)
    if not np.isfinite(args.threshold_km) or args.threshold_km <= 0:
        p.error("Threshold must be finite and positive")
    generate(args.benchmark, args.tracking, args.output, args.threshold_km)

if __name__ == "__main__":
    main()

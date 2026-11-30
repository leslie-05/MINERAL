"""Build the editable MINERAL deck and outline from release experiment outputs."""
import json

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR
from pptx.util import Inches, Pt

from mineral.config import ASSETS, ROOT, STUDY

OUT = STUDY
FIG = OUT/"figures"
SHOTS = FIG
BG, PANEL, WHITE, MUTED, AMBER, TEAL = (
    "111A26", "1B2837", "EEF4F9", "A8BBCB", "EBBD7B", "82DDC7",
)
W, H = 13.333, 7.5


def rgb(hex_value):
    return RGBColor.from_string(hex_value)


def text(slide, value, x, y, w, h, size, color=WHITE, bold=False):
    shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = shape.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = 0
    tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.text = value
    p.font.name = "Aptos"
    p.font.size = Pt(size)
    p.font.bold = bold
    p.font.color.rgb = rgb(color)
    return shape


def shape(slide, x, y, w, h, fill=PANEL, kind=MSO_SHAPE.RECTANGLE):
    block = slide.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    block.fill.solid()
    block.fill.fore_color.rgb = rgb(fill)
    block.line.fill.background()
    return block


def picture(slide, file, x, y, w, h):
    if not file.is_file():
        shape(slide,x,y,w,h)
        text(slide,"Figure pending verified benchmark output",x+.2,y+.28,w-.4,.6,15,MUTED)
        return
    with Image.open(file) as img:
        a,b = img.size
    scale = min(w/a,h/b)
    slide.shapes.add_picture(str(file), Inches(x+(w-a*scale)/2), Inches(y+(h-b*scale)/2),
                             Inches(a*scale), Inches(b*scale))


def diagram(slide, steps, x=6.25, y=1.55, width=6.28):
    for i, (name, detail) in enumerate(steps):
        row = y+i*1.03
        shape(slide,x,row,width,.83)
        shape(slide,x,row,.045,.83,TEAL if i == len(steps)-1 else AMBER)
        text(slide,name,x+.22,row+.09,width-.45,.3,18,WHITE,True)
        text(slide,detail,x+.22,row+.44,width-.45,.31,13,MUTED)
        if i+1 < len(steps):
            shape(slide,x+.21,row+.83,.026,.2,AMBER)


def resource_table(slide, stats):
    dense, orb = [stats["algorithms"][key] for key in ("dense","orb")]
    rows = [
        ("Metric","Dense","ORB"),
        ("Median query",f"{dense['median_query_ms']/1000:.2f} s",f"{orb['median_query_ms']/1000:.2f} s"),
        ("Mean query RSS",f"{dense['mean_sampled_rss_bytes']/1e6:.1f} MB",f"{orb['mean_sampled_rss_bytes']/1e6:.1f} MB"),
        ("Peak sampled RSS",f"{dense['max_peak_rss_bytes']/1e6:.1f} MB",f"{orb['max_peak_rss_bytes']/1e6:.1f} MB"),
    ]
    table = slide.shapes.add_table(len(rows),3, Inches(.72), Inches(4.73), Inches(5.35), Inches(1.5)).table
    for i, width in enumerate((2.63,1.36,1.36)):
        table.columns[i].width = Inches(width)
    for i, values in enumerate(rows):
        for j, value in enumerate(values):
            cell = table.cell(i,j)
            cell.text = value
            cell.fill.solid()
            cell.fill.fore_color.rgb = rgb(PANEL if i%2==0 else BG)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            for p in cell.text_frame.paragraphs:
                p.font.name = "Aptos"
                p.font.size = Pt(13)
                p.font.bold = i == 0
                p.font.color.rgb = rgb(TEAL if i == 0 else WHITE)


def content(stats):
    d,o = (stats["algorithms"][method] for method in ("dense","orb"))
    cases = stats["paired_cases"]
    km = stats["threshold_km"]
    threshold = f"{km:g} km" if km >= 1 else f"{km*1000:g} m"
    south,north = stats["latitude_span_deg"]
    return [
        ("MINERAL: Lunar Optical Navigation",
         ["CPU localization with simulated Kaguya observations"],
         "Introduce the north-up, nadir scope and the comparison with a sparse ORB baseline.",
         SHOTS/"tracking-comparison.png", None),
        ("Why Lunar Optical Navigation?",
         ["A camera can link visible surface structure to mapped locations.",
          "An autonomous fix can support recovery after a position estimate becomes unreliable.",
          "Image ambiguity and changing illumination make confidence gating essential."],
         "Introduce surface-relative localization and why an optical fix can complement existing navigation sensors.",
         None, [("Camera","Observe terrain along a nadir ray bundle."),("Reference","Find matching surface structure."),
                ("Fix","Estimate location and reject ambiguous evidence.")]),
        ("Scientific and Engineering Goals",
         ["Measure blind localization and tracking over the same MI and TC observations.",
          "Preserve dense matching quality while measuring CPU, memory and storage.",
          "Evaluate a desktop research prototype under a controlled camera model."],
         "The science claims are limited to known camera geometry and derived observations. Flight qualification requires independent evaluation.",
         SHOTS/"global-motion-blur.png", None),
        ("Onboard Constraints",
         ["Original targets: 20 MB of RAM and 125 MB of database storage.",
          "Prototype aim: roughly 100 MB of online process RSS.",
          "An embedded deployment must also budget throughput, energy and I/O."],
         "Desktop RSS includes native allocations and pages resident at sampling time. Energy and target-CPU throughput were not measured.",
         FIG/"database-components.png", None),
        ("Navigation Simulation",
         ["Inclined circular arcs with starting latitudes in both hemispheres and 70% nominal overlap.",
          "North-up spherical nadir camera with 2,048 pixels, 70 mm focal length and 5.5 µm pitch.",
          "Ground truth records pose, footprint, time and source support for each frame."],
         "The model uses a spherical Moon and body-fixed longitudes. It omits local terrain height, jitter and radiative rendering.",
         None, [("Orbit","Propagate both tracks at each nominal altitude."),("Rays","Intersect the lunar sphere at pixel centres."),
                ("Image","Sample source mosaics and record provenance.")]),
        ("Kaguya Data",
         ["MI reflectance map v3.0 supplies nine bands. MINERAL uses band 2, with ~14.8 m equatorial sampling.",
          "TC Ortho Map v2.0 supplies single-band imagery at ~7.4 m equatorial sampling.",
          "The two banks cover 360° longitude and ±10° latitude in 40 logical panels."],
         "Credit the SELENE MI and TC teams and the SELENE Data Archive at ISAS/JAXA. Dense verification uses a coarser 128-pixel-per-degree grid.",
         FIG/"coverage-overview.png", None),
        ("Image Preprocessing",
         ["Stretch source DNs and assemble geographic tiles while retaining missing pixels.",
          "Balance MI brightness steps at joins and area-resample the dense reference.",
          "Pair each clean frame with 15-pixel directional blur and CLAHE at identical geometry."],
         "A simulated detector can oversample native source pixels. Effective sampling is limited by the coarsest component.",
         ASSETS/"samples"/"TC-clahe.png", None),
        ("Three Approaches Explored",
         ["Earlier neural prototypes increased model and deployment costs in this project.",
          "ORB compresses local descriptors, but repeated lunar texture can shift geographic votes.",
          "Dense matching uses broad terrain structure and a bounded online working set."],
         "These results describe the approaches explored in MINERAL. They do not establish a universal resource ranking.",
         None, [("Neural prototypes","Learned features with model storage and inference."),("Sparse ORB","Keypoints and binary descriptors."),
                ("Dense","Multiscale band-pass correlation and image registration.")]),
        ("Why Dense Matching?",
         [f"Dense fixed {round(d['success_rate']*cases):,}/{cases:,} cases within {threshold}. ORB fixed {round(o['success_rate']*cases):,}/{cases:,}.",
          f"Among accepted fixes, median errors were {d['median_accepted_error_km']*1000:.1f} m dense and {o['median_accepted_error_km']*1000:.1f} m ORB.",
          "Accepted-fix error and the rejection count describe different parts of the outcome."],
         "Both methods received the same observation paths and used same-instrument reference banks. The match gallery labels the earlier cross-instrument baseline separately when it depicts an archived false fix.",
         FIG/"match-examples.png", None),
        ("Dense Matching: Pipeline Overview",
         ["Offline, build a 128-pixel-per-degree intensity atlas and five packed band-pass levels.",
          "Online, decode one observation and read bounded reference tiles from disk.",
          "Reuse native FFT buffers across tiles and scales."],
         "Describe the standalone C++ engine and the analysis wrapper. macOS Accelerate supplies the FFT implementation.",
         None, [("Prepare","Decode and derive a locally normalized structural signal."),
                ("Correlate","Tile FFTs and normalized response at altitude hypotheses."),
                ("Rank","Normalize per-scale scores and deduplicate candidate peaks."),
                ("Verify","Register distributed patches on the intensity grid.")]),
        ("Dense Matching: Candidate Search",
         ["Global mode reads the entire reference corridor at five detail levels.",
          "The engine tests 13 discrete altitude hypotheses, normalizes responses by scale and keeps up to 70 distinct peaks.",
          "Registration inspects the shortlist against the finer intensity bank."],
         "Spatial suppression keeps near-duplicate peaks from consuming the shortlist. The full high-resolution bank is never searched exhaustively online.",
         None, [("128 / 80 ppd","Fine detail for low-altitude hypotheses."),
                ("56 / 40 / 32 ppd","Coarser bands for wider footprints."),
                ("Fine intensities","Reference neighbourhoods for registration only.")]),
        ("Dense Matching: Position Estimation",
         ["Use intensity registration to refine longitude, latitude and altitude.",
          "Measure spatially distributed patch agreement and structural similarity.",
          "Reject weak, ambiguous and out-of-envelope solutions."],
         "The dense evidence score is a heuristic. Describe empirical reliability separately from probabilistic confidence.",
         SHOTS/"tracking-comparison.png", None),
        ("Lost-in-Space Navigation",
         ["Search all 40 panels without a geographic prior.",
          "Evaluate the ranked panels independently of the accepted pose.",
          "Count rejections and false fixes against the full query denominator."],
         "The evaluation layer sees ground truth. The matcher receives pixels, sensor bank and processing width only.",
         FIG/"panel-retrieval.png", None),
        ("Trajectory Navigation",
         ["Localize the first frame globally.",
          "Search the estimated home panel and three nearest neighbours on later frames.",
          "Expand to all panels after a rejected local fit. Clear the prior after global rejection."],
         "The tracker uses the last accepted estimate and a fixed neighbour policy. An uncertainty- or velocity-based propagator is future work.",
         FIG/"trajectory-estimates.png", None),
        ("Experimental Design",
         [f"Ten arcs at five altitudes span {abs(south):.2f}°S to {north:.2f}°N across 500 simulated observations.",
          "Each observation has original, blurred and CLAHE variants and two navigation modes.",
          f"The plotted comparison includes {cases:,} paired navigation cases at 1,024-pixel processing width."],
         f"A paired case is an observation, variant and mode evaluated by both engines. The {threshold} threshold uses a wrap-safe lunar great-circle distance.",
         None, [("Two instruments","MI and TC observations benchmark against their own banks."),
                ("Three variants","Aligned geometry and stable observation identities."),
                ("Two modes","Blind acquisition and estimate-led tracking.")]),
        ("Localization Accuracy",
         [f"Top-1 centre panel retrieval was {d['retrieval']['1']:.1%} dense and {o['retrieval']['1']:.1%} ORB.",
          f"Within 100 m: {d['within_100m_rate']:.1%} dense and {o['within_100m_rate']:.1%} ORB.",
          "Panel boundaries can change the centre-panel class even when the coordinate error is small."],
         "Report correct-panel retrieval and coordinate accuracy as separate metrics. Refer to the per-frame tables for the denominator and failure categories.",
         FIG/"localization.png", None),
        ("Robustness",
         ["Blur weakens local feature contrast. CLAHE changes local radiometry without moving pixels.",
          "Short, overlapping trajectories are correlated and share source imagery with the bank.",
          "Earlier cross-instrument evaluation found weaker verified fixes than same-instrument matching."],
         "This release comparison is same-instrument. Cross-instrument evidence comes from the archived held-out results and should retain that label.",
         FIG/"confidence-reliability.png", None),
        ("Computational Performance",
         ["Dense streams bounded tiles and reuses its FFT buffers.",
          "ORB touches many mapped descriptor pages during Hamming retrieval.",
          "Dense stores more on disk because the intensity grid and detail levels cover the entire corridor."],
         "Use measured desktop values. Concurrent bench workers can affect elapsed time. Dense stage RSS endpoints differ from sampled ORB stage peaks.",
         FIG/"online-resources.png", None),
        ("Limitations",
         ["The camera model is nadir and north-up with a spherical surface.",
          "Sun angle, shadows, repeated texture, crop joins and MI-to-TC transfer affect optical evidence.",
          "Evaluation covers ±10° latitude and uses simulated source-derived imagery."],
         "Independent images, off-nadir geometry and an embedded implementation are needed for operational claims.",
         None, None),
        ("Future Work and Conclusions",
         ["Dense matching delivered higher coverage in the measured comparison.",
          "Compare illumination-invariant features, independent imagery and broader attitude models.",
          "Port the native engine and profile the actual target processor and storage."],
         "Close with the advantage and trade-off: robust surface matching, a bounded dense online process, a larger bank, and slower global search.",
         SHOTS/"global-motion-blur.png", None),
    ]


def main():
    stats = json.loads((FIG/"figure_metrics.json").read_text())
    slides = content(stats)
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(W), Inches(H)
    prs.core_properties.title = "MINERAL: Lunar Optical Navigation"
    outline = ["# MINERAL: Lunar Optical Navigation", "",
               "Editable PowerPoint generated by `python -m mineral.presentation`.", ""]
    for i,(title,body,notes,artifact,steps) in enumerate(slides,1):
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        slide.background.fill.solid()
        slide.background.fill.fore_color.rgb = rgb(BG)
        if i == 1:
            shape(slide,.72,1.26,.73,.045,AMBER)
            text(slide,"MINERAL",.73,1.6,5.8,1.12,60,WHITE,True)
            text(slide,"Lunar Optical Navigation",.76,2.81,5.65,1.4,37,AMBER)
            text(slide,body[0],.78,4.4,5.46,1.2,21,MUTED)
            picture(slide,artifact,6.35,1.1,6.23,5.2)
        else:
            text(slide,title,.72,.55,11.86,.85,32,WHITE,True)
            shape(slide,.73,1.33,.72,.046,AMBER)
            position = 1.73
            width = 5.07 if artifact or steps else 10.9
            interval = .93 if i == 18 else 1.28
            for paragraph in body:
                shape(slide,.76,position+.115,.07,.07,AMBER,MSO_SHAPE.OVAL)
                text(slide,paragraph,.98,position,width,1.02,20 if i!=18 else 16)
                position += interval
            if artifact:
                picture(slide,artifact,6.25,1.55,6.27,5.27)
            if steps:
                diagram(slide,steps)
            if i == 18:
                resource_table(slide,stats)
        footer = f"MINERAL    /    {i:02d}"
        if i in (6,7,9,16,17,18):
            footer += "     Kaguya MI / TC · ISAS/JAXA DARTS"
        text(slide,footer,.75,7.04,11.9,.24,10,MUTED)
        slide.notes_slide.notes_text_frame.text = notes
        outline.extend([f"## {i}. {title}","",*[f"- {line}" for line in body],""])
        if artifact:
            relative = artifact.relative_to(ROOT).as_posix()
            outline.extend([f"Visual assets are in `{relative}`.",""])
        if steps:
            outline.extend(["Diagram stages", "", *[f"- **{name}.** {detail}" for name,detail in steps],""])
        outline.extend([f"**Speaker notes.** {notes}", ""])
    outline.extend(["## Evidence", "",
                    "- Benchmark case rows and summaries are in `study/results.csv`.",
                    "- Numeric values in the slides come from `study/figures/figure_metrics.json`.",
                    "- [SELENE MI reflectance map](https://darts.isas.jaxa.jp/en/datasets/sln-l-mi-5-map-v3.0)",
                    "- [SELENE TC Ortho Map](https://darts.isas.jaxa.jp/en/datasets/sln-l-tc-5-ortho-map-v2.0)", ""])
    OUT.mkdir(exist_ok=True)
    (OUT/"MINERAL_presentation_outline.md").write_text("\n".join(outline))
    prs.save(OUT/"MINERAL_presentation.pptx")


if __name__ == "__main__":
    main()

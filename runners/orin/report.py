"""Tables (report.md) from score_gt.py's frames200 CSV and score_seq.py's seq/ output.
  python -m runners.orin.report DIR   (DIR holds frames200_scores.csv and seq/{recall,first_det}.csv)"""
import collections, csv, statistics as st, sys
O = sys.argv[1].rstrip("/") + "/"
f2 = list(csv.DictReader(open(O + "frames200_scores.csv")))
sq = list(csv.DictReader(open(O + "seq/recall.csv"))); fd = list(csv.DictReader(open(O + "seq/first_det.csv")))
L = []
def pct(h, n): return "-" if not int(n) else "%.3f" % (int(h) / int(n))
L += ["## frames200 recall (IoU 0.5; conf 0.25), bins 58-100 / 100-150 / 150-221 m (n frames %s)" % f2[0]["n_frames_by_bin"], "",
      "| model | backend | 58-100 | 100-150 | 150-221 | all | dets | outside GT | match vs pt32 | mean IoU vs pt32 |", "|---|---|---|---|---|---|---|---|---|---|"]
for r in f2:
    if r["conf"] == "0.25" and r["iou"] == "0.5":
        L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (r["model"], r["backend"], r["recall_58_100"], r["recall_100_150"], r["recall_150_221"], r["recall_all"], r["dets"], r["outside_gt"], r["match_vs_pt32"], r["mean_iou_vs_pt32"]))
L += ["", "## Losses vs pt32 (frames hit by pt32 minus frames hit by pt16/trt, all bins; frames200 n=200, sequences n=%s frames)" % sq[0]["n_frames"], "",
      "Rows show every (model, backend, conf, IoU) with a difference of 1 frame or more; positive = detections LOST relative to pt32, negative = gained.", "",
      "| set | model | backend | conf | IoU | pt32 hits | backend hits | lost |", "|---|---|---|---|---|---|---|---|"]
def hits_f2(r): return round(float(r["recall_all"]) * 200)
ref = {(r["model"], r["conf"], r["iou"]): hits_f2(r) for r in f2 if r["backend"] == "pt32"}
for r in f2:
    k = (r["model"], r["conf"], r["iou"])
    if r["backend"] != "pt32" and ref[k] != hits_f2(r): L.append("| frames200 | %s | %s | %s | %s | %d | %d | %+d |" % (r["model"], r["backend"], r["conf"], r["iou"], ref[k], hits_f2(r), ref[k] - hits_f2(r)))
H = lambda r: int(r["hit_58_100"]) + int(r["hit_100_150"]) + int(r["hit_150_221"])
refs = {(r["model"], r["conf"], r["iou"]): H(r) for r in sq if r["backend"] == "pt32"}
for r in sq:
    k = (r["model"], r["conf"], r["iou"])
    if r["backend"] != "pt32" and refs[k] != H(r): L.append("| 36 seq | %s | %s | %s | %s | %d | %d | %+d |" % (r["model"], r["backend"], r["conf"], r["iou"], refs[k], H(r), refs[k] - H(r)))
L += ["", "## 36 sequences, pooled recall (IoU 0.5; conf 0.25; %s frames) and first-detection distance (mean over runs that detect; m)" % sq[0]["n_frames"], "",
      "| model | backend | 58-100 | 100-150 | 150-221 | outside GT | runs with a detection | first det (m) | confirmed (3 frames, m) |", "|---|---|---|---|---|---|---|---|---|"]
g = collections.defaultdict(list)
for r in fd:
    if r["conf"] == "0.25" and r["iou"] == "0.5": g[(r["model"], r["backend"])].append(r)
for r in sq:
    if r["conf"] == "0.25" and r["iou"] == "0.5":
        rs = g[(r["model"], r["backend"])]; a = [float(x["first_m"]) for x in rs if x["first_m"] != ""]; c = [float(x["confirmed_m"]) for x in rs if x["confirmed_m"] != ""]
        L.append("| %s | %s | %s | %s | %s | %s | %d/%d | %s | %s |" % (r["model"], r["backend"], pct(r["hit_58_100"], r["n_58_100"]), pct(r["hit_100_150"], r["n_100_150"]), pct(r["hit_150_221"], r["n_150_221"]),
              r["outside_gt"], len(a), len(rs), "%.1f +- %.1f" % (st.mean(a), st.stdev(a)) if len(a) > 1 else "-", "%.1f +- %.1f" % (st.mean(c), st.stdev(c)) if len(c) > 1 else "-"))
open(O + "report.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))

"""Plain-language guides, analogies, and metric dictionary for beginners."""

from __future__ import annotations

import html
import re
from typing import Any

TAB_GUIDES: dict[str, dict[str, str]] = {
    "overview": {
        "title": "Health Check & Alerts",
        "question": "Is this vision model safe and reliable enough to trust?",
        "analogy": (
            "Think of this tab like an athlete's physical exam before game day. "
            "Training accuracy alone only measures yesterday's practice; this page "
            "checks honesty, blind spots, stress resistance, and sample size."
        ),
        "what_to_look_for": (
            "Read Automated Risk Callouts first: address red (critical) or amber "
            "(warning) alerts before trusting the model."
        ),
    },
    "slices": {
        "title": "Where Does It Fail?",
        "question": "Which classes, object sizes, edges, or situations trip it up?",
        "analogy": (
            "An overall average hides weak spots — like scoring 90% overall by acing "
            "arithmetic while failing geometry. Here we split scores by class, size, "
            "error cause, and borders, and show the worst real errors side by side."
        ),
        "what_to_look_for": (
            "Watch for large gaps between strong and weak classes, small objects "
            "lagging large ones, or crisp failures in the Failure Gallery."
        ),
    },
    "cal_ood": {
        "title": 'Confidence & "I Don\'t Know"',
        "question": (
            "When it says 90% sure, is it right 90% of the time — and does it speak "
            "up on unfamiliar images?"
        ),
        "analogy": (
            "Like a weather forecaster and a nightclub bouncer: Calibration checks if "
            "'90% rain' truly rains 9 out of 10 times; OOD and Abstention test if the "
            "model says 'I do not know' on strange photos instead of bluffing."
        ),
        "what_to_look_for": (
            "Keep calibration error small (< 0.08), OOD AUROC high (> 0.85), and "
            "check Conformal / Abstention coverage against your safety target."
        ),
    },
    "robustness": {
        "title": "Stress Tests",
        "question": (
            "Does it break when cameras get noisy, blurry, dark, tilted, or zoomed?"
        ),
        "analogy": (
            "A driver who only drives on sunny dry empty roads looks flawless until "
            "the first rainy night. Stress tests replay your images with noise, "
            "blur, lighting shifts, flips, and rotations across Severities 1 to 5."
        ),
        "what_to_look_for": (
            "Check how steeply performance falls from clean images to severity 3-5; "
            "drops > 0.10-0.20 signal real-world fragility."
        ),
    },
    "explain": {
        "title": "Why Did It Predict This?",
        "question": (
            "Is the model looking at the actual object, or cheating from background?"
        ),
        "analogy": (
            "Asking a student to show their scratch work on a math exam. Attribution "
            "highlights which pixels drove a score; Faithfulness and Sanity tests "
            "prove those highlights genuinely matter and are not edge decoration."
        ),
        "what_to_look_for": (
            "Confirm Sanity checks PASS, Insertion AUC beats Deletion AUC, and heat "
            "lands inside the target box or mask rather than the background."
        ),
    },
    "provenance": {
        "title": "Recipe & Metric Dictionary",
        "question": "How was this run configured — and what does every term mean?",
        "analogy": (
            "Your lab notebook plus a plain-English field guide. Provenance saves the "
            "exact dataset fingerprint, split sizes, and seed for reproducibility; "
            "the dictionary translates every metric below."
        ),
        "what_to_look_for": (
            "Verify split sizes (fit vs eval), random seed, and search "
            "the Metric Dictionary for any unfamiliar term."
        ),
    },
}

SECTION_GUIDES: dict[str, dict[str, str]] = {
    "summary": {
        "analogy": (
            "Your dashboard's headline vitals plus 95% confidence bands (wider "
            "bands simply mean fewer test images were evaluated)."
        ),
        "example": (
            "An 'underpowered' badge (n < 30) is like polling 8 people before an "
            "election: directionally useful, not tight enough for strict gating."
        ),
    },
    "detection": {
        "analogy": (
            "How accurately the detector finds AND draws tight boxes around each "
            "class across overlap levels from 50% to 95%."
        ),
        "example": (
            "AP = 0.74 means strong box alignment across loose and strict overlap "
            "bars; AP50 only requires >= 50% overlap."
        ),
    },
    "segmentation": {
        "analogy": (
            "Like grading a pixel-by-pixel coloring book: IoU checks how cleanly the "
            "painted mask overlaps the true object outline."
        ),
        "example": (
            "mIoU = 0.83 means predicted masks strongly align with ground truth on "
            "average across all classes (1.00 = exact match)."
        ),
    },
    "instance_segmentation": {
        "analogy": (
            "Grading individual object cut-outs (Mask R-CNN / YOLO-seg) one by one "
            "instead of only bounding rectangles."
        ),
        "example": (
            "Mask AP50 = 0.85 means 85% of object silhouettes match ground truth at "
            ">= 50% mask overlap."
        ),
    },
    "slices_classification": {
        "analogy": (
            "A per-class report card plus a look-alike table showing which classes "
            "get confused for each other most often."
        ),
        "example": (
            "If 'cat' is 80% while 'automobile' is 100%, look-alike rows show "
            "whether cats are mostly mislabeled as dogs or birds."
        ),
    },
    "slices_detection_buckets": {
        "analogy": (
            "Eye-chart distance check: small (<32x32 px), medium, and large "
            "(>=96x96 px) objects often behave like totally different problems."
        ),
        "example": (
            "A model scoring 0.90 AP50 on large pedestrians can still score 0.25 "
            "AP50 on distant small figures."
        ),
    },
    "slices_detection_tide": {
        "analogy": (
            "TIDE splits detection mistakes into 6 specific causes — instead of one "
            "vague error count, it tells you WHY detections failed."
        ),
        "example": (
            "High bkg means phantom boxes on empty background; high loc means "
            "right label, sloppy box; high miss means undetected objects."
        ),
    },
    "slices_segmentation_bvi": {
        "analogy": (
            "Coloring-book edge vs center check: models usually nail object centers "
            "(interior) while wobbling along outlines (boundary)."
        ),
        "example": (
            "Interior mIoU = 0.87 vs Boundary mIoU = 0.42 shows the model finds "
            "people reliably, only fuzzing their silhouettes."
        ),
    },
    "calibration": {
        "analogy": (
            "The Weather Forecaster Honesty Test: when the model predicts 85% "
            "confidence, does it actually get ~85% right?"
        ),
        "example": (
            "ECE = 0.04 means scores are off by only 4 percentage points on average; "
            "ECE > 0.15 means badly overconfident or underconfident scores."
        ),
    },
    "temperature_scaling": {
        "analogy": (
            "Turning one volume knob (temperature) on raw logits using a held-out "
            "calibration split so probabilities match reality."
        ),
        "example": (
            "Temperature > 1.0 calms overconfidence; Temperature < 1.0 sharpens shy "
            "scores — without altering top-1 accuracy."
        ),
    },
    "isotonic": {
        "analogy": (
            "A flexible staircase remapping fitted on the calibration split when a "
            "single temperature knob is not enough."
        ),
        "example": (
            "Compare before_ece vs after_ece on unseen eval data to verify "
            "recalibration genuinely helped."
        ),
    },
    "conformal": {
        "analogy": (
            "Instead of forcing one risky guess on a blurry image, return a short "
            "candidate list backed by a coverage guarantee."
        ),
        "example": (
            "Target 90% coverage (alpha=0.1) with avg_set_size = 1.05 covers >=90% "
            "of truths while staying nearly single-choice."
        ),
    },
    "ood": {
        "analogy": (
            "The Nightclub Bouncer Test: can the model spot unfamiliar inputs it was "
            "never trained on?"
        ),
        "example": (
            "AUROC = 0.95 means the bouncer cleanly flags strangers; AUROC ~ 0.50 "
            "is no better than a coin flip."
        ),
    },
    "abstention": {
        "analogy": (
            "A careful doctor asking for a human second opinion whenever confidence "
            "falls below your chosen threshold."
        ),
        "example": (
            "Keeping 90% coverage (abstaining on the riskiest 10%) often cuts "
            "remaining mistakes dramatically."
        ),
    },
    "robustness": {
        "analogy": (
            "Bad-weather simulation (noise, blur, brightness, frost) across "
            "severities 1 (mild) to 5 (harsh)."
        ),
        "example": (
            "Watch relative_drop: how much headline score disappears once weather "
            "or sensor noise hits."
        ),
    },
    "geometric": {
        "analogy": (
            "Camera-angle & orientation stress test (rotations, flips, crops, "
            "perspective shifts)."
        ),
        "example": (
            "If small rotations crash accuracy, your training augmentations may be "
            "missing viewpoint variety."
        ),
    },
    "attribution": {
        "analogy": (
            "Highlighters showing which pixels drove the score — and checking "
            "whether heat actually stays inside the object."
        ),
        "example": (
            "mean_energy_in_box = 0.81 means 81% of attribution heat sits inside "
            "the detected box instead of background."
        ),
    },
    "attribution_faithfulness": {
        "analogy": (
            "Deletion AUC erases top highlighted clues first (score should crash "
            "fast -> LOWER wins). Insertion AUC reveals them first onto blank (rise "
            "fast -> HIGHER wins)."
        ),
        "example": (
            "Trustworthy explanations have Insertion AUC > Deletion AUC; if inverted, "
            "the heatmap may be misleading."
        ),
    },
    "attribution_sanity": {
        "analogy": (
            "The Blindfold Test: if scrambling trained weights barely alters the "
            "heatmap, the method is just drawing an edge filter!"
        ),
        "example": (
            "Low |Spearman| correlation after randomizing weights earns a green "
            "PASS badge."
        ),
    },
    "provenance": {
        "analogy": (
            "The exact experiment recipe: model architecture, dataset fingerprint, "
            "split counts, and seed."
        ),
        "example": (
            "Compare two runs fairly only when dataset fingerprint and seed match."
        ),
    },
}

METRIC_GUIDE: dict[str, dict[str, str]] = {
    "accuracy": {
        "label": "Classification Accuracy",
        "direction": "higher",
        "plain": (
            "Share of labeled images predicted correctly (0.93 = 93 of 100 right)."
        ),
    },
    "ece": {
        "label": "Calibration Error (ECE)",
        "direction": "lower",
        "plain": (
            "Average gap between confidence and true accuracy — like saying 90% rain "
            "when it only rains 60% of the time (< 0.05 is good)."
        ),
    },
    "mce": {
        "label": "Worst-Bin Calibration Error (MCE)",
        "direction": "lower",
        "plain": (
            "Largest gap between confidence and accuracy in any single confidence "
            "bucket — catches extreme blind spots."
        ),
    },
    "brier": {
        "label": "Brier Score",
        "direction": "lower",
        "plain": (
            "Squared probability error vs truth; rewards being both right AND "
            "honestly confident (0.00 = perfect)."
        ),
    },
    "nll": {
        "label": "Negative Log-Likelihood (NLL)",
        "direction": "lower",
        "plain": (
            "Strictly penalizes confident wrong guesses (claiming 99% sure when "
            "wrong costs heavily)."
        ),
    },
    "avg_confidence": {
        "label": "Average Confidence",
        "direction": "info",
        "plain": (
            "Mean top probability; compare directly against Accuracy to see over- or "
            "under-confidence."
        ),
    },
    "d_ece": {
        "label": "Detection Calibration Error (D-ECE)",
        "direction": "lower",
        "plain": (
            "Calibration error over boxes: checks if boxes scored 0.85 match real "
            "objects ~85% of the time."
        ),
    },
    "d_mce": {
        "label": "Detection Max Calibration Error (D-MCE)",
        "direction": "lower",
        "plain": (
            "Worst confidence-vs-precision gap in any confidence bin of predicted "
            "boxes."
        ),
    },
    "pixel_ece": {
        "label": "Segmentation Pixel ECE",
        "direction": "lower",
        "plain": (
            "Average gap between per-pixel confidence and actual pixel accuracy "
            "across valid pixels."
        ),
    },
    "pixel_mce": {
        "label": "Segmentation Max Pixel ECE",
        "direction": "lower",
        "plain": "Worst confidence-vs-accuracy gap in any pixel confidence bucket.",
    },
    "pixel_brier": {
        "label": "Segmentation Pixel Brier",
        "direction": "lower",
        "plain": "Pixel-level probability squared error (0.00 = perfect).",
    },
    "pixel_nll": {
        "label": "Segmentation Pixel NLL",
        "direction": "lower",
        "plain": "Pixel log-loss penalizing overconfident wrong class labels.",
    },
    "adaptive_ece": {
        "label": "Adaptive ECE",
        "direction": "lower",
        "plain": (
            "Calibration error with equal-count bins so crowded high-confidence "
            "bins cannot hide errors."
        ),
    },
    "ace": {
        "label": "Adaptive Calibration Error (ACE)",
        "direction": "lower",
        "plain": "Equal-mass binned calibration error (alias of Adaptive ECE).",
    },
    "mean_classwise_ece": {
        "label": "Mean Class-wise ECE",
        "direction": "lower",
        "plain": (
            "Calibration error averaged across classes so rare classes are not "
            "hidden by frequent ones."
        ),
    },
    "temperature": {
        "label": "Fitted Temperature",
        "direction": "info",
        "plain": (
            "Logit divisor fitted on the calibration split (>1 softens overconfidence; "
            "<1 sharpens shy scores)."
        ),
    },
    "before_ece": {
        "label": "ECE Before Recalibration",
        "direction": "lower",
        "plain": "Raw model calibration error measured before post-hoc scaling.",
    },
    "after_ece": {
        "label": "ECE After Recalibration",
        "direction": "lower",
        "plain": "Held-out calibration error after scaling (should drop below Before).",
    },
    "before_d_ece": {
        "label": "D-ECE Before Scaling",
        "direction": "lower",
        "plain": "Raw detector box calibration error before Platt scaling.",
    },
    "after_d_ece": {
        "label": "D-ECE After Scaling",
        "direction": "lower",
        "plain": "Held-out detector box calibration error after score scaling.",
    },
    "before_pixel_ece": {
        "label": "Pixel ECE Before Scaling",
        "direction": "lower",
        "plain": "Raw pixel calibration error before temperature scaling.",
    },
    "after_pixel_ece": {
        "label": "Pixel ECE After Scaling",
        "direction": "lower",
        "plain": "Held-out pixel calibration error after temperature scaling.",
    },
    "after_brier": {
        "label": "Brier After Scaling",
        "direction": "lower",
        "plain": "Held-out Brier score after confidence scaling.",
    },
    "after_nll": {
        "label": "NLL After Scaling",
        "direction": "lower",
        "plain": "Held-out negative log-likelihood after calibration.",
    },
    "after_pixel_nll": {
        "label": "Pixel NLL After Scaling",
        "direction": "lower",
        "plain": "Held-out pixel log-loss after temperature scaling.",
    },
    "alpha": {
        "label": "Conformal Risk Level (alpha)",
        "direction": "info",
        "plain": "Allowed error budget (alpha = 0.10 asks for >= 90% coverage).",
    },
    "target_coverage": {
        "label": "Target Coverage (1 - alpha)",
        "direction": "target",
        "plain": (
            "Minimum share of true labels prediction sets aim to cover (e.g. 0.90)."
        ),
    },
    "empirical_coverage": {
        "label": "Observed Conformal Coverage",
        "direction": "higher",
        "plain": "Actual share of test images whose set contains the true class.",
    },
    "avg_set_size": {
        "label": "Average Prediction Set Size",
        "direction": "lower",
        "plain": (
            "Mean candidate labels returned per image (~1.0 = crisp singletons; "
            "large sets signal high uncertainty)."
        ),
    },
    "conformal_coverage": {
        "label": "Conformal Coverage",
        "direction": "higher",
        "plain": (
            "Actual share of held-out images whose conformal candidate list "
            "contains the true class."
        ),
    },
    "conformal_avg_set_size": {
        "label": "Conformal Avg Set Size",
        "direction": "lower",
        "plain": (
            "Average number of candidate classes kept per image (~1.0 means "
            "confident single choices)."
        ),
    },
    "singleton_rate": {
        "label": "Singleton Rate",
        "direction": "higher",
        "plain": "Share of images where conformal commits to one unambiguous answer.",
    },
    "empty_set_rate": {
        "label": "Empty-Set Rate",
        "direction": "lower",
        "plain": "Share of inputs where conformal returns 0 plausible classes.",
    },
    "abstain_rate": {
        "label": "Conformal Abstention Rate",
        "direction": "info",
        "plain": "Share of images where conformal hedges instead of returning 1 label.",
    },
    "singleton_accuracy": {
        "label": "Accuracy When Committed",
        "direction": "higher",
        "plain": "Accuracy strictly on single-label conformal outputs.",
    },
    "qhat": {
        "label": "Conformal Cutoff (qhat)",
        "direction": "info",
        "plain": (
            "Calibrated quantile deciding when extra labels enter prediction sets."
        ),
    },
    "auroc": {
        "label": "OOD Separation (AUROC)",
        "direction": "higher",
        "plain": (
            "Chance a normal ID image scores higher than an unfamiliar OOD image "
            "(1.00 = perfect bouncer, 0.50 = coin flip)."
        ),
    },
    "aupr": {
        "label": "OOD Precision-Recall (AUPR)",
        "direction": "higher",
        "plain": "Precision-recall area separating ID from OOD inputs.",
    },
    "fpr_at_95_tpr": {
        "label": "False Alarms at 95% Recall",
        "direction": "lower",
        "plain": (
            "Share of OOD inputs sneaking past when keeping 95% of normal inputs "
            "(0.05 = tight, 0.70 = leaky)."
        ),
    },
    "ood_fp_per_image": {
        "label": "OOD Hallucinated Boxes / Image",
        "direction": "lower",
        "plain": "Average confident boxes drawn on non-target OOD images.",
    },
    "ood_empty_image_rate": {
        "label": "OOD Clean-Rejection Rate",
        "direction": "higher",
        "plain": "Share of OOD images where the detector properly emits zero boxes.",
    },
    "threshold": {
        "label": "Confidence Threshold",
        "direction": "info",
        "plain": "Minimum confidence required to act; lower scores abstain.",
    },
    "coverage": {
        "label": "Abstention Coverage",
        "direction": "higher",
        "plain": "Share of test inputs accepted above the confidence threshold.",
    },
    "risk": {
        "label": "Error Rate on Kept Predictions",
        "direction": "lower",
        "plain": "Mistake rate strictly among predictions accepted above threshold.",
    },
    "selective_risk": {
        "label": "Selective Error Risk",
        "direction": "lower",
        "plain": "Error rate on non-abstained predictions at the active threshold.",
    },
    "selective_miou": {
        "label": "Selective Mask mIoU",
        "direction": "higher",
        "plain": "Mask mIoU evaluated strictly on confident non-abstained pixels.",
    },
    "abstention_coverage": {
        "label": "Fraction Handled (Coverage)",
        "direction": "higher",
        "plain": "Share of samples/pixels accepted without abstaining.",
    },
    "abstention_selective_risk": {
        "label": "Error Rate When Answered",
        "direction": "lower",
        "plain": "Error rate on accepted outputs after rejecting uncertain cases.",
    },
    "abstention_precision": {
        "label": "Kept Box Precision",
        "direction": "higher",
        "plain": "Share of kept boxes above threshold that match ground truth.",
    },
    "abstention_recall": {
        "label": "Kept Box Recall",
        "direction": "higher",
        "plain": "Share of true objects still detected above the confidence bar.",
    },
    "abstention_selective_miou": {
        "label": "Confident-Pixel mIoU",
        "direction": "higher",
        "plain": "Segmentation mIoU strictly on confident pixels above threshold.",
    },
    "map": {
        "label": "COCO mAP (0.50:0.95)",
        "direction": "higher",
        "plain": (
            "Headline detection score averaged across 50% to 95% box-overlap "
            "strictness (1.00 = exact boxes)."
        ),
    },
    "map50": {
        "label": "Detection mAP@50",
        "direction": "higher",
        "plain": "Detection AP counting boxes with >= 50% overlap as hits.",
    },
    "mask_map": {
        "label": "Instance Mask mAP (0.50:0.95)",
        "direction": "higher",
        "plain": (
            "Headline instance-segmentation score averaged across 50% to 95% "
            "pixel-mask overlap bars."
        ),
    },
    "mask_map50": {
        "label": "Instance Mask AP@50",
        "direction": "higher",
        "plain": "Instance AP counting predicted masks with >= 50% mask IoU as hits.",
    },
    "mask_map75": {
        "label": "Instance Mask AP@75",
        "direction": "higher",
        "plain": (
            "Strict instance AP requiring >= 75% mask IoU — tests silhouette crispness."
        ),
    },
    "mask_d_ece": {
        "label": "Instance Mask Calibration Error (D-ECE)",
        "direction": "lower",
        "plain": (
            "Calibration gap checking whether predicted instance confidence matches "
            "mask-IoU true positive rate."
        ),
    },
    "mean_mask_iou": {
        "label": "Matched Instance Mask IoU",
        "direction": "higher",
        "plain": "Average mask overlap across correctly detected instances.",
    },
    "mean_boundary_iou": {
        "label": "Matched Instance Boundary IoU",
        "direction": "higher",
        "plain": "Mask silhouette alignment strictly along instance borders.",
    },
    "mean_interior_iou": {
        "label": "Matched Instance Interior IoU",
        "direction": "higher",
        "plain": "Mask alignment strictly inside instance object centers.",
    },
    "mean_boundary_interior_gap": {
        "label": "Instance Edge-vs-Interior Drop",
        "direction": "lower",
        "plain": (
            "Interior IoU minus Boundary IoU across instances "
            "(> 0.15 signals fuzzy edges)."
        ),
    },
    "miou": {
        "label": "Mean IoU (mIoU)",
        "direction": "higher",
        "plain": "Average mask overlap across classes (1.00 = exact pixel outline).",
    },
    "dice": {
        "label": "Mean Dice / F1 Score",
        "direction": "higher",
        "plain": "Mask overlap score closely tied to IoU.",
    },
    "pixel_accuracy": {
        "label": "Pixel Accuracy",
        "direction": "higher",
        "plain": "Raw share of valid pixels predicted with the right class.",
    },
    "clean_accuracy": {
        "label": "Clean Baseline Score",
        "direction": "higher",
        "plain": "Original unperturbed score before image stress tests.",
    },
    "mean_corruption_accuracy": {
        "label": "Mean Stress Accuracy",
        "direction": "higher",
        "plain": "Average accuracy across all corruption types and severities (1-5).",
    },
    "mean_corruption_map": {
        "label": "Mean Stress mAP",
        "direction": "higher",
        "plain": "Average COCO mAP across all tested image corruptions.",
    },
    "mean_corruption_miou": {
        "label": "Mean Stress mIoU",
        "direction": "higher",
        "plain": "Average segmentation mIoU across all tested image corruptions.",
    },
    "mean_geometric_accuracy": {
        "label": "Mean Geometric Accuracy",
        "direction": "higher",
        "plain": "Average accuracy under flips, rotations, crops, and warps.",
    },
    "relative_drop": {
        "label": "Relative Stress Drop",
        "direction": "lower",
        "plain": "Clean score minus mean stressed score (0.00 = unbothered).",
    },
    "relative_drop_ratio": {
        "label": "Relative Drop Ratio",
        "direction": "lower",
        "plain": "Share of clean performance lost under stress (0.15 = -15%).",
    },
    "clean_metric": {
        "label": "Clean Baseline Metric",
        "direction": "higher",
        "plain": "Unperturbed headline score (mAP or mIoU) before stress tests.",
    },
    "mean_corrupted_metric": {
        "label": "Mean Stressed Metric",
        "direction": "higher",
        "plain": "Average headline score across all tested corruptions or warps.",
    },
    "absolute_drop": {
        "label": "Absolute Stress Drop",
        "direction": "lower",
        "plain": "Clean baseline metric minus mean stressed metric (0.00 = no loss).",
    },
    "translation": {
        "label": "Translation Stability",
        "direction": "higher",
        "plain": (
            "Prediction agreement rate after small pixel shifts left/right/up/down."
        ),
    },
    "resize": {
        "label": "Resize Stability",
        "direction": "higher",
        "plain": "Prediction agreement rate after mild zoom-in/out resampling.",
    },
    "perspective": {
        "label": "Perspective Stability",
        "direction": "higher",
        "plain": "Prediction agreement rate under mild camera-angle perspective tilt.",
    },
    "scale_crop": {
        "label": "Scale & Crop Perturbation",
        "direction": "higher",
        "plain": "Score under zoomed/cropped framing shifts.",
    },
    "deletion_auc": {
        "label": "Deletion AUC (Faithfulness)",
        "direction": "lower",
        "plain": (
            "Score area as top heatmap clues are erased first — fast crash means "
            "true importance (LOWER is better)."
        ),
    },
    "insertion_auc": {
        "label": "Insertion AUC (Faithfulness)",
        "direction": "higher",
        "plain": (
            "Score area as top heatmap clues are revealed onto blank canvas — fast "
            "climb proves relevance (HIGHER is better)."
        ),
    },
    "mean_energy_in_box": {
        "label": "Attribution Energy in Box",
        "direction": "higher",
        "plain": "Share of heatmap energy inside the explained box vs outside.",
    },
    "mean_energy_in_region": {
        "label": "Attribution Energy in Mask",
        "direction": "higher",
        "plain": "Share of heatmap energy inside the explained class region.",
    },
    "pointing_game_accuracy": {
        "label": "Pointing-Game Accuracy",
        "direction": "higher",
        "plain": "Fraction of images where peak heatmap pixel hits inside the object.",
    },
    "worst_class_accuracy": {
        "label": "Weakest Class Accuracy",
        "direction": "higher",
        "plain": "Lowest single-class accuracy across all classes.",
    },
    "high_confidence_error_rate": {
        "label": "Silent High-Confidence Errors",
        "direction": "lower",
        "plain": "Share of samples misclassified with >= 80% confidence.",
    },
    "tide_dominant_error": {
        "label": "Top TIDE Failure Cause",
        "direction": "info",
        "plain": ("Most frequent detection mistake (cls, loc, both, dupe, bkg, miss)."),
    },
    "small_object_ap50": {
        "label": "Small-Object AP50 (< 32x32 px)",
        "direction": "higher",
        "plain": "Detection AP@50 strictly on small objects under 1,024 sq px.",
    },
    "boundary_miou": {
        "label": "Edge / Boundary mIoU",
        "direction": "higher",
        "plain": "Mask IoU along thin object borders where precision is hardest.",
    },
    "interior_miou": {
        "label": "Object Interior mIoU",
        "direction": "higher",
        "plain": "Mask IoU inside solid object centers away from borders.",
    },
    "boundary_accuracy": {
        "label": "Edge / Boundary Accuracy",
        "direction": "higher",
        "plain": "Pixel accuracy strictly along object edges.",
    },
    "interior_accuracy": {
        "label": "Object Interior Accuracy",
        "direction": "higher",
        "plain": "Pixel accuracy strictly inside regions away from class borders.",
    },
    "boundary_pixel_fraction": {
        "label": "Boundary Pixel Share",
        "direction": "info",
        "plain": "Fraction of valid image pixels sitting on class borders.",
    },
    "boundary_interior_gap": {
        "label": "Interior vs Boundary Gap",
        "direction": "lower",
        "plain": "Interior minus Boundary mIoU (> 0.15 signals ragged outlines).",
    },
    "boundary_width": {
        "label": "Boundary Band Width (px)",
        "direction": "info",
        "plain": "Pixel radius around true class edges counted as boundary.",
    },
    "boundary_pixels": {
        "label": "Boundary Pixel Count",
        "direction": "info",
        "plain": "Total valid pixels lying on class borders.",
    },
    "interior_pixels": {
        "label": "Interior Pixel Count",
        "direction": "info",
        "plain": "Total valid pixels lying cleanly inside regions.",
    },
    "n_samples": {
        "label": "Images Evaluated",
        "direction": "info",
        "plain": "Total test images graded; n >= 30 avoids 'underpowered' wide bands.",
    },
    "n_classes": {
        "label": "Number of Classes",
        "direction": "info",
        "plain": "Distinct target categories present or configured.",
    },
    "n_pixels": {
        "label": "Valid Pixels Evaluated",
        "direction": "info",
        "plain": "Total non-ignored pixels graded across all masks.",
    },
    "fit_size": {
        "label": "Calibration Fit Split Size",
        "direction": "info",
        "plain": "Samples reserved for fitting scaling/conformal parameters.",
    },
    "eval_size": {
        "label": "Calibration Eval Split Size",
        "direction": "info",
        "plain": "Held-out unseen samples used for scoring calibration.",
    },
    "fit_split": {
        "label": "Fit Split Fraction",
        "direction": "info",
        "plain": "Share of labeled data held out for post-hoc calibration.",
    },
    "n_predictions": {
        "label": "Predicted Boxes Scored",
        "direction": "info",
        "plain": "Total candidate detections evaluated for calibration.",
    },
    "n_matched": {
        "label": "Matched True Positives",
        "direction": "info",
        "plain": "Predicted boxes matched to same-class ground truth.",
    },
    "iou_threshold": {
        "label": "IoU Match Threshold",
        "direction": "info",
        "plain": "Minimum box overlap (e.g. 0.50 = 50%) needed for a match.",
    },
    "scale": {
        "label": "Platt Scaling Slope",
        "direction": "info",
        "plain": "Fitted slope multiplier recalibrating raw box scores.",
    },
    "bias": {
        "label": "Platt Scaling Offset",
        "direction": "info",
        "plain": "Fitted shift recalibrating baseline box confidence.",
    },
    "n_unlabeled_excluded": {
        "label": "Unlabeled Images Excluded",
        "direction": "info",
        "plain": "Images without valid labels safely skipped when grading accuracy.",
    },
    "correct": {
        "label": "True Positive Box (correct)",
        "direction": "higher",
        "plain": "Right class and IoU >= threshold with an unmatched true object.",
    },
    "cls": {
        "label": "Class Confusion (cls)",
        "direction": "lower",
        "plain": "Tight box (IoU >= 0.5) on the object, but wrong predicted class.",
    },
    "loc": {
        "label": "Sloppy Localization (loc)",
        "direction": "lower",
        "plain": "Right class, but box shifted/sized loosely (0.1 <= IoU < 0.5).",
    },
    "both": {
        "label": "Class + Location Error (both)",
        "direction": "lower",
        "plain": "Both wrong class AND loose overlap (0.1 <= IoU < 0.5).",
    },
    "dupe": {
        "label": "Duplicate Box (dupe)",
        "direction": "lower",
        "plain": "Extra box on an object already matched by a higher-scoring box.",
    },
    "bkg": {
        "label": "Background Hallucination (bkg)",
        "direction": "lower",
        "plain": "Confident box drawn on empty background (IoU < 0.1).",
    },
    "miss": {
        "label": "Missed Ground Truth (miss)",
        "direction": "lower",
        "plain": "Real object had no matching confident prediction (false negative).",
    },
    "confidence_drift": {
        "label": "Confidence Drift (KS)",
        "direction": "lower",
        "plain": (
            "KS distance between baseline and candidate prediction confidences "
            "(0.00 = no shift)."
        ),
    },
    "prediction_drift": {
        "label": "Prediction Drift (TV)",
        "direction": "lower",
        "plain": (
            "Total Variation distance between predicted class distributions "
            "(0.00 = identical)."
        ),
    },
    "embedding_drift": {
        "label": "Embedding Drift (MMD)",
        "direction": "lower",
        "plain": (
            "RBF-kernel MMD distance between baseline and candidate "
            "representations (0.00 = identical)."
        ),
    },
    "n_empty_images": {
        "label": "Empty-Target Images",
        "direction": "info",
        "plain": (
            "Images with zero ground-truth objects (detection) or all-background "
            "masks (segmentation)."
        ),
    },
    "n_nonempty_images": {
        "label": "Non-Empty Images",
        "direction": "info",
        "plain": (
            "Images containing at least one ground-truth object or foreground pixel."
        ),
    },
    "n_images_with_fp": {
        "label": "Empty Images With False Positives",
        "direction": "lower",
        "plain": (
            "Empty-target images where the model still predicted spurious boxes "
            "or foreground pixels."
        ),
    },
    "empty_fp_rate": {
        "label": "Empty-Target False-Positive Rate",
        "direction": "lower",
        "plain": (
            "Share of empty/background-only images that triggered at least one "
            "false detection or foreground mask (0.00 = zero hallucinations)."
        ),
    },
    "total_empty_fps": {
        "label": "Total Empty-Image False Boxes",
        "direction": "lower",
        "plain": "Total spurious boxes drawn across all empty-target images.",
    },
    "mean_fps_per_empty_image": {
        "label": "Mean False Boxes per Empty Image",
        "direction": "lower",
        "plain": "Average spurious boxes predicted on an image with no real objects.",
    },
    "mean_fp_pixel_fraction": {
        "label": "Mean False Foreground Area (Empty Images)",
        "direction": "lower",
        "plain": (
            "Average fraction of pixels wrongly painted as foreground on "
            "all-background images."
        ),
    },
    "score_threshold": {
        "label": "Score Cutoff Threshold",
        "direction": "info",
        "plain": (
            "Minimum box confidence required to retain a prediction for evaluation."
        ),
    },
    "precision": {
        "label": "Precision",
        "direction": "higher",
        "plain": (
            "Share of kept detections that truly match a labeled ground-truth object."
        ),
    },
    "recall": {
        "label": "Recall",
        "direction": "higher",
        "plain": (
            "Share of ground-truth objects successfully found at the active threshold."
        ),
    },
    "f1": {
        "label": "F1 Score",
        "direction": "higher",
        "plain": (
            "Harmonic balance of Precision and Recall "
            "(1.00 = no misses, no false boxes)."
        ),
    },
    "fp_per_image": {
        "label": "FP Per Image",
        "direction": "lower",
        "plain": (
            "Average spurious detections drawn per image at the active threshold."
        ),
    },
    "n_kept": {
        "label": "Kept Predictions",
        "direction": "info",
        "plain": "Total detections kept above the active confidence threshold.",
    },
    "n_total_predictions": {
        "label": "Total Raw Predictions",
        "direction": "info",
        "plain": "Total candidate detections emitted before confidence thresholding.",
    },
    "n_ground_truth": {
        "label": "Ground-Truth Objects",
        "direction": "info",
        "plain": "Total labeled ground-truth objects across the evaluated images.",
    },
    "selective_accuracy": {
        "label": "Selective Accuracy",
        "direction": "higher",
        "plain": (
            "Accuracy strictly on samples accepted above the abstention threshold."
        ),
    },
    "selective_pixel_accuracy": {
        "label": "Selective Pixel Accuracy",
        "direction": "higher",
        "plain": (
            "Pixel accuracy strictly on confident non-abstained segmentation pixels."
        ),
    },
    "has_boundaries": {
        "label": "Boundaries Present",
        "direction": "info",
        "plain": (
            "Whether evaluated masks contain class borders needed to score edge IoU."
        ),
    },
    "brightness": {
        "label": "Brightness Stability",
        "direction": "higher",
        "plain": "Prediction agreement rate under mild exposure and brightness shifts.",
    },
    "n": {
        "label": "Sample Count (n)",
        "direction": "info",
        "plain": (
            "Number of samples evaluated in this split or slice "
            "(n >= 30 avoids wide intervals)."
        ),
    },
}


_TITLE_ACRONYMS = {
    "ood": "OOD",
    "ece": "ECE",
    "mce": "MCE",
    "nll": "NLL",
    "tide": "TIDE",
    "ap": "AP",
    "map": "mAP",
    "iou": "IoU",
    "miou": "mIoU",
    "auroc": "AUROC",
    "aupr": "AUPR",
    "fpr": "FPR",
    "tpr": "TPR",
    "fp": "FP",
    "tp": "TP",
    "fn": "FN",
    "tn": "TN",
    "gt": "GT",
    "ci": "CI",
    "id": "ID",
    "vs": "vs",
    "msp": "MSP",
    "lac": "LAC",
    "aps": "APS",
    "cifar": "CIFAR",
    "cifar10": "CIFAR-10",
    "cnn": "CNN",
    "vit": "ViT",
    "hf": "HF",
    "onnx": "ONNX",
    "cam": "CAM",
    "rise": "RISE",
    "f1": "F1",
}


def format_title(name: str) -> str:
    """Format an identifier or filename stem with technical acronym casing."""
    cleaned = name.strip()
    cleaned = re.sub(r"\.(png|jpe?g|svg)(?=$|[_\s-])", "", cleaned, flags=re.IGNORECASE)
    for prefix, replacement in (
        ("box_attribution_box_", "box_attribution_"),
        ("mask_attribution_mask_", "mask_attribution_"),
    ):
        if cleaned.lower().startswith(prefix):
            cleaned = replacement + cleaned[len(prefix) :]
            break
    words = cleaned.replace("_", " ").strip().split()
    tokens = [_TITLE_ACRONYMS.get(w.lower(), w.title()) for w in words]
    deduped: list[str] = []
    for tok in tokens:
        if not deduped or deduped[-1].lower() != tok.lower():
            deduped.append(tok)
    return " ".join(deduped)


def describe_metric(key: str) -> dict[str, str]:
    """Return human-readable label, goal direction, and plain analogy for a key."""
    if key in METRIC_GUIDE:
        return METRIC_GUIDE[key]
    pretty = format_title(key)
    return {
        "label": pretty,
        "direction": "info",
        "plain": "Measured diagnostic metric recorded during this evaluation.",
    }


def format_direction_pill(direction: str) -> str:
    """Render a compact HTML chip indicating whether higher or lower is better."""
    mapping = {
        "higher": ("dir-higher", "Higher ↑"),
        "lower": ("dir-lower", "Lower ↓"),
        "target": ("dir-target", "Target"),
        "info": ("dir-info", "Context"),
    }
    cls, text = mapping.get(direction, ("dir-info", "Context"))
    return f"<span class='dir-pill {cls}'>{html.escape(text)}</span>"


def render_guide_box(title: str, data: dict[str, str]) -> str:
    """Render a beginner-friendly analogy & example callout box."""
    parts = [
        f"<div class='guide-box'><div class='guide-title'>{html.escape(title)}</div>"
    ]
    if "question" in data:
        parts.append(
            f"<div class='guide-q'><b>Question:</b> "
            f"{html.escape(data['question'])}</div>"
        )
    if "analogy" in data:
        parts.append(
            f"<div class='guide-a'><b>Plain-English Analogy:</b> "
            f"{html.escape(data['analogy'])}</div>"
        )
    if "example" in data:
        ex_esc = html.escape(data["example"])
        parts.append(f"<div class='guide-ex'><b>Example:</b> {ex_esc}</div>")
    if "what_to_look_for" in data:
        parts.append(
            f"<div class='guide-tip'><b>What to look for:</b> "
            f"{html.escape(data['what_to_look_for'])}</div>"
        )
    parts.append("</div>")
    return "".join(parts)


def ordered_glossary_entries(
    keys: set[str] | None = None,
) -> list[tuple[str, dict[str, str]]]:
    """Return glossary entries, prioritizing metrics active in the current run."""
    if not keys:
        return list(METRIC_GUIDE.items())
    active = [(k, METRIC_GUIDE[k]) for k in METRIC_GUIDE if k in keys]
    rest = [(k, METRIC_GUIDE[k]) for k in METRIC_GUIDE if k not in keys]
    return active + rest


def collect_known_keys(
    summary_data: dict[str, Any], sections: dict[str, Any]
) -> set[str]:
    """Collect metric keys present in this report to highlight them first."""
    found: set[str] = {k for k in summary_data if k != "estimates"}
    for sec in sections.values():
        if isinstance(sec, dict):
            found.update(sec.keys())
            for sub in sec.values():
                if isinstance(sub, dict):
                    found.update(sub.keys())
    return found

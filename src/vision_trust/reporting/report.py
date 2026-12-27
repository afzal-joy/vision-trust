"""Trust report object and self-contained HTML Evidence Pack for vision-trust."""

from __future__ import annotations

import base64
import html
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from vision_trust.core.protocol import EvaluationProtocol
from vision_trust.reporting.gates import GateOutcome, evaluate_gates, load_gate_policy
from vision_trust.reporting.glossary import (
    SECTION_GUIDES,
    TAB_GUIDES,
    collect_known_keys,
    describe_metric,
    format_direction_pill,
    format_title,
    ordered_glossary_entries,
    render_guide_box,
)
from vision_trust.storage.run_store import RunManifest


@dataclass
class TrustReport:
    """A complete trust-evaluation report for one run."""

    manifest: RunManifest
    sections: dict[str, Any] = field(default_factory=dict)
    summary_data: dict[str, Any] = field(default_factory=dict)
    protocol: EvaluationProtocol | None = None

    def summary(self) -> dict[str, Any]:
        """Return the high-level summary metrics for this run."""
        return dict(self.summary_data)

    def gate(
        self,
        policy: dict[str, Any] | str | Path,
        baseline: dict[str, Any] | str | Path | None = None,
    ) -> GateOutcome:
        """Evaluate a gate policy against this report."""
        if isinstance(policy, (str, Path)):
            policy = load_gate_policy(policy)
        baseline_dict: dict[str, Any] | None = None
        if isinstance(baseline, (str, Path)):
            from vision_trust.reporting.compare import load_baseline

            baseline_dict = load_baseline(baseline)
        elif isinstance(baseline, dict):
            baseline_dict = baseline
        return evaluate_gates(self.to_dict(), policy, baseline=baseline_dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "manifest": asdict(self.manifest),
            "protocol": self.protocol.to_dict() if self.protocol else None,
            "sections": self.sections,
            "summary": self.summary_data,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, default=str)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json(), encoding="utf-8")
        return path

    def to_html(
        self,
        base_dir: Path | None = None,
        *,
        html_dir: Path | None = None,
        embed_images: bool = True,
    ) -> str:
        """Render a single-file, self-contained HTML Evidence Pack.

        `base_dir` resolves relative artifact paths. `html_dir` resolves
        portable relative links when `embed_images=False`. When
        `embed_images=True` (default), all plots, overlays, and failure cards
        are base64-embedded so the file opens cleanly offline anywhere.
        """
        base = base_dir.resolve() if base_dir is not None else Path.cwd()
        html_directory = html_dir.resolve() if html_dir is not None else base

        callouts = generate_risk_callouts(self.summary_data, self.sections)
        callouts_html = _render_callouts_card(callouts)
        kpi_html = _render_kpi_strip(self.summary_data)
        summary_html = self._render_summary()

        plot_artifacts_html = self._render_filtered_artifacts(
            base,
            html_directory,
            embed_images=embed_images,
            include_prefixes=(
                "reliability_",
                "corruption_",
                "geometric_",
                "ood_",
                "per_class_",
                "score_",
            ),
            exclude_prefixes=(
                "failure_",
                "attribution_",
                "box_attribution_",
                "mask_attribution_",
                "uncertainty_",
            ),
            heading="Charts & Diagnostic Plots",
        )
        overlay_artifacts_html = self._render_filtered_artifacts(
            base,
            html_directory,
            embed_images=embed_images,
            include_prefixes=("detection_overlay_", "segmentation_overlay_"),
            exclude_prefixes=(),
            heading="Sample Prediction Overlays",
        )
        cal_ood_plots_html = self._render_filtered_artifacts(
            base,
            html_directory,
            embed_images=embed_images,
            include_prefixes=("reliability_", "ood_", "score_"),
            exclude_prefixes=("failure_", "attribution_"),
            heading="Calibration & OOD Visuals",
        )
        rob_plots_html = self._render_filtered_artifacts(
            base,
            html_directory,
            embed_images=embed_images,
            include_prefixes=("corruption_", "geometric_"),
            exclude_prefixes=(),
            heading="Stress-Test Curves",
        )
        explain_artifacts_html = self._render_filtered_artifacts(
            base,
            html_directory,
            embed_images=embed_images,
            include_prefixes=(
                "attribution_",
                "box_attribution_",
                "mask_attribution_",
                "uncertainty_",
            ),
            exclude_prefixes=(),
            heading="Attribution & Uncertainty Overlays",
        )

        # Render each section as structured tables + plain-English guide.
        rendered_sections: dict[str, str] = {}
        for name, value in self.sections.items():
            title = _pretty_title(name)
            guide = (
                render_guide_box(f"How to read {title}", SECTION_GUIDES[name])
                if name in SECTION_GUIDES
                else ""
            )
            if name == "slices" and isinstance(value, dict):
                body_html = _render_slices_section(
                    value,
                    base,
                    html_directory,
                    embed_images=embed_images,
                    artifacts=self.manifest.artifacts,
                )
            else:
                table = _render_section_table(name, value)
                body_html = table if table is not None else _render_generic_table(value)
            rendered_sections[name] = (
                f"<div class='card' data-section='{html.escape(name)}'>"
                f"<h2>{html.escape(title)}</h2>{guide}{body_html}</div>"
            )

        provenance_cards = _render_provenance_and_glossary(
            self.manifest,
            self.protocol,
            self.summary_data,
            self.sections,
            rendered_sections,
        )

        overview_cards = (
            _tab_banner("overview")
            + callouts_html
            + "<div class='card'><h2>Summary</h2>"
            + render_guide_box("How to read Summary", SECTION_GUIDES["summary"])
            + f"{kpi_html}{summary_html}</div>"
            + "".join(
                rendered_sections[k]
                for k in ("detection", "instance_segmentation", "segmentation")
                if k in rendered_sections
            )
            + plot_artifacts_html
            + overlay_artifacts_html
        )
        slices_cards = _tab_banner("slices") + rendered_sections.get(
            "slices",
            "<div class='card'><h2>Slices &amp; Failure Gallery</h2>"
            "<p class='muted'>No slice analysis recorded in this run.</p></div>",
        )
        cal_ood_cards = _tab_banner("cal_ood") + (
            (
                "".join(
                    rendered_sections[k]
                    for k in ("calibration", "ood", "abstention")
                    if k in rendered_sections
                )
                + cal_ood_plots_html
            )
            or "<div class='card'><p class='muted'>"
            "No calibration or OOD sections recorded.</p></div>"
        )
        rob_cards = _tab_banner("robustness") + (
            (
                "".join(
                    rendered_sections[k]
                    for k in ("robustness", "geometric", "adversarial")
                    if k in rendered_sections
                )
                + rob_plots_html
            )
            or "<div class='card'><p class='muted'>"
            "No robustness sections recorded.</p></div>"
        )
        explain_cards = _tab_banner("explain") + (
            (
                "".join(
                    rendered_sections[k]
                    for k in (
                        "attribution",
                        "attribution_faithfulness",
                        "attribution_sanity",
                    )
                    if k in rendered_sections
                )
                + explain_artifacts_html
            )
            or "<div class='card'><p class='muted'>"
            "No attribution sections recorded.</p></div>"
        )

        return _assemble_html_document(
            manifest=self.manifest,
            overview_cards=overview_cards,
            slices_cards=slices_cards,
            cal_ood_cards=cal_ood_cards,
            rob_cards=rob_cards,
            explain_cards=explain_cards,
            provenance_cards=provenance_cards,
        )

    def _render_filtered_artifacts(
        self,
        artifact_root: Path,
        html_dir: Path,
        *,
        embed_images: bool,
        include_prefixes: tuple[str, ...],
        exclude_prefixes: tuple[str, ...],
        heading: str,
    ) -> str:
        if not self.manifest.artifacts:
            return ""
        figures: list[str] = []
        for name, path_text in self.manifest.artifacts.items():
            if exclude_prefixes and name.startswith(exclude_prefixes):
                continue
            if include_prefixes and not name.startswith(include_prefixes):
                continue
            src = _resolve_image_src(
                path_text, artifact_root, html_dir, embed_images=embed_images
            )
            if src is None:
                continue
            pretty = _pretty_title(name)
            figures.append(
                f"<figure><img src='{html.escape(src)}' alt='{html.escape(name)}'>"
                f"<figcaption>{html.escape(pretty)}</figcaption></figure>"
            )
        if not figures:
            return ""
        return (
            f"<div class='card'><h2>{html.escape(heading)}</h2>"
            f"<div class='artifacts-grid'>{''.join(figures)}</div></div>"
        )

    def save_html(
        self,
        path: str | Path,
        base_dir: str | Path | None = None,
        *,
        embed_images: bool = True,
    ) -> Path:
        """Save the HTML Evidence Pack, resolving artifacts from `base_dir`."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        artifact_root = Path(base_dir) if base_dir is not None else path.parent
        path.write_text(
            self.to_html(
                base_dir=artifact_root,
                html_dir=path.parent,
                embed_images=embed_images,
            ),
            encoding="utf-8",
        )
        return path

    def _render_summary(self) -> str:
        """Render a 4-column plain-English summary table with 95% CIs."""
        estimates = self.summary_data.get("estimates", {}) or {}
        rows: list[str] = []
        for key, value in self.summary_data.items():
            if key == "estimates" or isinstance(value, (dict, list)):
                continue
            info = describe_metric(str(key))
            dir_pill = format_direction_pill(info["direction"])
            estimate = estimates.get(key) if isinstance(estimates, dict) else None
            interval = (
                _format_estimate_badge(estimate) or "<span class='muted'>—</span>"
            )
            rows.append(
                "<tr>"
                f"<td><b>{html.escape(info['label'])}</b> {dir_pill}"
                f"<div class='raw-key'><code>{html.escape(str(key))}</code></div></td>"
                f"<td class='num'>{html.escape(_fmt_value(value))}</td>"
                f"<td>{interval}</td>"
                f"<td class='wrap muted'>{html.escape(info['plain'])}</td>"
                "</tr>"
            )
        if not rows:
            return "<p class='muted'>No summary metrics recorded.</p>"
        return _wrap_table(
            "<table class='metrics'>"
            "<colgroup><col style='width:30%'><col style='width:10%'>"
            "<col style='width:20%'><col style='width:40%'></colgroup>"
            "<thead><tr><th>Metric</th><th class='num'>Value</th>"
            "<th>95% Interval</th><th>What It Means (Plain English)</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table>"
        )


def _assemble_html_document(
    *,
    manifest: RunManifest,
    overview_cards: str,
    slices_cards: str,
    cal_ood_cards: str,
    rob_cards: str,
    explain_cards: str,
    provenance_cards: str,
) -> str:
    return f"""<!doctype html>
<html lang='en'>
<head>
<meta charset='utf-8'>
<meta name='viewport' content='width=device-width, initial-scale=1'>
<title>vision-trust Evidence Pack — {html.escape(manifest.run_id)}</title>
<style>
  :root {{
    --bg: #f1f5f9;
    --card: #ffffff;
    --border: #cbd5e1;
    --border-soft: #e2e8f0;
    --text: #0f172a;
    --muted: #475569;
    --accent: #2563eb;
    --accent-soft: #eff6ff;
    --ok: #15803d;
    --warn: #b45309;
    --crit: #b91c1c;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    margin: 0;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
  }}
  header.topbar {{
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
    color: #f8fafc;
    padding: 1rem 2rem;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 0.75rem;
  }}
  .brand h1 {{
    margin: 0;
    font-size: 1.25rem;
    font-weight: 700;
  }}
  .brand-sub {{
    font-size: 0.8rem;
    color: #94a3b8;
  }}
  .topbar-right {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.5rem;
  }}
  .meta-pills {{
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
    font-size: 0.78rem;
  }}
  .pill {{
    background: rgba(255,255,255,0.12);
    padding: 0.22rem 0.6rem;
    border-radius: 999px;
    white-space: nowrap;
  }}
  button.guide-toggle {{
    border: 1px solid rgba(255,255,255,0.28);
    background: rgba(37,99,235,0.35);
    color: #fff;
    padding: 0.3rem 0.75rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    cursor: pointer;
  }}
  button.guide-toggle:hover {{
    background: rgba(37,99,235,0.6);
  }}
  body.hide-guides .guide-box {{ display: none; }}
  nav.tabs {{
    background: #fff;
    border-bottom: 1px solid var(--border);
    padding: 0 2rem;
    display: flex;
    flex-wrap: wrap;
    gap: 0.25rem;
    position: sticky;
    top: 0;
    z-index: 20;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
  }}
  nav.tabs button.tab-btn {{
    border: none;
    background: transparent;
    padding: 0.65rem 0.95rem;
    text-align: left;
    color: var(--muted);
    cursor: pointer;
    border-bottom: 3px solid transparent;
    display: flex;
    flex-direction: column;
    gap: 0.1rem;
  }}
  nav.tabs button.tab-btn .tab-main {{
    font-size: 0.88rem;
    font-weight: 700;
  }}
  nav.tabs button.tab-btn .tab-sub {{
    font-size: 0.72rem;
    font-weight: 400;
    color: #64748b;
  }}
  nav.tabs button.tab-btn.active {{
    color: var(--accent);
    border-bottom-color: var(--accent);
    background: #f8fafc;
  }}
  nav.tabs button.tab-btn.active .tab-sub {{
    color: #3b82f6;
  }}
  main {{
    max-width: 1260px;
    margin: 1.4rem auto;
    padding: 0 1.4rem 3rem;
  }}
  .js-enabled .tab-panel {{ display: none; }}
  .js-enabled .tab-panel.active {{ display: block; }}
  .card {{
    background: var(--card);
    border: 1px solid var(--border);
    padding: 1.2rem 1.35rem;
    margin-bottom: 1.1rem;
    border-radius: 12px;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
    min-width: 0;
    overflow: hidden;
  }}
  .card h2 {{
    margin: 0 0 0.75rem;
    font-size: 1.12rem;
    color: var(--text);
  }}
  .card h3 {{
    margin: 1.15rem 0 0.5rem;
    font-size: 0.95rem;
    color: #1e293b;
  }}
  .muted {{ color: var(--muted); font-size: 0.86rem; }}
  .wrap {{ overflow-wrap: anywhere; word-break: break-word; }}
  code {{
    background: #f1f5f9;
    padding: 0.08rem 0.32rem;
    border-radius: 4px;
    font-size: 0.82em;
    overflow-wrap: anywhere;
    word-break: break-word;
  }}
  .raw-key {{ margin-top: 0.12rem; font-size: 0.76rem; color: #64748b; }}
  .tab-banner {{
    background: linear-gradient(135deg, #eff6ff 0%, #f8fafc 100%);
    border: 1px solid #bfdbfe;
    border-radius: 12px;
    padding: 1rem 1.25rem;
    margin-bottom: 1.1rem;
  }}
  .tab-banner h2 {{
    margin: 0 0 0.35rem;
    font-size: 1.08rem;
    color: #1e3a8a;
  }}
  .tab-banner p {{ margin: 0.25rem 0; font-size: 0.88rem; color: #1e293b; }}
  .guide-box {{
    background: #f8fafc;
    border: 1px solid var(--border-soft);
    border-left: 4px solid #3b82f6;
    border-radius: 8px;
    padding: 0.7rem 0.9rem;
    margin-bottom: 0.85rem;
    font-size: 0.84rem;
  }}
  .guide-title {{
    font-weight: 700;
    color: #1e3a8a;
    margin-bottom: 0.25rem;
  }}
  .guide-q, .guide-a, .guide-ex, .guide-tip {{
    margin: 0.18rem 0;
    color: #334155;
  }}
  .kpi-strip {{
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(215px, 1fr));
    gap: 0.75rem;
    margin-bottom: 1rem;
  }}
  .kpi {{
    border: 1px solid var(--border-soft);
    border-radius: 10px;
    padding: 0.75rem 0.9rem;
    background: #f8fafc;
    display: flex;
    flex-direction: column;
    gap: 0.25rem;
  }}
  .kpi-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.4rem;
  }}
  .kpi .kpi-label {{
    font-size: 0.76rem;
    font-weight: 700;
    color: #334155;
  }}
  .kpi .kpi-val {{
    font-size: 1.35rem;
    font-weight: 800;
    font-variant-numeric: tabular-nums;
    color: #0f172a;
  }}
  .kpi .kpi-ci {{
    font-size: 0.75rem;
    color: var(--muted);
  }}
  .kpi .kpi-hint {{
    font-size: 0.75rem;
    color: #64748b;
  }}
  .dir-pill {{
    display: inline-block;
    font-size: 0.68rem;
    font-weight: 700;
    padding: 0.08rem 0.42rem;
    border-radius: 999px;
    white-space: nowrap;
  }}
  .dir-higher {{ background: #dcfce7; color: #166534; }}
  .dir-lower {{ background: #e0f2fe; color: #075985; }}
  .dir-target {{ background: #fef3c7; color: #92400e; }}
  .dir-info {{ background: #e2e8f0; color: #334155; }}
  .callout-list {{ display: grid; gap: 0.6rem; }}
  .callout {{
    border: 1px solid var(--border-soft);
    border-left: 5px solid var(--accent);
    padding: 0.7rem 0.95rem;
    border-radius: 8px;
    background: #f8fafc;
  }}
  .callout.critical {{ border-left-color: var(--crit); background: #fef2f2; }}
  .callout.warning {{ border-left-color: var(--warn); background: #fffbeb; }}
  .callout.ok {{ border-left-color: var(--ok); background: #f0fdf4; }}
  .callout.info {{ border-left-color: var(--accent); background: #eff6ff; }}
  .badge {{
    display: inline-block;
    font-size: 0.69rem;
    font-weight: 700;
    padding: 0.12rem 0.48rem;
    border-radius: 4px;
    text-transform: uppercase;
    margin-right: 0.4rem;
    white-space: nowrap;
  }}
  .badge.critical {{ background: #fee2e2; color: var(--crit); }}
  .badge.warning {{ background: #fef3c7; color: var(--warn); }}
  .badge.ok {{ background: #dcfce7; color: var(--ok); }}
  .badge.info {{ background: #dbeafe; color: #1d4ed8; }}
  .badge.underpowered {{ background: #fee2e2; color: var(--crit); }}
  .table-wrap {{
    width: 100%;
    max-width: 100%;
    overflow-x: auto;
    border: 1px solid var(--border-soft);
    border-radius: 8px;
    margin-bottom: 0.75rem;
    background: #fff;
  }}
  table.metrics {{
    border-collapse: collapse;
    width: 100%;
    font-size: 0.86rem;
  }}
  table.metrics th, table.metrics td {{
    border-bottom: 1px solid var(--border-soft);
    padding: 0.55rem 0.75rem;
    text-align: left;
    vertical-align: top;
  }}
  table.metrics thead th {{
    font-weight: 700;
    color: #1e293b;
    background: #f8fafc;
    border-bottom: 2px solid var(--border);
    white-space: nowrap;
  }}
  table.metrics tbody tr:nth-child(even) {{ background: #fafcff; }}
  table.metrics tbody tr:last-child td {{ border-bottom: none; }}
  table.metrics th.num, table.metrics td.num {{
    text-align: right;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
  }}
  table.metrics th.bar-col, table.metrics td.bar-col {{
    width: 128px;
    vertical-align: middle;
  }}
  .bar-track {{
    width: 112px;
    background: #e2e8f0;
    height: 10px;
    border-radius: 999px;
    overflow: hidden;
  }}
  .bar-fill {{ height: 100%; border-radius: 999px; }}
  dl.kv-mini {{ margin: 0; display: grid; gap: 0.25rem; }}
  dl.kv-mini div {{ display: flex; gap: 0.4rem; flex-wrap: wrap; }}
  dl.kv-mini dt {{ font-weight: 600; color: #334155; }}
  dl.kv-mini dd {{ margin: 0; color: var(--muted); overflow-wrap: anywhere; }}
  .artifacts-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(300px, 1fr));
    gap: 1rem;
    align-items: start;
  }}
  .artifacts-grid figure {{
    margin: 0;
    border: 1px solid var(--border-soft);
    border-radius: 8px;
    padding: 0.6rem;
    background: #fff;
  }}
  .artifacts-grid img {{
    display: block;
    width: 100%;
    max-height: 320px;
    object-fit: contain;
    background: #f8fafc;
    border-radius: 6px;
  }}
  .artifacts-grid figcaption {{
    margin-top: 0.45rem;
    font-size: 0.8rem;
    font-weight: 600;
    color: var(--muted);
    word-break: break-word;
  }}
  .filter-bar {{
    display: flex;
    gap: 0.5rem;
    align-items: center;
    margin: 0.6rem 0 0.8rem;
  }}
  .filter-bar input {{
    padding: 0.48rem 0.75rem;
    border: 1px solid var(--border);
    border-radius: 8px;
    width: min(500px, 100%);
    font-size: 0.88rem;
  }}
  .failure-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(260px, 1fr));
    gap: 0.9rem;
  }}
  .failure-grid.has-paired {{
    grid-template-columns: repeat(auto-fill, minmax(420px, 1fr));
  }}
  .failure-card {{
    border: 1px solid var(--border-soft);
    border-radius: 8px;
    overflow: hidden;
    background: #fff;
  }}
  .failure-card img {{
    display: block;
    width: 100%;
    height: 220px;
    object-fit: contain;
    background: #0f172a;
  }}
  .fc-pair {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 2px;
    background: #0f172a;
  }}
  .fc-pane {{
    display: flex;
    flex-direction: column;
    background: #0f172a;
  }}
  .fc-pane-label {{
    font-size: 0.72rem;
    font-weight: 600;
    color: #e2e8f0;
    background: #1e293b;
    padding: 0.22rem 0.5rem;
    letter-spacing: 0.01em;
  }}
  .failure-card .fc-body {{ padding: 0.6rem 0.75rem; font-size: 0.82rem; }}
</style>
</head>
<body>
<header class='topbar'>
  <div class='brand'>
    <h1>vision-trust Evidence Pack</h1>
    <div class='brand-sub'>
      Plain-English Trust &amp; Robustness Audit for Computer Vision
    </div>
  </div>
  <div class='topbar-right'>
    <div class='meta-pills'>
      <span class='pill'>Task: {html.escape(str(manifest.task))}</span>
      <span class='pill'>Model: {html.escape(manifest.model_name)}</span>
      <span class='pill'>Run: {html.escape(manifest.run_id)}</span>
      <span class='pill'>Seed: {html.escape(str(manifest.seed))}</span>
    </div>
    <button type='button' id='toggle-guides'
      class='guide-toggle'>Beginner Guides: ON</button>
  </div>
</header>
<nav class='tabs' role='tablist'>
  <button type='button' class='tab-btn active' data-tab-target='overview'>
    <span class='tab-main'>Overview</span>
    <span class='tab-sub'>Health Check &amp; Alerts</span>
  </button>
  <button type='button' class='tab-btn' data-tab-target='slices'>
    <span class='tab-main'>Slices &amp; Failures</span>
    <span class='tab-sub'>Where Does It Fail?</span>
  </button>
  <button type='button' class='tab-btn' data-tab-target='cal_ood'>
    <span class='tab-main'>Calibration &amp; OOD</span>
    <span class='tab-sub'>Confidence &amp; Abstention</span>
  </button>
  <button type='button' class='tab-btn' data-tab-target='robustness'>
    <span class='tab-main'>Robustness</span>
    <span class='tab-sub'>Stress Tests</span>
  </button>
  <button type='button' class='tab-btn' data-tab-target='explain'>
    <span class='tab-main'>Explainability</span>
    <span class='tab-sub'>Why Did It Predict This?</span>
  </button>
  <button type='button' class='tab-btn' data-tab-target='provenance'>
    <span class='tab-main'>Provenance &amp; Guide</span>
    <span class='tab-sub'>Recipe &amp; Dictionary</span>
  </button>
</nav>
<main>
  <section class='tab-panel active' data-tab='overview'>{overview_cards}</section>
  <section class='tab-panel' data-tab='slices'>{slices_cards}</section>
  <section class='tab-panel' data-tab='cal_ood'>{cal_ood_cards}</section>
  <section class='tab-panel' data-tab='robustness'>{rob_cards}</section>
  <section class='tab-panel' data-tab='explain'>{explain_cards}</section>
  <section class='tab-panel' data-tab='provenance'>{provenance_cards}</section>
</main>
<script>
(function() {{
  document.documentElement.classList.add('js-enabled');
  var buttons = document.querySelectorAll('.tab-btn');
  var panels = document.querySelectorAll('.tab-panel');
  function activateTab(target) {{
    var matched = false;
    panels.forEach(function(p) {{
      var hit = p.getAttribute('data-tab') === target;
      p.classList.toggle('active', hit);
      if (hit) matched = true;
    }});
    if (!matched && panels.length) {{
      panels[0].classList.add('active');
      target = panels[0].getAttribute('data-tab');
    }}
    buttons.forEach(function(b) {{
      b.classList.toggle('active', b.getAttribute('data-tab-target') === target);
    }});
  }}
  var params = new URLSearchParams(window.location.search);
  var requested = params.get('tab');
  if (requested) {{ activateTab(requested); }}
  buttons.forEach(function(btn) {{
    btn.addEventListener('click', function() {{
      activateTab(btn.getAttribute('data-tab-target'));
    }});
  }});
  var guideBtn = document.getElementById('toggle-guides');
  if (guideBtn) {{
    guideBtn.addEventListener('click', function() {{
      var hidden = document.body.classList.toggle('hide-guides');
      guideBtn.textContent = hidden ? 'Beginner Guides: OFF' : 'Beginner Guides: ON';
    }});
  }}
  var filterInput = document.getElementById('failure-filter');
  if (filterInput) {{
    filterInput.addEventListener('input', function() {{
      var q = filterInput.value.toLowerCase().trim();
      document.querySelectorAll('.failure-card').forEach(function(card) {{
        var hay = (card.getAttribute('data-search') || '').toLowerCase();
        card.style.display = !q || hay.indexOf(q) !== -1 ? '' : 'none';
      }});
    }});
  }}
  var glossaryInput = document.getElementById('glossary-filter');
  if (glossaryInput) {{
    glossaryInput.addEventListener('input', function() {{
      var q = glossaryInput.value.toLowerCase().trim();
      document.querySelectorAll('.glossary-row').forEach(function(row) {{
        var hay = (row.getAttribute('data-term') || '').toLowerCase();
        row.style.display = !q || hay.indexOf(q) !== -1 ? '' : 'none';
      }});
    }});
  }}
}})();
</script>
</body>
</html>"""


def _pretty_title(name: str) -> str:
    return format_title(name)


def _wrap_table(table_html: str) -> str:
    return f"<div class='table-wrap'>{table_html}</div>"


def _tab_banner(tab_key: str) -> str:
    info = TAB_GUIDES.get(tab_key)
    if not info:
        return ""
    return (
        "<div class='tab-banner'>"
        f"<h2>{html.escape(info['title'])}</h2>"
        f"<p><b>Question answered:</b> {html.escape(info['question'])}</p>"
        f"<p class='guide-box' style='margin:0.5rem 0 0'>"
        f"<b>Everyday analogy:</b> {html.escape(info['analogy'])} "
        f"<br><b>What to look for:</b> {html.escape(info['what_to_look_for'])}</p>"
        "</div>"
    )


def _render_provenance_and_glossary(
    manifest: RunManifest,
    protocol: EvaluationProtocol | None,
    summary_data: dict[str, Any],
    sections: dict[str, Any],
    rendered_sections: dict[str, str],
) -> str:
    provenance = {
        "run_id": manifest.run_id,
        "created_at": manifest.created_at,
        "task": str(manifest.task),
        "model": manifest.model_name,
        "adapter": manifest.adapter,
        "framework": manifest.framework,
        "device": manifest.device,
        "dataset": manifest.dataset_name,
        "size": manifest.size,
        "config_hash": manifest.config_hash,
        "model_fingerprint": manifest.model_fingerprint,
        "seed": manifest.seed,
    }
    prov_rows = "".join(
        f"<tr><td><b>{html.escape(_pretty_title(k))}</b></td>"
        f"<td class='wrap'><code>{html.escape(str(v))}</code></td></tr>"
        for k, v in provenance.items()
    )
    prov_table = _wrap_table(
        "<table class='metrics'>"
        "<colgroup><col style='width:28%'><col style='width:72%'></colgroup>"
        "<thead><tr><th>Field</th><th>Recorded Value</th></tr></thead>"
        f"<tbody>{prov_rows}</tbody></table>"
    )

    proto_blocks: list[str] = []
    if protocol is not None:
        proto = protocol.to_dict()
        id_ds = proto.get("id_dataset")
        if isinstance(id_ds, dict):
            proto_blocks.append(
                "<h3>In-Distribution Dataset Split</h3>" + _flat_kv_table(id_ds)
            )
        ood_ds = proto.get("ood_dataset")
        if isinstance(ood_ds, dict):
            proto_blocks.append(
                "<h3>Out-of-Distribution Dataset Split</h3>" + _flat_kv_table(ood_ds)
            )
        for label, key in (
            ("Calibration Fit Split", "calibration_fit"),
            ("Calibration Evaluation Split", "calibration_eval"),
        ):
            sub = proto.get(key)
            if isinstance(sub, dict) and sub:
                proto_blocks.append(f"<h3>{label}</h3>" + _flat_kv_table(sub))
        if "seed" in proto:
            seed_esc = html.escape(str(proto["seed"]))
            proto_blocks.append(
                f"<p class='muted'>Deterministic run seed: <code>{seed_esc}</code></p>"
            )

    known = {
        "detection",
        "instance_segmentation",
        "segmentation",
        "slices",
        "calibration",
        "ood",
        "abstention",
        "robustness",
        "geometric",
        "adversarial",
        "attribution",
        "attribution_faithfulness",
        "attribution_sanity",
    }
    other_cards = "".join(rendered_sections[k] for k in sections if k not in known)

    # Searchable plain-English metric dictionary
    active_keys = collect_known_keys(summary_data, sections)
    g_rows: list[str] = []
    for k, info in ordered_glossary_entries(active_keys):
        in_run = "<span class='badge ok'>In this run</span>" if k in active_keys else ""
        dir_pill = format_direction_pill(info["direction"])
        search_txt = f"{k} {info['label']} {info['plain']}"
        g_rows.append(
            f"<tr class='glossary-row' data-term='{html.escape(search_txt)}'>"
            f"<td><b>{html.escape(info['label'])}</b> {in_run}"
            f"<div class='raw-key'><code>{html.escape(k)}</code></div></td>"
            f"<td>{dir_pill}</td>"
            f"<td class='wrap'>{html.escape(info['plain'])}</td>"
            "</tr>"
        )
    glossary_card = (
        "<div class='card'><h2>Plain-English Metric &amp; Parameter Dictionary</h2>"
        "<p class='muted'>First time reading trust metrics? Every term used across "
        "these tabs is translated below using everyday analogies and concrete "
        "intuition.</p>"
        "<div class='filter-bar'>"
        "<input id='glossary-filter' type='search' "
        "placeholder='Search terms (e.g. ECE, conformal, TIDE, AUROC, boundary)...'>"
        "</div>"
        + _wrap_table(
            "<table class='metrics'>"
            "<colgroup><col style='width:28%'><col style='width:12%'>"
            "<col style='width:60%'></colgroup>"
            "<thead><tr><th>Term</th><th>Goal</th>"
            "<th>Plain-English Meaning &amp; Analogy</th></tr></thead>"
            f"<tbody>{''.join(g_rows)}</tbody></table>"
        )
        + "</div>"
    )

    return (
        _tab_banner("provenance")
        + "<div class='card'><h2>Provenance</h2>"
        + render_guide_box("Why Provenance Matters", SECTION_GUIDES["provenance"])
        + prov_table
        + "".join(proto_blocks)
        + "</div>"
        + other_cards
        + glossary_card
    )


def _flat_kv_table(mapping: dict[str, Any]) -> str:
    rows = "".join(
        f"<tr><td><b>{html.escape(_pretty_title(str(k)))}</b></td>"
        f"<td class='wrap'><code>{html.escape(_fmt_value(v))}</code></td></tr>"
        for k, v in mapping.items()
    )
    return _wrap_table(
        "<table class='metrics'>"
        "<colgroup><col style='width:28%'><col style='width:72%'></colgroup>"
        f"<tbody>{rows}</tbody></table>"
    )


def generate_risk_callouts(
    summary_data: dict[str, Any], sections: dict[str, Any]
) -> list[dict[str, str]]:
    """Derive automated plain-language trust risk callouts from report sections."""
    callouts: list[dict[str, str]] = []

    # 1. Calibration & conformal coverage
    cal = sections.get("calibration")
    if isinstance(cal, dict):
        ece_val = None
        ece_label = "ECE"
        for key, lbl in (
            ("ece", "ECE"),
            ("d_ece", "D-ECE"),
            ("pixel_ece", "Pixel ECE"),
        ):
            if isinstance(cal.get(key), (int, float)):
                ece_val = float(cal[key])
                ece_label = lbl
                break
        if ece_val is None:
            for key, lbl in (
                ("ece", "ECE"),
                ("d_ece", "D-ECE"),
                ("pixel_ece", "Pixel ECE"),
            ):
                if isinstance(summary_data.get(key), (int, float)):
                    ece_val = float(summary_data[key])
                    ece_label = lbl
                    break
        if ece_val is not None:
            if ece_val > 0.15:
                callouts.append(
                    {
                        "severity": "critical",
                        "pillar": "Calibration",
                        "title": f"Severe miscalibration ({ece_label} = {ece_val:.3f})",
                        "detail": (
                            "Model confidence scores deviate from accuracy by >15%. "
                            "Apply temperature or Platt scaling before thresholding."
                        ),
                    }
                )
            elif ece_val > 0.08:
                callouts.append(
                    {
                        "severity": "warning",
                        "pillar": "Calibration",
                        "title": f"Moderate miscalibration ({ece_label}={ece_val:.3f})",
                        "detail": (
                            "Confidence scores differ from empirical accuracy by >8%. "
                            "Inspect the Reliability Diagram under Calibration & OOD."
                        ),
                    }
                )
        for method_key, after_key, before_key in (
            ("temperature_scaling", "after_ece", "before_ece"),
            ("temperature_scaling", "after_d_ece", "before_d_ece"),
            ("temperature_scaling", "after_pixel_ece", "before_pixel_ece"),
            ("isotonic", "after_ece", "before_ece"),
        ):
            sub = cal.get(method_key)
            if (
                isinstance(sub, dict)
                and isinstance(sub.get(after_key), (int, float))
                and isinstance(sub.get(before_key), (int, float))
            ):
                b_val = float(sub[before_key])
                a_val = float(sub[after_key])
                if b_val > 0 and a_val < b_val * 0.8:
                    pretty = _pretty_title(method_key)
                    callouts.append(
                        {
                            "severity": "info",
                            "pillar": "Calibration",
                            "title": f"{pretty} improved calibration",
                            "detail": (
                                f"Post-hoc scaling reduced ECE from {b_val:.3f} "
                                f"to {a_val:.3f}."
                            ),
                        }
                    )
        conformal = cal.get("conformal")
        if isinstance(conformal, dict):
            emp = conformal.get("empirical_coverage")
            tgt = conformal.get("target_coverage")
            if isinstance(emp, (int, float)) and isinstance(tgt, (int, float)):
                if float(emp) < float(tgt) - 0.05:
                    callouts.append(
                        {
                            "severity": "warning",
                            "pillar": "Conformal",
                            "title": (
                                f"Conformal under-coverage ({emp:.3f} < {tgt:.3f})"
                            ),
                            "detail": (
                                "True labels fell outside conformal sets too often; "
                                "increase calibration split size."
                            ),
                        }
                    )

    # 2. OOD separation / false-positive rate
    ood = sections.get("ood")
    if isinstance(ood, dict):
        for m_name, stats in ood.items():
            if not isinstance(stats, dict) or stats.get("skipped"):
                continue
            if (
                isinstance(stats.get("auroc"), (int, float))
                and float(stats["auroc"]) < 0.70
            ):
                auroc_v = float(stats["auroc"])
                callouts.append(
                    {
                        "severity": "warning",
                        "pillar": "OOD",
                        "title": f"Weak OOD separation for {m_name} ({auroc_v:.3f})",
                        "detail": (
                            "Like a distracted bouncer: normal and unfamiliar "
                            "images look too similar (<0.70 AUROC)."
                        ),
                    }
                )
            elif (
                isinstance(stats.get("fpr_at_95_tpr"), (int, float))
                and float(stats["fpr_at_95_tpr"]) > 0.50
            ):
                fpr_v = float(stats["fpr_at_95_tpr"])
                callouts.append(
                    {
                        "severity": "warning",
                        "pillar": "OOD",
                        "title": f"High FPR@95TPR for {m_name} ({fpr_v:.3f})",
                        "detail": (
                            "Over 50% of unfamiliar OOD inputs slip through at "
                            "95% normal recall."
                        ),
                    }
                )
            if (
                isinstance(stats.get("ood_fp_per_image"), (int, float))
                and float(stats["ood_fp_per_image"]) > 1.0
            ):
                fp_rate = float(stats["ood_fp_per_image"])
                callouts.append(
                    {
                        "severity": "warning",
                        "pillar": "OOD",
                        "title": (
                            f"Frequent OOD hallucinations ({fp_rate:.2f} FP/image)"
                        ),
                        "detail": (
                            "Detector draws >1 confident false box on images with "
                            "no real target objects."
                        ),
                    }
                )

    # 3. Robustness under corruption
    rob = sections.get("robustness")
    if isinstance(rob, dict) and isinstance(rob.get("relative_drop"), (int, float)):
        drop = float(rob["relative_drop"])
        if drop > 0.20:
            callouts.append(
                {
                    "severity": "critical",
                    "pillar": "Robustness",
                    "title": f"Severe corruption degradation (drop = {drop:.3f})",
                    "detail": (
                        "Performance fell by >0.20 once noise/blur was added; "
                        "consider data augmentation."
                    ),
                }
            )
        elif drop > 0.10:
            callouts.append(
                {
                    "severity": "warning",
                    "pillar": "Robustness",
                    "title": f"Noticeable corruption sensitivity (drop = {drop:.3f})",
                    "detail": (
                        "Performance declined under stress; review Robustness curves."
                    ),
                }
            )

    # 4. Attribution sanity & faithfulness
    sanity = sections.get("attribution_sanity")
    if isinstance(sanity, dict):
        for check_name, outcome in sanity.items():
            if isinstance(outcome, dict) and outcome.get("passed") is False:
                callouts.append(
                    {
                        "severity": "critical",
                        "pillar": "Explainability",
                        "title": f"Attribution sanity check FAILED ({check_name})",
                        "detail": (
                            "Heatmap stayed similar after scrambling weights — it "
                            "may reflect edges rather than learned logic."
                        ),
                    }
                )

    faith = sections.get("attribution_faithfulness")
    if isinstance(faith, dict):
        for m_name, stats in faith.items():
            if not isinstance(stats, dict):
                continue
            d_auc = stats.get("deletion_auc")
            i_auc = stats.get("insertion_auc")
            if (
                isinstance(d_auc, (int, float))
                and isinstance(i_auc, (int, float))
                and float(d_auc) > float(i_auc)
            ):
                callouts.append(
                    {
                        "severity": "warning",
                        "pillar": "Explainability",
                        "title": f"Attribution faithfulness inverted for {m_name}",
                        "detail": (
                            f"Deletion AUC ({float(d_auc):.3f}) > Insertion AUC "
                            f"({float(i_auc):.3f}); clues do not drive confidence."
                        ),
                    }
                )

    attr = sections.get("attribution")
    if isinstance(attr, dict) and isinstance(attr.get("faithfulness"), dict):
        pg = attr["faithfulness"].get("pointing_game_accuracy")
        if isinstance(pg, (int, float)) and float(pg) < 0.30:
            callouts.append(
                {
                    "severity": "warning",
                    "pillar": "Explainability",
                    "title": f"Low region localization ({float(pg):.1%} pointing hit)",
                    "detail": (
                        "Peak attribution fell outside the target object most often."
                    ),
                }
            )

    # 5. Slice findings across all 3 tasks
    slices = sections.get("slices")
    if isinstance(slices, dict):
        hl = slices.get("highlights") or {}
        if isinstance(hl.get("high_confidence_error_rate"), (int, float)):
            hc_rate = float(hl["high_confidence_error_rate"])
            if hc_rate > 0.15:
                callouts.append(
                    {
                        "severity": "critical",
                        "pillar": "Slices",
                        "title": f"High silent-failure rate ({hc_rate:.1%} errors)",
                        "detail": (
                            "Over 15% of samples failed at >= 80% confidence; "
                            "inspect Failure Gallery."
                        ),
                    }
                )
            elif hc_rate > 0.05:
                callouts.append(
                    {
                        "severity": "warning",
                        "pillar": "Slices",
                        "title": f"Elevated confident errors ({hc_rate:.1%})",
                        "detail": (
                            "Model repeatedly errs at confidence >= 0.80; review "
                            "Slices & Failures."
                        ),
                    }
                )
        worst_c = hl.get("worst_class")
        best_c = hl.get("best_class")
        if (
            isinstance(worst_c, dict)
            and isinstance(best_c, dict)
            and isinstance(worst_c.get("accuracy"), (int, float))
            and isinstance(best_c.get("accuracy"), (int, float))
            and float(best_c["accuracy"]) - float(worst_c["accuracy"]) > 0.20
        ):
            callouts.append(
                {
                    "severity": "warning",
                    "pillar": "Slices",
                    "title": (
                        f"Class accuracy disparity: {worst_c['name']} "
                        f"({float(worst_c['accuracy']):.1%}) vs {best_c['name']} "
                        f"({float(best_c['accuracy']):.1%})"
                    ),
                    "detail": (
                        "Weakest class trails strongest by >20 percentage points."
                    ),
                }
            )

        buckets = slices.get("size_buckets") or {}
        small_b = buckets.get("small")
        large_b = buckets.get("large")
        if (
            isinstance(small_b, dict)
            and isinstance(large_b, dict)
            and small_b.get("n_gt", 0) >= 5
            and large_b.get("n_gt", 0) >= 5
            and float(large_b.get("ap50", 0.0)) - float(small_b.get("ap50", 0.0)) > 0.20
        ):
            callouts.append(
                {
                    "severity": "warning",
                    "pillar": "Slices",
                    "title": (
                        f"Small-object lag (AP50 {float(small_b['ap50']):.3f} vs "
                        f"{float(large_b['ap50']):.3f})"
                    ),
                    "detail": ("Detector misses small (<32x32 px) objects more often."),
                }
            )

        tax = slices.get("error_taxonomy") or {}
        if isinstance(tax, dict) and tax.get("total_errors", 0) > 0:
            dom = str(tax.get("dominant_error", "none"))
            frac = float((tax.get("error_fractions") or {}).get(dom, 0.0))
            if dom != "none":
                meaning = describe_metric(dom)["plain"]
                callouts.append(
                    {
                        "severity": "warning" if frac >= 0.5 else "info",
                        "pillar": "Slices",
                        "title": f"Dominant TIDE error: {dom} ({frac:.0%} of errors)",
                        "detail": meaning,
                    }
                )

        bvi = slices.get("boundary_vs_interior") or {}
        if isinstance(bvi, dict) and isinstance(
            bvi.get("boundary_interior_gap"), (int, float)
        ):
            gap = float(bvi["boundary_interior_gap"])
            if gap > 0.15:
                b_v = float(bvi.get("boundary_miou", 0.0))
                i_v = float(bvi.get("interior_miou", 0.0))
                callouts.append(
                    {
                        "severity": "warning",
                        "pillar": "Slices",
                        "title": f"Boundary segmentation drop ({gap:.3f} mIoU gap)",
                        "detail": (
                            f"Edge mIoU ({b_v:.3f}) lags interior ({i_v:.3f}); "
                            "object centers are solid, outlines need refinement."
                        ),
                    }
                )

        empty_t = slices.get("empty_targets") or {}
        if isinstance(empty_t, dict) and int(empty_t.get("n_empty_images", 0)) > 0:
            fp_rate = float(empty_t.get("empty_fp_rate", 0.0))
            n_empty = int(empty_t.get("n_empty_images", 0))
            n_fp_imgs = int(empty_t.get("n_images_with_fp", 0))
            if fp_rate >= 0.25:
                callouts.append(
                    {
                        "severity": "warning",
                        "pillar": "Slices",
                        "title": (
                            f"Empty-target false positives "
                            f"({n_fp_imgs}/{n_empty} empty images, {fp_rate:.0%})"
                        ),
                        "detail": (
                            "Model predicts spurious boxes or foreground masks on "
                            "background-only images; raise score threshold or add "
                            "hard-negative training examples."
                        ),
                    }
                )

    # 6. Underpowered metrics notice
    estimates = summary_data.get("estimates") or {}
    if isinstance(estimates, dict):
        underpowered_names = [
            name
            for name, est in estimates.items()
            if isinstance(est, dict) and est.get("underpowered")
        ]
        if underpowered_names:
            callouts.append(
                {
                    "severity": "info",
                    "pillar": "Sample Size",
                    "title": "Underpowered sample size (n < 30)",
                    "detail": (
                        "Small test count gives wide confidence bands on: "
                        + ", ".join(sorted(underpowered_names))
                        + ". Add >= 30 images before gating strictly."
                    ),
                }
            )

    if not any(c["severity"] in {"critical", "warning"} for c in callouts):
        callouts.append(
            {
                "severity": "ok",
                "pillar": "Overall",
                "title": "No critical or warning trust risks detected",
                "detail": (
                    "No calibration, OOD, robustness, slice, or sanity alerts fired."
                ),
            }
        )
    return callouts


def _render_callouts_card(callouts: list[dict[str, str]]) -> str:
    items: list[str] = []
    for c in callouts:
        sev = html.escape(c.get("severity", "info"))
        pillar = html.escape(c.get("pillar", ""))
        title = html.escape(c.get("title", ""))
        detail = html.escape(c.get("detail", ""))
        items.append(
            f"<div class='callout {sev}'>"
            f"<span class='badge {sev}'>{sev}</span>"
            f"<b>{pillar}: {title}</b>"
            f"<div class='muted'>{detail}</div></div>"
        )
    return (
        "<div class='card'><h2>Automated Risk Callouts</h2>"
        "<p class='muted'>Automatic plain-English triage flags critical issues (red), "
        "warnings (amber), and sample-size caveats (blue) right up front.</p>"
        f"<div class='callout-list'>{''.join(items)}</div></div>"
    )


def _render_kpi_strip(summary_data: dict[str, Any]) -> str:
    estimates = summary_data.get("estimates") or {}
    cards: list[str] = []
    shown = 0
    for key, value in summary_data.items():
        if key == "estimates" or isinstance(value, (dict, list)):
            continue
        if shown >= 8:
            break
        info = describe_metric(str(key))
        dir_pill = format_direction_pill(info["direction"])
        est = estimates.get(key) if isinstance(estimates, dict) else None
        ci_txt = ""
        if isinstance(est, dict) and est.get("ci_low") is not None:
            ci_txt = (
                f"95% CI [{float(est['ci_low']):.3f}, {float(est['ci_high']):.3f}] "
                f"(n={est.get('n', '?')})"
            )
        hint = info["plain"]
        if len(hint) > 135:
            truncated = hint[:132].rsplit(" ", 1)[0]
            if truncated.count("(") > truncated.count(")"):
                truncated = truncated.rsplit("(", 1)[0]
            hint = (truncated if truncated else hint[:132]).rstrip(" ,;:(-") + "..."
        lbl_esc = html.escape(info["label"])
        cards.append(
            "<div class='kpi'>"
            f"<div class='kpi-head'><span class='kpi-label'>{lbl_esc}</span>"
            f"{dir_pill}</div>"
            f"<div class='kpi-val'>{html.escape(_fmt_value(value))}</div>"
            f"<div class='kpi-ci'>{html.escape(ci_txt)}</div>"
            f"<div class='kpi-hint'>{html.escape(hint)}</div>"
            "</div>"
        )
        shown += 1
    if not cards:
        return ""
    return f"<div class='kpi-strip'>{''.join(cards)}</div>"


def _format_estimate_badge(estimate: Any) -> str:
    if not isinstance(estimate, dict) or estimate.get("ci_low") is None:
        return ""
    text = (
        f"[{float(estimate['ci_low']):.3f}, {float(estimate['ci_high']):.3f}] "
        f"(n={estimate.get('n', '?')}, {estimate.get('method', '?')})"
    )
    badge = html.escape(text)
    if estimate.get("underpowered"):
        badge += " <span class='badge underpowered'>underpowered</span>"
    return badge


def _resolve_image_src(
    path_text: str,
    artifact_root: Path,
    html_dir: Path,
    *,
    embed_images: bool,
) -> str | None:
    path = Path(path_text)
    if not path.is_absolute():
        path = artifact_root / path
    if not path.exists():
        return None
    ext = path.suffix.lower()
    if ext not in {".png", ".jpg", ".jpeg", ".svg"}:
        return None
    if embed_images:
        mime = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".svg": "image/svg+xml",
        }[ext]
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        return f"data:{mime};base64,{encoded}"
    return _relative_path(path, html_dir)


def _fmt_value(value: Any) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _inline_bar(value: float, colour: str = "#2563eb") -> str:
    width = max(0.0, min(1.0, value)) * 100.0
    return (
        "<div class='bar-track'>"
        f"<div class='bar-fill' style='width:{width:.1f}%;background:{colour}'></div>"
        "</div>"
    )


def _kv_meaning_rows(items: list[tuple[str, Any]]) -> str:
    rows = []
    for k, v in items:
        info = describe_metric(str(k))
        dir_pill = format_direction_pill(info["direction"])
        rows.append(
            "<tr>"
            f"<td><b>{html.escape(info['label'])}</b> {dir_pill}"
            f"<div class='raw-key'><code>{html.escape(str(k))}</code></div></td>"
            f"<td class='num'>{html.escape(_fmt_value(v))}</td>"
            f"<td class='wrap muted'>{html.escape(info['plain'])}</td>"
            "</tr>"
        )
    return "".join(rows)


def _kv_meaning_table(items: list[tuple[str, Any]]) -> str:
    return _wrap_table(
        "<table class='metrics'>"
        "<colgroup><col style='width:28%'><col style='width:14%'>"
        "<col style='width:58%'></colgroup>"
        "<thead><tr><th>Metric / Parameter</th><th class='num'>Value</th>"
        "<th>How To Interpret</th></tr></thead>"
        f"<tbody>{_kv_meaning_rows(items)}</tbody></table>"
    )


_ATTR_METHOD_PRIORITY: tuple[str, ...] = (
    "grad_cam",
    "grad_cam_pp",
    "box_grad_cam",
    "mask_grad_cam",
    "mask_guided_grad_cam",
    "d_rise",
    "score_cam",
    "integrated_gradients",
    "token_grad_cam",
    "attention_rollout",
    "saliency",
    "guided_backprop",
    "box_occlusion",
    "mask_occlusion",
    "occlusion",
    "batched_occlusion",
)


def _match_sample_attribution(
    sample_id: str,
    artifacts: dict[str, str] | None,
    task: str,
) -> tuple[str, str] | None:
    """Find the best attribution overlay artifact matching `sample_id`."""
    if not sample_id or not artifacts:
        return None
    prefixes = {
        "classification": ("attribution_",),
        "detection": ("box_attribution_",),
        "segmentation": ("mask_attribution_",),
    }.get(task, ("attribution_", "box_attribution_", "mask_attribution_"))

    matches: list[tuple[int, str, str]] = []
    for key, path_text in artifacts.items():
        prefix = next((p for p in prefixes if key.startswith(p)), None)
        if prefix is None:
            continue
        rest = key[len(prefix) :]
        method_name: str | None = None
        if rest.endswith(f"_{sample_id}"):
            method_name = rest[: -(len(sample_id) + 1)]
        elif f"_{sample_id}_" in rest:
            method_name = rest.split(f"_{sample_id}_", 1)[0]
        if not method_name:
            continue
        try:
            rank = _ATTR_METHOD_PRIORITY.index(method_name)
        except ValueError:
            rank = len(_ATTR_METHOD_PRIORITY)
        matches.append((rank, method_name, path_text))
    if not matches:
        return None
    matches.sort(key=lambda item: (item[0], item[1]))
    _, best_method, best_path = matches[0]
    return best_method, best_path


def _render_slices_section(
    value: dict[str, Any],
    artifact_root: Path,
    html_dir: Path,
    *,
    embed_images: bool,
    artifacts: dict[str, str] | None = None,
) -> str:
    blocks: list[str] = []
    task = str(value.get("task", ""))

    # 1. Classification per-class + confusion pairs
    if task == "classification" and isinstance(value.get("per_class"), dict):
        per_class = value["per_class"]
        if per_class:
            blocks.append(
                "<h3>Per-Class Breakdown (worst first)</h3>"
                + render_guide_box(
                    "Understanding Per-Class Slices",
                    SECTION_GUIDES["slices_classification"],
                )
            )
            rows = []
            for cname, stats in sorted(
                per_class.items(), key=lambda item: float(item[1].get("accuracy", 0.0))
            ):
                acc = float(stats.get("accuracy", 0.0))
                est = stats.get("accuracy_estimate")
                ci_cell = _format_estimate_badge(est) or "<span class='muted'>—</span>"
                colour = "#c44e52" if acc < 0.5 else "#2563eb"
                rows.append(
                    f"<tr><td><b>{html.escape(str(cname))}</b></td>"
                    f"<td class='num'>{int(stats.get('n', 0))}</td>"
                    f"<td class='num'>{acc:.3f}</td>"
                    f"<td>{ci_cell}</td>"
                    f"<td class='num'>{_fmt_value(stats.get('ece', 0.0))}</td>"
                    f"<td class='bar-col'>{_inline_bar(acc, colour)}</td></tr>"
                )
            blocks.append(
                _wrap_table(
                    "<table class='metrics'><thead><tr><th>Class</th>"
                    "<th class='num'>Samples</th><th class='num'>Accuracy ↑</th>"
                    "<th>95% CI</th><th class='num'>ECE ↓</th>"
                    "<th class='bar-col'>Score Bar</th></tr></thead>"
                    f"<tbody>{''.join(rows)}</tbody></table>"
                )
            )
        pairs = value.get("confusion_pairs") or []
        if pairs:
            p_rows = "".join(
                f"<tr><td><b>{html.escape(str(p.get('true_class', '')))}</b></td>"
                f"<td>{html.escape(str(p.get('pred_class', '')))}</td>"
                f"<td class='num'>{int(p.get('count', 0))}</td>"
                f"<td class='num'>{float(p.get('rate', 0.0)):.1%}</td></tr>"
                for p in pairs
            )
            blocks.append(
                "<h3>Top Confusion Pairs (Most Frequent Look-Alikes)</h3>"
                + _wrap_table(
                    "<table class='metrics'><thead><tr><th>True Class</th>"
                    "<th>Predicted As</th><th class='num'>Mistakes</th>"
                    "<th class='num'>Share of True Class</th></tr></thead>"
                    f"<tbody>{p_rows}</tbody></table>"
                )
            )

    # 2. Detection size buckets & TIDE error taxonomy
    if task == "detection":
        buckets = value.get("size_buckets") or {}
        area_labels = {
            "small": "< 1,024 px² (<32×32)",
            "medium": "1,024–9,216 px²",
            "large": ">= 9,216 px² (>=96×96)",
        }
        if isinstance(buckets, dict) and buckets:
            b_rows = []
            for b_name in ("small", "medium", "large"):
                if b_name not in buckets:
                    continue
                b = buckets[b_name]
                badge = (
                    " <span class='badge underpowered'>underpowered</span>"
                    if b.get("underpowered")
                    else ""
                )
                b_rows.append(
                    f"<tr><td><b>{html.escape(b_name.title())}</b>{badge}</td>"
                    f"<td class='muted'>{html.escape(area_labels[b_name])}</td>"
                    f"<td class='num'>{int(b.get('n_gt', 0))}</td>"
                    f"<td class='num'>{int(b.get('tp', 0))}</td>"
                    f"<td class='num'>{int(b.get('fp', 0))}</td>"
                    f"<td class='num'>{int(b.get('fn', 0))}</td>"
                    f"<td class='num'>{float(b.get('precision', 0.0)):.3f}</td>"
                    f"<td class='num'>{float(b.get('recall', 0.0)):.3f}</td>"
                    f"<td class='num'>{float(b.get('ap50', 0.0)):.3f}</td></tr>"
                )
            blocks.append(
                "<h3>COCO Object Size Buckets</h3>"
                + render_guide_box(
                    "Understanding Size Buckets",
                    SECTION_GUIDES["slices_detection_buckets"],
                )
                + _wrap_table(
                    "<table class='metrics'><thead><tr><th>Bucket</th>"
                    "<th>Pixel Area</th><th class='num'>GT</th>"
                    "<th class='num'>TP</th><th class='num'>FP</th>"
                    "<th class='num'>FN</th><th class='num'>Precision ↑</th>"
                    "<th class='num'>Recall ↑</th><th class='num'>AP50 ↑</th>"
                    "</tr></thead>"
                    f"<tbody>{''.join(b_rows)}</tbody></table>"
                )
            )
        tax = value.get("error_taxonomy") or {}
        counts = tax.get("counts") or {}
        fracs = tax.get("error_fractions") or {}
        if isinstance(counts, dict) and counts:
            t_rows = []
            for key in ("correct", "cls", "loc", "both", "dupe", "bkg", "miss"):
                cnt = int(counts.get(key, 0))
                info = describe_metric(key)
                frac = float(fracs.get(key, 0.0)) if key != "correct" else 0.0
                bar = "" if key == "correct" else _inline_bar(frac, "#c44e52")
                frac_str = "—" if key == "correct" else f"{frac:.1%}"
                t_rows.append(
                    f"<tr><td><code>{html.escape(key)}</code></td>"
                    f"<td class='wrap'><b>{html.escape(info['label'])}</b>"
                    f"<div class='muted'>{html.escape(info['plain'])}</div></td>"
                    f"<td class='num'>{cnt}</td>"
                    f"<td class='num'>{frac_str}</td>"
                    f"<td class='bar-col'>{bar}</td></tr>"
                )
            dom = html.escape(str(tax.get("dominant_error", "none")))
            blocks.append(
                f"<h3>TIDE Error Taxonomy (top cause: <code>{dom}</code>)</h3>"
                + render_guide_box(
                    "Understanding TIDE Error Breakdown",
                    SECTION_GUIDES["slices_detection_tide"],
                )
                + _wrap_table(
                    "<table class='metrics'><thead><tr><th>Code</th>"
                    "<th>Plain-English Meaning</th><th class='num'>Count</th>"
                    "<th class='num'>Share of Errors</th>"
                    "<th class='bar-col'>Share Bar</th></tr></thead>"
                    f"<tbody>{''.join(t_rows)}</tbody></table>"
                )
            )

    # 3. Segmentation per-class & boundary vs interior
    if task == "segmentation":
        per_class = value.get("per_class") or {}
        if isinstance(per_class, dict) and per_class:
            s_rows = []
            for cname, stats in sorted(
                per_class.items(), key=lambda item: float(item[1].get("iou", 0.0))
            ):
                iou_v = float(stats.get("iou", 0.0))
                colour = "#c44e52" if iou_v < 0.5 else "#2563eb"
                s_rows.append(
                    f"<tr><td><b>{html.escape(str(cname))}</b></td>"
                    f"<td class='num'>{iou_v:.3f}</td>"
                    f"<td class='num'>{float(stats.get('dice', 0.0)):.3f}</td>"
                    f"<td class='num'>{float(stats.get('precision', 0.0)):.3f}</td>"
                    f"<td class='num'>{float(stats.get('recall', 0.0)):.3f}</td>"
                    f"<td class='num'>{int(stats.get('gt_pixels', 0))}</td>"
                    f"<td class='bar-col'>{_inline_bar(iou_v, colour)}</td></tr>"
                )
            blocks.append(
                "<h3>Per-Class Segmentation Slices</h3>"
                + _wrap_table(
                    "<table class='metrics'><thead><tr><th>Class</th>"
                    "<th class='num'>IoU ↑</th><th class='num'>Dice ↑</th>"
                    "<th class='num'>Precision ↑</th><th class='num'>Recall ↑</th>"
                    "<th class='num'>GT Pixels</th>"
                    "<th class='bar-col'>IoU Bar</th></tr></thead>"
                    f"<tbody>{''.join(s_rows)}</tbody></table>"
                )
            )
        bvi = value.get("boundary_vs_interior") or {}
        if isinstance(bvi, dict) and bvi:
            bvi_items = [(str(k), v) for k, v in bvi.items()]
            blocks.append(
                "<h3>Boundary vs Interior Accuracy</h3>"
                + render_guide_box(
                    "Understanding Edges vs Interior",
                    SECTION_GUIDES["slices_segmentation_bvi"],
                )
                + _kv_meaning_table(bvi_items)
            )

    # 3b. Empty-target / background-only false-positive slice (detection & seg)
    empty_t = value.get("empty_targets")
    if isinstance(empty_t, dict) and int(empty_t.get("n_empty_images", 0)) > 0:
        empty_items = [(str(k), v) for k, v in empty_t.items()]
        blocks.append(
            "<h3>Empty-Target Edge Case (Background-Only Images)</h3>"
            "<p class='muted'>Checks whether the model hallucinates boxes or "
            "foreground pixels on images with zero real target objects.</p>"
            + _kv_meaning_table(empty_items)
        )

    # 4. Metadata slices
    meta_slices = value.get("metadata_slices") or {}
    if isinstance(meta_slices, dict) and meta_slices:
        for s_key, groups in meta_slices.items():
            if not isinstance(groups, dict) or not groups:
                continue
            sample_group = next(iter(groups.values()))
            cols = [
                k
                for k in sample_group.keys()
                if not isinstance(sample_group[k], (dict, list)) and k != "underpowered"
            ]
            th = "".join(
                f"<th class='num'>{html.escape(describe_metric(str(c))['label'])}</th>"
                for c in cols
            )
            m_rows = []
            for g_val, g_stats in groups.items():
                badge = (
                    " <span class='badge underpowered'>underpowered</span>"
                    if g_stats.get("underpowered")
                    else ""
                )
                tds = "".join(
                    f"<td class='num'>{html.escape(_fmt_value(g_stats.get(c)))}</td>"
                    for c in cols
                )
                m_rows.append(
                    f"<tr><td><b>{html.escape(str(g_val))}</b>{badge}</td>{tds}</tr>"
                )
            blocks.append(
                f"<h3>Metadata Slice: <code>{html.escape(str(s_key))}</code></h3>"
                + _wrap_table(
                    "<table class='metrics'><thead><tr><th>Group</th>"
                    f"{th}</tr></thead><tbody>{''.join(m_rows)}</tbody></table>"
                )
            )

    # 5. Failure gallery (paired side-by-side with attribution heatmaps when available)
    gallery = value.get("failure_gallery") or []
    worst = value.get("worst_samples") or []
    if gallery:
        cards_html: list[str] = []
        any_paired = False
        for entry in gallery:
            img_path = entry.get("image_path")
            src = (
                _resolve_image_src(
                    str(img_path), artifact_root, html_dir, embed_images=embed_images
                )
                if img_path
                else None
            )
            sample_id = str(entry.get("sample_id", ""))
            attr_src: str | None = None
            attr_method_label = ""
            explicit_attr = entry.get("attribution_path")
            if entry.get("has_embedded_attribution") and not explicit_attr:
                attr_src = None
            elif explicit_attr:
                attr_src = _resolve_image_src(
                    str(explicit_attr),
                    artifact_root,
                    html_dir,
                    embed_images=embed_images,
                )
                attr_method_label = str(entry.get("attribution_method", "heatmap"))
            else:
                matched = _match_sample_attribution(sample_id, artifacts, task)
                if matched is not None:
                    attr_method_label, attr_path = matched
                    attr_src = _resolve_image_src(
                        attr_path,
                        artifact_root,
                        html_dir,
                        embed_images=embed_images,
                    )

            has_errors = True
            if task == "classification":
                conf_v = float(entry.get("confidence", 0.0))
                detail = (
                    f"true: {entry.get('true_name')} · "
                    f"pred: {entry.get('pred_name')} ({conf_v:.1%})"
                )
            elif task == "detection":
                tp_v = int(entry.get("tp", 0))
                fp_v = int(entry.get("fp", 0))
                fn_v = int(entry.get("fn", 0))
                has_errors = (fp_v > 0) or (fn_v > 0)
                detail = (
                    f"F1={float(entry.get('f1', 0.0)):.3f} · "
                    f"TP={tp_v} FP={fp_v} FN={fn_v}"
                )
            else:
                err_v = float(entry.get("error_rate", 0.0))
                has_errors = err_v > 0.0
                detail = f"mIoU={float(entry.get('miou', 0.0)):.3f} · err={err_v:.1%}"
            left_label = (
                "What failed" if has_errors else "Prediction overlay (no errors)"
            )
            search_blob = f"{sample_id} {detail} {attr_method_label}"
            if src is not None and attr_src is not None:
                any_paired = True
                pretty_m = _pretty_title(attr_method_label)
                media_html = (
                    "<div class='fc-pair'>"
                    "<div class='fc-pane'>"
                    f"<div class='fc-pane-label'>{html.escape(left_label)}</div>"
                    f"<img src='{html.escape(src)}' "
                    f"alt='{html.escape(sample_id)} failure'>"
                    "</div>"
                    "<div class='fc-pane'>"
                    f"<div class='fc-pane-label'>Why ({html.escape(pretty_m)})</div>"
                    f"<img src='{html.escape(attr_src)}' "
                    f"alt='{html.escape(sample_id)} {html.escape(attr_method_label)}'>"
                    "</div>"
                    "</div>"
                )
            elif src is not None:
                media_html = (
                    "<div class='fc-pane'>"
                    f"<div class='fc-pane-label'>{html.escape(left_label)}</div>"
                    f"<img src='{html.escape(src)}' alt='{html.escape(sample_id)}'>"
                    "</div>"
                )
            else:
                media_html = (
                    "<div class='muted' style='padding:1rem'>Image unavailable</div>"
                )
            cards_html.append(
                f"<div class='failure-card' data-search='{html.escape(search_blob)}'>"
                f"{media_html}<div class='fc-body'>"
                f"<div><b>{html.escape(sample_id)}</b></div>"
                f"<div class='muted'>{html.escape(detail)}</div></div></div>"
            )
        grid_cls = "failure-grid has-paired" if any_paired else "failure-grid"
        pair_hint = (
            " Each card pairs the failure overlay on the left with its matching "
            "attribution heatmap on the right so you can see what failed and why "
            "side by side."
            if any_paired
            else ""
        )
        blocks.append(
            "<h3>Failure Gallery</h3>"
            "<p class='muted'>Worst-case errors sorted so the loudest mistakes appear "
            "first (green/cyan = matched or overlay heat, red = false positive or "
            f"pixel error).{pair_hint}</p>"
            "<div class='filter-bar'>"
            "<input id='failure-filter' type='search' "
            "placeholder='Filter failures by class, id, or error...'>"
            "</div>"
            f"<div class='{grid_cls}'>{''.join(cards_html)}</div>"
        )
    elif worst:
        blocks.append("<h3>Worst Samples</h3>" + _render_generic_table(worst))

    return "".join(blocks) if blocks else _render_generic_table(value)


def _render_section_table(name: str, value: Any) -> str | None:
    """Render known section shapes as structured, aligned HTML tables."""
    if not isinstance(value, dict):
        return None

    if name == "detection" and "per_class_ap_named" in value:
        body = _bar_table(
            value["per_class_ap_named"], "Class", "AP ↑", highlight_key="ap"
        )
        highlights = value.get("highlights") or {}
        note = ""
        if highlights:
            worst = highlights["worst_class"]
            best = highlights["best_class"]
            w_name = html.escape(str(worst["name"]))
            b_name = html.escape(str(best["name"]))
            note = (
                f"<p class='muted'>Worst class: <b>{w_name}</b>"
                f" (AP {worst['ap']:.3f}); "
                f"best: <b>{b_name}</b> (AP {best['ap']:.3f})</p>"
            )
        return body + note

    if name == "instance_segmentation":
        inst_blocks: list[str] = []
        scalar_pairs: list[tuple[str, Any]] = []
        for k in ("mask_map", "mask_map50", "mask_map75", "mask_d_ece"):
            if k in value:
                scalar_pairs.append((k, value[k]))
        boundary = value.get("boundary")
        if isinstance(boundary, dict):
            for k in (
                "mean_mask_iou",
                "mean_boundary_iou",
                "mean_interior_iou",
                "mean_boundary_interior_gap",
            ):
                if k in boundary:
                    scalar_pairs.append((k, boundary[k]))
        if scalar_pairs:
            inst_blocks.append(_kv_meaning_table(scalar_pairs))
        per_cls = value.get("per_class_mask_ap_named")
        if isinstance(per_cls, dict) and per_cls:
            inst_blocks.append(
                "<h3>Per-Class Mask AP</h3>" + _bar_table(per_cls, "Class", "Mask AP ↑")
            )
        return "".join(inst_blocks) if inst_blocks else _flat_kv_table(value)

    if name == "segmentation" and (
        "per_class_iou_named" in value or "per_class_iou" in value
    ):
        raw_per_class = value.get("per_class_iou_named") or value["per_class_iou"]
        per_class = {str(k): v for k, v in raw_per_class.items()}
        body = _bar_table(per_class, "Class", "IoU ↑")
        highlights = value.get("highlights") or {}
        note = ""
        if highlights:
            worst = highlights["worst_class"]
            best = highlights["best_class"]
            w_cls = html.escape(str(worst["class"]))
            b_cls = html.escape(str(best["class"]))
            note = (
                f"<p class='muted'>Worst class: <b>{w_cls}</b>"
                f" (IoU {worst['iou']:.3f}); "
                f"best: <b>{b_cls}</b> (IoU {best['iou']:.3f})</p>"
            )
        return body + note

    if name == "calibration":
        blocks: list[str] = []
        scalar_items = [
            (str(k), v)
            for k, v in value.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        ]
        if scalar_items:
            blocks.append(_kv_meaning_table(scalar_items))
        for post_hoc in ("temperature_scaling", "isotonic", "conformal"):
            sub = value.get(post_hoc)
            if isinstance(sub, dict):
                sub_items = [
                    (str(k), v)
                    for k, v in sub.items()
                    if not isinstance(v, (dict, list))
                ]
                sub_guide = (
                    render_guide_box(
                        f"How {post_hoc.replace('_', ' ').title()} Works",
                        SECTION_GUIDES[post_hoc],
                    )
                    if post_hoc in SECTION_GUIDES
                    else ""
                )
                blocks.append(
                    f"<h3>{html.escape(post_hoc.replace('_', ' ').title())}</h3>"
                    f"{sub_guide}{_kv_meaning_table(sub_items)}"
                )
        return "".join(blocks) if blocks else None

    if name in {"robustness", "geometric"}:
        blocks = []
        has_abs_drop = "absolute_drop" in value
        scalar_items = [
            (str(k), v)
            for k, v in value.items()
            if isinstance(v, (int, float))
            and not isinstance(v, bool)
            and not (has_abs_drop and str(k) == "relative_drop")
        ]
        if scalar_items:
            blocks.append(_kv_meaning_table(scalar_items))
        by_corr = value.get("by_corruption") or value.get("by_perturbation")
        if isinstance(by_corr, dict) and by_corr:
            severities = sorted(
                {str(s) for sev_map in by_corr.values() for s in sev_map},
                key=lambda s: int(s) if s.isdigit() else 0,
            )
            header = "".join(
                f"<th class='num'>Sev {html.escape(s)}</th>" for s in severities
            )
            corr_rows = ""
            for corr_name, sev_map in by_corr.items():
                cells = ""
                for s in severities:
                    val = sev_map.get(s, sev_map.get(int(s) if s.isdigit() else s, ""))
                    cells += f"<td class='num'>{html.escape(_fmt_value(val))}</td>"
                corr_rows += (
                    f"<tr><td><b>{html.escape(str(corr_name))}</b></td>{cells}</tr>"
                )
            blocks.append(
                "<h3>Score by Transform &amp; Severity (1 = Mild, 5 = Harsh)</h3>"
                + _wrap_table(
                    f"<table class='metrics'><thead><tr><th>Transform</th>{header}"
                    f"</tr></thead><tbody>{corr_rows}</tbody></table>"
                )
            )
        stability = value.get("perturbation_stability")
        if isinstance(stability, dict) and stability:
            blocks.append(
                "<h3>Perturbation Stability</h3>"
                + _kv_meaning_table([(str(k), v) for k, v in stability.items()])
            )
        return "".join(blocks) if blocks else None

    if name == "ood":
        rows = []
        extra_notes: list[str] = []
        for method, stats in value.items():
            if not isinstance(stats, dict):
                continue
            if stats.get("skipped"):
                reason = html.escape(str(stats.get("reason", "")))
                rows.append(
                    f"<tr><td><b>{html.escape(str(method))}</b></td>"
                    f"<td colspan='4' class='wrap muted'>skipped: {reason}</td></tr>"
                )
            elif "auroc" in stats:
                auroc = float(stats["auroc"])
                if auroc >= 0.85:
                    verdict = "<span class='badge ok'>Strong (&ge; 0.85)</span>"
                elif auroc >= 0.70:
                    verdict = "<span class='badge info'>Moderate</span>"
                else:
                    verdict = "<span class='badge warning'>Weak (&lt; 0.70)</span>"
                rows.append(
                    f"<tr><td><b>{html.escape(str(method))}</b></td>"
                    f"<td class='num'>{_fmt_value(stats.get('auroc'))}</td>"
                    f"<td class='num'>{_fmt_value(stats.get('aupr'))}</td>"
                    f"<td class='num'>{_fmt_value(stats.get('fpr_at_95_tpr'))}</td>"
                    f"<td>{verdict}</td></tr>"
                )
            else:
                extra_notes.append(
                    f"<h3>OOD Summary ({html.escape(str(method))})</h3>"
                    + _kv_meaning_table(
                        [
                            (str(k), v)
                            for k, v in stats.items()
                            if not isinstance(v, (dict, list))
                        ]
                    )
                )
        out = ""
        if rows:
            out += _wrap_table(
                "<table class='metrics'><thead><tr><th>Detector Method</th>"
                "<th class='num'>AUROC ↑</th><th class='num'>AUPR ↑</th>"
                "<th class='num'>FPR@95TPR ↓</th><th>Bouncer Verdict</th></tr></thead>"
                f"<tbody>{''.join(rows)}</tbody></table>"
            )
        out += "".join(extra_notes)
        return out if out else None

    if name == "abstention":
        scalar_items = [
            (str(k), v)
            for k, v in value.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        ]
        curve = value.get("curve") or []
        curve_html = ""
        if isinstance(curve, list) and curve:
            dict_pts = [pt for pt in curve if isinstance(pt, dict)]
            is_seg_curve = any(
                "n_kept_pixels" in pt or "selective_pixel_accuracy" in pt
                for pt in dict_pts
            )
            c_rows_list: list[str] = []
            for pt in dict_pts:
                cov_val = float(pt.get("coverage", 0.0) or 0.0)
                if pt.get("risk") is not None:
                    risk_val = float(pt["risk"])
                elif pt.get("selective_pixel_accuracy") is not None:
                    risk_val = (
                        1.0 - float(pt["selective_pixel_accuracy"])
                        if cov_val > 0.0
                        else 0.0
                    )
                elif pt.get("precision") is not None:
                    risk_val = 1.0 - float(pt["precision"]) if cov_val > 0.0 else 0.0
                else:
                    risk_val = 0.0
                kept_val = pt.get("n_kept", pt.get("n_kept_pixels", 0))
                miou_cell = (
                    f"<td class='num'>{_fmt_value(pt.get('selective_miou', 0.0))}</td>"
                    if is_seg_curve
                    else ""
                )
                c_rows_list.append(
                    f"<tr><td class='num'>{_fmt_value(pt.get('threshold'))}</td>"
                    f"<td class='num'>{_fmt_value(pt.get('coverage'))}</td>"
                    f"<td class='num'>{_fmt_value(risk_val)}</td>"
                    f"{miou_cell}"
                    f"<td class='num'>{html.escape(str(kept_val))}</td></tr>"
                )
            c_rows = "".join(c_rows_list)
            miou_hdr = "<th class='num'>Selective mIoU ↑</th>" if is_seg_curve else ""
            kept_hdr = "Pixels Kept" if is_seg_curve else "Items Kept"
            curve_html = (
                "<h3>Selective Prediction Trade-Off Curve</h3>"
                "<p class='muted'>Raise the threshold to shrink errors on kept "
                "predictions while handing uncertain edge cases back to a human.</p>"
                + _wrap_table(
                    "<table class='metrics'><thead><tr>"
                    "<th class='num'>Min Confidence</th>"
                    "<th class='num'>Coverage (Handled) ↑</th>"
                    "<th class='num'>Error Risk When Kept ↓</th>"
                    f"{miou_hdr}<th class='num'>{kept_hdr}</th></tr></thead>"
                    f"<tbody>{c_rows}</tbody></table>"
                )
            )
        return _kv_meaning_table(scalar_items) + curve_html

    if name == "attribution":
        if "records" in value and isinstance(value["records"], list):
            blocks = []
            faith = value.get("faithfulness")
            if isinstance(faith, dict):
                blocks.append(
                    "<h3>Region Faithfulness Summary</h3>"
                    + _kv_meaning_table([(str(k), v) for k, v in faith.items()])
                )
            recs = value["records"]
            if recs:
                rec_rows: list[str] = []
                caveats: set[str] = set()
                for rec in recs:
                    if not isinstance(rec, dict):
                        continue
                    energy = rec.get("energy_in_box", rec.get("energy_in_region"))
                    hit = rec.get("pointing_game_hit")
                    if hit is True:
                        hit_badge = "<span class='badge ok'>HIT</span>"
                    elif hit is False:
                        hit_badge = "<span class='badge critical'>MISS</span>"
                    else:
                        hit_badge = "<span class='muted'>—</span>"
                    if rec.get("faithfulness_caveat"):
                        caveats.add(str(rec["faithfulness_caveat"]))
                    s_esc = html.escape(str(rec.get("sample_id", "")))
                    raw_method = str(rec.get("method", ""))
                    m_esc = html.escape(raw_method)
                    r_esc = html.escape(str(rec.get("region_id", "")))
                    raw_layer = rec.get("target_layer")
                    if raw_layer:
                        layer_cell = f"<code>{html.escape(str(raw_layer))}</code>"
                    elif raw_method in {
                        "d_rise",
                        "box_occlusion",
                        "mask_occlusion",
                        "occlusion",
                        "batched_occlusion",
                    }:
                        layer_cell = "<span class='muted'>— (black-box)</span>"
                    else:
                        layer_cell = "<code>auto</code>"
                    e_str = _fmt_value(energy) if energy is not None else "—"
                    rec_rows.append(
                        f"<tr><td><b>{s_esc}</b></td>"
                        f"<td><code>{m_esc}</code></td>"
                        f"<td><code>{r_esc}</code></td>"
                        f"<td class='wrap'>{layer_cell}</td>"
                        f"<td class='num'>{e_str}</td>"
                        f"<td>{hit_badge}</td></tr>"
                    )
                cav = "; ".join(sorted(caveats))
                caveat_note = (
                    f"<p class='muted'>Note: {html.escape(cav)}</p>" if caveats else ""
                )
                blocks.append(
                    "<h3>Explained Regions</h3>"
                    + _wrap_table(
                        "<table class='metrics'><thead><tr><th>Sample</th>"
                        "<th>Method</th><th>Region</th><th>Hooked Layer</th>"
                        "<th class='num'>Energy in Region ↑</th>"
                        "<th>Pointing Hit</th></tr></thead>"
                        f"<tbody>{''.join(rec_rows)}</tbody></table>"
                    )
                    + caveat_note
                )
            for extra_key in ("skipped", "errors"):
                if isinstance(value.get(extra_key), dict) and value[extra_key]:
                    blocks.append(
                        f"<h3>{extra_key.title()}</h3>"
                        + _flat_kv_table(value[extra_key])
                    )
            return "".join(blocks) if blocks else "<p class='muted'>No records.</p>"

        rows = []
        for method_name, entry in value.items():
            if isinstance(entry, list):
                rows.append(
                    f"<tr><td><b>{html.escape(str(method_name))}</b></td>"
                    f"<td><span class='badge ok'>Evaluated</span></td>"
                    f"<td class='num'>{len(entry)} samples</td></tr>"
                )
            elif isinstance(entry, dict):
                status = entry.get("reason") or entry.get("error") or str(entry)
                state = "skipped" if entry.get("skipped") else "note"
                rows.append(
                    f"<tr><td><b>{html.escape(str(method_name))}</b></td>"
                    f"<td><span class='badge info'>{html.escape(state)}</span></td>"
                    f"<td class='wrap'>{html.escape(str(status))}</td></tr>"
                )
            else:
                rows.append(
                    f"<tr><td><b>{html.escape(str(method_name))}</b></td>"
                    f"<td colspan='2' class='wrap'>{html.escape(str(entry))}</td></tr>"
                )
        if rows:
            return _wrap_table(
                "<table class='metrics'><thead><tr><th>Method</th>"
                "<th>Status</th><th class='num'>Details</th></tr></thead>"
                f"<tbody>{''.join(rows)}</tbody></table>"
            )
        return None

    if name == "attribution_faithfulness":
        rows = []
        for method, stats in value.items():
            if not isinstance(stats, dict):
                continue
            if stats.get("skipped") or stats.get("error"):
                msg = stats.get("reason") or stats.get("error") or ""
                rows.append(
                    f"<tr><td><b>{html.escape(str(method))}</b></td>"
                    f"<td colspan='4' class='wrap muted'>"
                    f"{html.escape(str(msg))}</td></tr>"
                )
                continue
            d_auc = float(stats.get("deletion_auc", 0.0))
            i_auc = float(stats.get("insertion_auc", 0.0))
            verdict = (
                "<span class='badge ok'>Faithful</span>"
                if i_auc > d_auc
                else "<span class='badge warning'>Weak / Inverted</span>"
            )
            rows.append(
                f"<tr><td><b>{html.escape(str(method))}</b></td>"
                f"<td class='num'>{_fmt_value(d_auc)}</td>"
                f"<td class='num'>{_fmt_value(i_auc)}</td>"
                f"<td class='num'>{html.escape(str(stats.get('n_samples', '')))}</td>"
                f"<td>{verdict}</td></tr>"
            )
        if rows:
            return _wrap_table(
                "<table class='metrics'><thead><tr><th>Method</th>"
                "<th class='num'>Deletion AUC ↓</th>"
                "<th class='num'>Insertion AUC ↑</th>"
                "<th class='num'>Samples</th>"
                "<th>Verdict</th></tr></thead>"
                f"<tbody>{''.join(rows)}</tbody></table>"
            )
        return None

    if name == "attribution_sanity":
        rows = []
        for check_key, outcome in value.items():
            if not isinstance(outcome, dict):
                continue
            if outcome.get("skipped"):
                reason = html.escape(str(outcome.get("reason", "")))
                rows.append(
                    f"<tr><td><b>{html.escape(str(check_key))}</b></td>"
                    f"<td colspan='3' class='wrap muted'>skipped: {reason}</td></tr>"
                )
            else:
                passed = outcome.get("passed")
                badge = (
                    "<span class='badge ok'>PASS</span>"
                    if passed
                    else "<span class='badge critical'>FAIL</span>"
                )
                m_name = html.escape(str(outcome.get("method", check_key)))
                c_name = html.escape(str(outcome.get("check", "model_randomization")))
                rows.append(
                    f"<tr><td><b>{m_name}</b></td>"
                    f"<td>{c_name}</td>"
                    f"<td class='num'>{_fmt_value(outcome.get('statistic'))}</td>"
                    f"<td>{badge}</td></tr>"
                )
        if rows:
            return _wrap_table(
                "<table class='metrics'><thead><tr><th>Method</th><th>Check</th>"
                "<th class='num'>|Spearman| ↓</th><th>Status</th></tr></thead>"
                f"<tbody>{''.join(rows)}</tbody></table>"
            )
        return None
    return None


def _render_mini_kv(value: Any) -> str:
    """Flatten a nested dict or list into a clean definition block."""
    if isinstance(value, dict):
        items = []
        for k, v in value.items():
            dd = (
                html.escape(_fmt_value(v))
                if not isinstance(v, (dict, list))
                else _render_mini_kv(v)
            )
            items.append(f"<div><dt>{html.escape(str(k))}:</dt><dd>{dd}</dd></div>")
        return f"<dl class='kv-mini'>{''.join(items)}</dl>"
    if isinstance(value, list):
        return html.escape(", ".join(_fmt_value(v) for v in value))
    return html.escape(_fmt_value(value))


def _render_generic_table(value: Any) -> str:
    """Render arbitrary dict/list structures as flat wrapped HTML tables."""
    if isinstance(value, dict):
        if not value:
            return "<p class='muted'>Empty.</p>"
        rows = []
        for k, v in value.items():
            rendered = (
                _render_mini_kv(v)
                if isinstance(v, (dict, list))
                else html.escape(_fmt_value(v))
            )
            rows.append(
                f"<tr><td><b>{html.escape(str(k))}</b></td>"
                f"<td class='wrap'>{rendered}</td></tr>"
            )
        return _wrap_table(
            "<table class='metrics'>"
            "<colgroup><col style='width:28%'><col style='width:72%'></colgroup>"
            f"<tbody>{''.join(rows)}</tbody></table>"
        )

    if isinstance(value, list):
        if not value:
            return "<p class='muted'>None.</p>"
        if all(isinstance(item, dict) for item in value):
            keys: list[str] = []
            for item in value:
                for k in item:
                    if str(k) not in keys:
                        keys.append(str(k))
            th = "".join(f"<th>{html.escape(k)}</th>" for k in keys)
            rows = []
            for item in value:
                cells = []
                for k in keys:
                    cell_val = item.get(k, "")
                    if isinstance(cell_val, (dict, list)):
                        cells.append(
                            f"<td class='wrap'>{_render_mini_kv(cell_val)}</td>"
                        )
                    elif isinstance(cell_val, (int, float)) and not isinstance(
                        cell_val, bool
                    ):
                        cells.append(
                            f"<td class='num'>{html.escape(_fmt_value(cell_val))}</td>"
                        )
                    else:
                        cells.append(
                            f"<td class='wrap'>{html.escape(_fmt_value(cell_val))}</td>"
                        )
                rows.append(f"<tr>{''.join(cells)}</tr>")
            return _wrap_table(
                f"<table class='metrics'><thead><tr>{th}</tr></thead>"
                f"<tbody>{''.join(rows)}</tbody></table>"
            )
        items = "".join(f"<li>{html.escape(_fmt_value(v))}</li>" for v in value)
        return f"<ul>{items}</ul>"

    return f"<span>{html.escape(_fmt_value(value))}</span>"


def _bar_table(
    mapping: dict[str, float],
    key_label: str,
    value_label: str,
    highlight_key: str | None = None,
) -> str:
    """Table with aligned numeric column and inline bar, sorted worst-first."""
    del highlight_key
    try:
        items = sorted(mapping.items(), key=lambda item: float(item[1]))
    except (TypeError, ValueError):
        items = list(mapping.items())
    rows = []
    for key, raw in items:
        try:
            number = float(raw)
        except (TypeError, ValueError):
            rows.append(
                f"<tr><td>{html.escape(str(key))}</td>"
                f"<td class='num'>{html.escape(str(raw))}</td>"
                "<td class='bar-col'></td></tr>"
            )
            continue
        colour = "#c44e52" if number < 0.5 else "#4c72b0"
        rows.append(
            f"<tr><td><b>{html.escape(str(key))}</b></td>"
            f"<td class='num'>{number:.3f}</td>"
            f"<td class='bar-col'>{_inline_bar(number, colour)}</td></tr>"
        )
    return _wrap_table(
        f"<table class='metrics'><thead><tr><th>{key_label}</th>"
        f"<th class='num'>{value_label}</th><th class='bar-col'>Visual Bar</th>"
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table>"
    )


def _relative_path(path: Path, base_dir: Path) -> str:
    try:
        return os.path.relpath(path, start=base_dir)
    except ValueError:
        return str(path)

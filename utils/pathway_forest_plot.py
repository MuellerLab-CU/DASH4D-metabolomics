import os
import textwrap
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from statsmodels.stats.multitest import multipletests

matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"]  = 42

VALID_METHODS = ("bonferroni", "bh", "qvalue", "holm")

# Stringency order — used to assign metabolite to most stringent passing tier
_METHOD_ORDER = ["bonferroni", "holm", "bh", "qvalue"]

# Per-method: statsmodels key, display label, color, marker
_METHOD_META = {
    "bonferroni": ("bonferroni", "Bonferroni", "#C0392B", "o"),  # red diamond
    "holm":       ("holm",       "Holm",       "#8E44AD", "o"),  # purple diamond
    "bh":         ("fdr_bh",     "BH",         "#E67E22", "o"),  # orange square
    "qvalue":     ("fdr_bh",     "q-value",    "#D4AC0D", "o"),  # gold square

}
_NONSIG_COLOR  = "#BDC3C7"   # light grey — muted, clearly non-significant
_NONSIG_MARKER = "o"


def _wrap(label: str, width: int = 28) -> str:
    return "\n".join(textwrap.wrap(str(label), width=width))


def _parse_metabolites(pw_row: pd.Series, sep: str = "/") -> list:
    raw = pw_row.get("core_enrichment", pw_row.get("leading_edge", ""))
    if pd.isna(raw) or raw == "":
        return []
    return [m.strip() for m in str(raw).split(sep) if m.strip()]


def _scale_figure(n: int) -> tuple:
    # returns: fig_height, base_fontsize, marker_size, label_pad, wrap_width
    if n <= 15:
        return 6.0 + n * 0.35, 9.5, 60, 6, 32
    elif n <= 30:
        return 6.0 + n * 0.30, 8.5, 45, 5, 30
    elif n <= 50:
        return 6.0 + n * 0.25, 7.5, 35, 4, 28
    else:
        return 6.0 + n * 0.22, 6.5, 28, 4, 24


def classify_pval(
    df:           pd.DataFrame,
    p_col:              str         = "p_value",
    correction_method:  object      = None,     # str or list of str; None = nominal only
    sig_threshold:      float       = 0.05,
) -> pd.DataFrame:
    """
    Generate p value categories

    Parameters
    ----------
    df           : Metabolite associations DataFrame
    p_col              : Raw p-value column
    correction_method  : One method string or list of methods in any order.
                         Accepted: "bonferroni", "bh", "qvalue", "holm"
                         Each method gets its own significance tier; metabolites
                         are assigned to the most stringent tier they pass.
                         Raw p < threshold is always shown as a baseline
                         "Nominal" tier regardless of which methods are chosen.
    sig_threshold      : Significance threshold applied to all methods (default 0.05)


    """
    # --- Normalise inputs ----------------------------------------------------
    if correction_method is None:
        methods = []
    elif isinstance(correction_method, str):
        methods = [correction_method]
    else:
        methods = list(correction_method)

    for m in methods:
        if m.lower() not in VALID_METHODS:
            raise ValueError(
                f"correction_method '{m}' not recognised. "
                f"Choose from: {VALID_METHODS}"
            )
    methods = [m.lower() for m in methods]

    # Sort by stringency so tier assignment is deterministic
    methods_ordered = [m for m in _METHOD_ORDER if m in methods]

    df = df.copy()
    pvals = df[p_col].fillna(1.0).values

    # Compute adjusted p for each requested method
    adj_cols = {}
    for m in methods_ordered:
        sm_key, _, _, _ = _METHOD_META[m]
        if sm_key is None:              # "pvalue" — no correction
            df[f"_p_{m}"] = pvals
        else:
            _, p_adj, _, _ = multipletests(pvals, alpha=sig_threshold, method=sm_key)
            df[f"_p_{m}"] = p_adj
        adj_cols[m] = f"_p_{m}"

    # Assign each metabolite to the most stringent tier it passes
    def _cat(row):
        for m in methods_ordered:
            if row[adj_cols[m]] < sig_threshold:
                _, label, _, _ = _METHOD_META[m]
                return f"{label} < {sig_threshold}"
        if row[p_col] < sig_threshold:
            return f"Nominal < {sig_threshold}"
        return "Not significant"

    df["sig_category"] = df.apply(_cat, axis=1)
    return df
    

def plot_pathway_forest(
    pathway_name:       str,
    nes:                float,
    enrichment_p:       float,
    gsea_df:            pd.DataFrame,
    assoc_df:           pd.DataFrame,
    id_col:             str         = "hmdb",
    name_col:           str         = "metabolite_name",
    pe_col:             str         = "pe",
    lb_col:             str         = "lb",
    ub_col:             str         = "ub",
    p_col:              str         = "p_value",
    correction_method:  object      = None,     # str or list of str; None = nominal only
    sig_threshold:      float       = 0.05,
    sep:                str         = "/",
    out_dir:            str         = "figures",
    out_filename:       str         = None,
    fmt:                object      = "png",    # str or list of str
    dpi:                int         = 300,
    xlim:               tuple       = None,
    xticks:             list        = None,      # custom tick positions, e.g. [-1.75, -1, -0.5, 0, 0.5, 1]
    xticklabels:        list        = None,      # custom labels matching xticks, e.g. ["1/16", "1/2", "1", "2"]
    null_line:          float       = 0.0,       # x position of null reference line; None to hide
    xlabel:             str         = "Effect Estimate (95% CI)",
    font_scale:         float       = 1.0,      # multiplier for all font sizes
    comparator:         str         = None,     # e.g. "DASH vs Control"
    specimen:           str         = None,     # e.g. "Plasma"
    pathway_map:        dict        = None,     # {pathway_name: major_pathway}
    pathway_col:        str         = None,     # column in assoc_df with pathway name; used when enriched_only=False
    enriched_only:      bool        = False,    # True = leading-edge only; False = all metabolites in pathway
    title:              str         = None,     # overrides the auto-built title line entirely
    subtitle:           str         = None,     # overrides the auto-built subtitle line entirely
    show:               bool        = True,
) -> list:
    """
    Forest plot for all metabolites in a GSEA-enriched pathway.

    Parameters
    ----------
    pathway_name       : Must match 'Description' column in gsea_df
    nes                : Normalized Enrichment Score
    enrichment_p       : Enrichment p-value or adjusted p-value
    gsea_df            : GSEA result DataFrame
    assoc_df           : Metabolite associations DataFrame
    id_col             : Metabolite ID column in assoc_df
    name_col           : Metabolite name column
    pe_col             : Point estimate column
    lb_col             : Lower bound (95% CI) column
    ub_col             : Upper bound (95% CI) column
    p_col              : Raw p-value column
    correction_method  : One method string or list of methods in any order.
                         Accepted: "bonferroni", "bh", "qvalue", "holm"
                         Each method gets its own significance tier; metabolites
                         are assigned to the most stringent tier they pass.
                         Raw p < threshold is always shown as a baseline
                         "Nominal" tier regardless of which methods are chosen.
    sig_threshold      : Significance threshold applied to all methods (default 0.05)
    sep                : Separator in core_enrichment column (default '/')
    out_dir            : Output directory
    out_filename       : Output filename without extension (auto-generated if None)
    fmt                : File format string or list e.g. "png" or ["png", "pdf"]
    dpi                : Resolution (default 300)
    xlim               : Custom x-axis limits e.g. (-0.5, 0.5)
    xticks             : Custom x-axis tick positions e.g. [-1.75, -1, 0, 1]. If
                         provided without xticklabels, ticks are drawn at these
                         positions with their own numeric values as labels.
    xticklabels        : Custom x-axis tick labels e.g. ["1/16", "1", "16"].
                         Must match xticks in length and order if both are given;
                         ignored if xticks is None.
    null_line          : X position of vertical reference line (default 0.0); pass None to hide
    xlabel             : X-axis label
    font_scale         : Multiplier applied to all font sizes (default 1.0)
    comparator         : Appended to title line e.g. "DASH vs Control"
    specimen           : Shown in subtitle e.g. "Plasma"
    pathway_map        : Dict mapping pathway_name -> major pathway name,
                         used to build title as "Major Pathway - Pathway - Comparator"
    pathway_col        : Column in assoc_df containing pathway names. When enriched_only=False
                         and pathway_col is provided, plots ALL metabolites in the pathway
                         (not just the leading edge). If None, falls back to core_enrichment IDs.
    enriched_only      : True  = leading-edge metabolites only (from core_enrichment)
                         False = all metabolites in the pathway (requires pathway_col)
    title              : Overrides the auto-built title line entirely (bold, top line)
                         when provided. None (default) keeps the auto-built
                         "[Major Pathway - ] Pathway [ - Comparator]" line.
    subtitle           : Overrides the auto-built subtitle line entirely (muted,
                         second line) when provided. None (default) keeps the
                         auto-built "NES = ... | Enrichment p = ... [ | Specimen]"
                         line.
    show               : Display inline in Jupyter (default True)

    Returns
    -------
    list : Paths to all saved figures
    """

    # --- Normalise inputs ----------------------------------------------------
    if correction_method is None:
        methods = []
    elif isinstance(correction_method, str):
        methods = [correction_method]
    else:
        methods = list(correction_method)
    fmts    = [fmt] if isinstance(fmt, str) else list(fmt)

    for m in methods:
        if m.lower() not in VALID_METHODS:
            raise ValueError(
                f"correction_method '{m}' not recognised. "
                f"Choose from: {VALID_METHODS}"
            )
    methods = [m.lower() for m in methods]

    # Sort by stringency so tier assignment is deterministic
    methods_ordered = [m for m in _METHOD_ORDER if m in methods]


    # --- 1. Find pathway -----------------------------------------------------
    pw_row = gsea_df[gsea_df["Description"].str.strip() == pathway_name.strip()]
    if pw_row.empty:
        pw_row = gsea_df[
            gsea_df["Description"].str.lower().str.contains(
                pathway_name.lower(), na=False)]
    if pw_row.empty:
        raise ValueError(f"Pathway '{pathway_name}' not found in gsea_df.")
    pw_row = pw_row.iloc[0]

    # --- 2. Parse metabolite IDs ---------------------------------------------
    met_ids = _parse_metabolites(pw_row, sep=sep)
    if not met_ids:
        raise ValueError(f"No metabolites in core_enrichment for '{pathway_name}'.")

    # --- 3. Subset, order & classify -----------------------------------------
    plot_df = assoc_df[assoc_df[id_col].isin(met_ids)].copy()
    ascending = nes < 0   # NES < 0: most negative at top; NES > 0: most positive at top
    plot_df = plot_df.sort_values(pe_col, ascending=ascending).reset_index(drop=True)

    if enriched_only:
        # Leading-edge only: restrict to core_enrichment IDs
        plot_df = plot_df[plot_df[id_col].isin(met_ids)]
    elif pathway_col is not None and pathway_col in assoc_df.columns:
        # All metabolites in the pathway via the pathway column
        plot_df = assoc_df[
            assoc_df[pathway_col].str.strip() == pathway_name.strip()
        ].copy()
        # Re-apply ordering based on core_enrichment (leading edge first, rest after)
        in_core  = plot_df[plot_df[id_col].isin(met_ids)].copy()
        out_core = plot_df[~plot_df[id_col].isin(met_ids)].copy()
        plot_df = pd.concat([in_core, out_core]).sort_values(pe_col, ascending=ascending).reset_index(drop=True)

    if plot_df.empty:
        raise ValueError(
            f"None of the {len(met_ids)} pathway metabolites matched in assoc_df "
            f"using id_col='{id_col}'."
        )

    n = len(plot_df)

    # --- 4. Scaling & fonts --------------------------------------------------
    fig_h, base_fs, msize, lpad, wrap_w = _scale_figure(n)
    fs        = base_fs * font_scale          # body
    fs_title  = (base_fs + 3) * font_scale    # pathway name
    fs_sub    = base_fs * font_scale          # subtitle
    fs_annot  = (base_fs - 1) * font_scale    # n= annotation
    fs_legend = (base_fs - 0.5) * font_scale  # legend
    fs_axis   = (base_fs + 1) * font_scale    # axis label

    # --- 5. Build colour/marker lookup from active methods -------------------
    # category label → (color, marker)
    cat_style = {
        "Not significant":              (_NONSIG_COLOR, _NONSIG_MARKER),
        f"Nominal < {sig_threshold}":   ("#2980B9",     "o"),   # blue triangle
    }
    for m in methods_ordered:
        _, label, color, marker = _METHOD_META[m]
        cat_style[f"{label} < {sig_threshold}"] = (color, marker)

    C_REF  = "#2C3E50"
    C_GRID = "#EAECEE"

    # --- 6. Draw -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9.0, fig_h))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    y_pos = np.arange(n - 1, -1, -1)

    for i, (_, row) in enumerate(plot_df.iterrows()):
        y      = y_pos[i]
        pe     = row[pe_col]
        lb     = row[lb_col]
        ub     = row[ub_col]
        cat    = row.get("sig_category", "Not significant")
        color, marker = cat_style.get(cat, (_NONSIG_COLOR, _NONSIG_MARKER))
        is_sig = cat != "Not significant"

        # CI bar — full opacity for significant, very muted for non-significant
        ci_alpha  = 0.75 if is_sig else 0.25
        ci_lw     = 1.8  if is_sig else 1.0
        ax.hlines(y, lb, ub, colors=color, linewidth=ci_lw,
                  zorder=2, alpha=ci_alpha)
        cap_h = 0.18
        ax.vlines([lb, ub], y - cap_h, y + cap_h,
                  colors=color, linewidth=ci_lw * 0.7,
                  zorder=2, alpha=ci_alpha)

        # Point estimate — larger & full opacity for significant
        pt_size = msize * (1.3 if is_sig else 0.7)
        ax.scatter(pe, y, color=color, s=pt_size, zorder=3,
                   marker=marker,
                   edgecolors=C_REF if is_sig else "none",
                   linewidths=0.6 if is_sig else 0)

    if null_line is not None:
        ax.axvline(null_line, color=C_REF, linewidth=0.9, linestyle="--", alpha=0.5, zorder=1)

    # Y labels
    labels = [_wrap(str(row[name_col]), width=wrap_w)
              for _, row in plot_df.iterrows()]
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=fs, va="center")
    for tick in ax.get_yticklabels():
        tick.set_color(C_REF)
        tick.set_fontweight("normal")
        tick.set_alpha(1.0)

    # Grid & spines
    ax.xaxis.grid(True, color=C_GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#BDC3C7")

    ax.set_xlabel(xlabel, fontsize=fs_axis, labelpad=8, color=C_REF)
    if xlim is not None:
        ax.set_xlim(xlim)
    if xticks is not None:
        ax.set_xticks(xticks)
        if xticklabels is not None:
            if len(xticklabels) != len(xticks):
                raise ValueError(
                    f"xticklabels (len={len(xticklabels)}) must match "
                    f"xticks (len={len(xticks)}) in length."
                )
            ax.set_xticklabels(xticklabels)
    ax.tick_params(axis="x", labelsize=fs, colors=C_REF)
    ax.tick_params(axis="y", length=0, pad=lpad)

    # Title
    direction = "↑" if nes > 0 else "↓"
    p_str     = f"{enrichment_p:.2e}" if enrichment_p < 0.001 \
                else f"{enrichment_p:.3f}"

    # Build main title line: [Major Pathway - ] Pathway [ - Comparator]
    if title is not None:
        title_line = title
    else:
        major = pathway_map.get(pathway_name, None) if pathway_map else None
        title_parts = []
        if major:
            title_parts.append(major)
        title_parts.append(pathway_name)
        if comparator:
            title_parts.append(comparator)
        title_line = " - ".join(title_parts)

    # Build subtitle line: NES | p-value [ | Specimen]
    if subtitle is not None:
        subtitle_line = subtitle
    else:
        subtitle_parts = [f"NES = {nes:+.2f} {direction}", f"Enrichment p = {p_str}"]
        if specimen:
            subtitle_parts.append(specimen)
        subtitle_line = "   |   ".join(subtitle_parts)

    # Title: main bold line + muted subtitle, stacked with point offsets
    ax.annotate(title_line,
                xy=(0, 1), xycoords="axes fraction",
                xytext=(0, 22), textcoords="offset points",
                fontsize=fs_title, fontweight="bold",
                color=C_REF, va="bottom", ha="left")
    ax.annotate(subtitle_line,
                xy=(0, 1), xycoords="axes fraction",
                xytext=(0, 4), textcoords="offset points",
                fontsize=fs_sub, fontweight="normal",
                color="#7F8C8D", va="bottom", ha="left")


    # Legend — only categories present in data, in stringency order
    present = plot_df["sig_category"].unique()
    ordered_cats = [
        f"{_METHOD_META[m][1]} < {sig_threshold}"
        for m in methods_ordered
    ] + [f"Nominal < {sig_threshold}", "Not significant"]
    seen = set()
    ordered_cats = [c for c in ordered_cats
                    if c in present and not (c in seen or seen.add(c))]

    legend_elements = [
        Line2D([0], [0],
               marker=cat_style[c][1], color="w",
               markerfacecolor=cat_style[c][0],
               markeredgecolor=C_REF if c != "Not significant" else "none",
               markeredgewidth=0.6,
               markersize=7 * font_scale, label=c)
        for c in ordered_cats
    ]
    ax.legend(handles=legend_elements, fontsize=fs_legend,
              frameon=True, fancybox=False,
              edgecolor="#BDC3C7", facecolor="white",
              loc="upper center", bbox_to_anchor=(0.5, -0.08),
              ncol=len(ordered_cats),
              borderpad=0.8, handletextpad=0.6,
              columnspacing=1.8, labelspacing=0.5)

    # --- 7. Save -------------------------------------------------------------
    os.makedirs(out_dir, exist_ok=True)
    if out_filename is None:
        safe_name = pathway_name.replace(" ", "_").replace("/", "-")[:60]
        out_filename = f"forest_{safe_name}"

    out_paths = []
    for ext in fmts:
        out_path = os.path.join(out_dir, f"{out_filename}.{ext}")
        plt.tight_layout(rect=[0, 0.06, 1, 1])
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
        out_paths.append(out_path)
        print(f"Saved: {out_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return out_paths


def plot_all_significant_pathways(
    gsea_df:        pd.DataFrame,
    assoc_df:       pd.DataFrame,
    padj_col:       str   = "p.adjust",
    padj_threshold: float = 0.05,
    **kwargs
) -> list:
    """
    Plot forest plots for all significant pathways in a GSEA result DataFrame.
    All kwargs are passed through to plot_pathway_forest().
    Returns flat list of all saved file paths.
    """
    sig = gsea_df[gsea_df[padj_col] < padj_threshold].copy()
    print(f"Plotting {len(sig)} significant pathways (FDR < {padj_threshold})...")
    paths = []
    for _, row in sig.iterrows():
        try:
            p = plot_pathway_forest(
                pathway_name = row["Description"],
                nes          = row["NES"],
                enrichment_p = row[padj_col],
                gsea_df      = gsea_df,
                assoc_df     = assoc_df,
                **kwargs
            )
            paths.extend(p)
        except Exception as e:
            print(f"  Skipped '{row['Description']}': {e}")
    return paths

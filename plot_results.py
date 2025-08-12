import argparse
import itertools as it
import matplotlib.ticker as mtick
import numpy as np
import os
import pandas as pd
from matplotlib.colors import to_rgba
from matplotlib import pyplot as plt

ENVIRONMENTS = ["simple_adversary", "simple_spread + tag", "cologne3", "ingolstadt7"]
ENVIRONMENT_NAMES = ["Physical Deception", "Cooperative Navigation",
                     "Cologne Corridor", "Ingolstadt Corridor"]
ALGORITHMS = ["IVIPER", "MAVIPER", "HYDRAVIPER"]
ALGORITHM_COLOURS = ["#F87005", "#1524F0", "#148761"]
ALGORITHM_MARKERS = ["^", "s", "o"]
ABLATIONS = ["- C-Q", "- TR-A", "- VR-UCB", "- TR-A - VR-UCB"]
ABLATION_COLOURS = ["#3C9F5D", "#65B659", "#8DCE54", "#EAAD00"]
SENSITIVITY_VARS = ["c", "split", "td"]
SENSITIVITY_NAMES = ["UCB Scaling Constant c", "Agent Clustering Strategy", "DT Depth"]

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("-d", dest="data_file", type=str, default="result_tracking.xlsx")
    parser.add_argument("-o", dest="out_dir", type=str, default="plots/")

    return parser.parse_args()

def load_sheet(data, index):
    sheet = data[f"Summary - {ENVIRONMENTS[index]}"]
    cutoff_row = sheet.iloc[:, 0].isna().idxmax()
    if cutoff_row > 0:
        sheet = sheet.iloc[:cutoff_row]

    return sheet

def perf_plot_helper(data, index, subplot, train_rollout, valid_rollout):
    sheet = load_sheet(data, index)

    plot = plt.subplot(subplot)
    plot.xaxis.set_visible(False)
    if index > 0:
        plot.yaxis.set_inverted(True)

    expert_row = sheet[sheet.iloc[:, 0] == "Expert"].iloc[0]
    expert_perf = expert_row["Avg"]
    expert_ci = expert_row["95% CI"]
    expert_bar = plt.bar(0, expert_perf, yerr=expert_ci, capsize=5, color="k")
    bars = [expert_bar]

    for i, alg in enumerate(ALGORITHMS):
        if alg == "HYDRAVIPER":
            labels = [f"{alg}({train_rollout[-1]},{valid_rollout[-1]})",
                      f"{alg}({train_rollout[0]},{valid_rollout[0]})"]
        else:
            labels = [f"{alg}({train_rollout[-1]},{valid_rollout[-1]})"]
        rows = sheet.iloc[:, 0].isin(labels)

        perf = np.array(sheet["Avg"].loc[rows], dtype=float)
        ci = np.array(sheet["95% CI"].loc[rows], dtype=float)

        colour = ALGORITHM_COLOURS[i]
        if len(perf) == 2:
            bar_hb = plt.bar(i+1, perf[0], yerr=ci[0], capsize=5, color=colour)
            bar_lb = plt.bar(i+2, perf[1], yerr=ci[1], capsize=5, color=colour,
                             alpha=0.5, hatch="/")
            bar_lb._hatch_color = to_rgba(ALGORITHM_COLOURS[i])
            bars.extend((bar_hb, bar_lb))
        else:
            bar_hb = plt.bar(i+1, perf[0], yerr=ci[0], capsize=5, color=colour)
            bars.append(bar_hb)

    plt.ylabel(sheet.columns[0])
    env_name = ENVIRONMENT_NAMES[index]
    plt.title(env_name)

    return bars

def perf_plot(data, path):
    plt.figure(figsize=(12, 4))

    bars = perf_plot_helper(data, index=0, subplot=142,
                            train_rollout=[500, 5000], valid_rollout=[1500, 5000])
    bars = perf_plot_helper(data, index=1, subplot=141,
                            train_rollout=[500, 5000], valid_rollout=[1500, 5000])
    bars = perf_plot_helper(data, index=2, subplot=143,
                            train_rollout=[100, 1000], valid_rollout=[100, 1000])
    bars = perf_plot_helper(data, index=3, subplot=144,
                            train_rollout=[100, 1000], valid_rollout=[100, 1000])

    algorithm_labels = ["Expert"] + ALGORITHMS + [f"{ALGORITHMS[-1]} (low budget)"]
    legend = plt.figlegend(bars, algorithm_labels, loc="lower center",
                           ncol=len(ALGORITHMS) + 2, bbox_to_anchor=(0.5, -0.1), framealpha=0.0)

    plt.tight_layout()
    plt.savefig(path, bbox_extra_artists=(legend,), bbox_inches="tight")
    plt.close()

def rollout_plot_helper(data, index, subplot, train_rollout, valid_rollout):
    sheet = load_sheet(data, index)
    lines = []

    # Train plot
    train_plot = plt.subplot(subplot)
    train_plot.xaxis.set_inverted(True)
    if index > 0:
        train_plot.yaxis.set_inverted(True)

    for i, alg in enumerate(ALGORITHMS):
        train_labels = [f"{alg}({t},{valid_rollout[-1]})" for t in train_rollout]
        train_rows = sheet.iloc[:, 0].isin(train_labels)

        n_rollouts = np.array(sheet["Total R#"].loc[train_rows], dtype=float)
        perf = np.array(sheet["Avg"].loc[train_rows], dtype=float)
        ci = np.array(sheet["95% CI"].loc[train_rows], dtype=float)

        colour = ALGORITHM_COLOURS[i]
        marker = ALGORITHM_MARKERS[i]
        line = plt.errorbar(n_rollouts, perf, yerr=ci, capsize=5, c=colour, marker=marker)

        lines.append(line)

    expert_row = sheet[sheet.iloc[:, 0] == "Expert"].iloc[0]
    expert_perf = expert_row["Avg"]
    expert_ci = expert_row["95% CI"]

    xlims = plt.xlim()
    line = plt.axhline(y=expert_perf, color="k", linestyle="--")
    lines.insert(0, line)
    plt.fill_between(xlims, [expert_perf - expert_ci] * 2, [expert_perf + expert_ci] * 2,
                     color="k", alpha=0.1)
    plt.xlim(xlims)

    intro_str = "" if index != 1 else "Training Rollouts\n\n"
    plt.ylabel(f"{intro_str}{sheet.columns[0]}")
    env_name = ENVIRONMENT_NAMES[index]
    plt.title(env_name)

    # Valid plot
    subplot += len(ENVIRONMENTS)
    valid_plot = plt.subplot(subplot, sharex=train_plot)
    if index > 0:
        valid_plot.yaxis.set_inverted(True)

    for i, alg in enumerate(ALGORITHMS):
        valid_labels = [f"{alg}({train_rollout[-1]},{v})" for v in valid_rollout]
        valid_rows = sheet.iloc[:, 0].isin(valid_labels)

        n_rollouts = np.array(sheet["Total R#"].loc[valid_rows], dtype=float)
        perf = np.array(sheet["Avg"].loc[valid_rows], dtype=float)
        ci = np.array(sheet["95% CI"].loc[valid_rows], dtype=float)

        colour = ALGORITHM_COLOURS[i]
        marker = ALGORITHM_MARKERS[i]
        plt.errorbar(n_rollouts, perf, yerr=ci, capsize=5, c=colour, marker=marker)

    xlims = plt.xlim()
    plt.axhline(y=expert_perf, color="k", linestyle="--")
    plt.fill_between(xlims, [expert_perf - expert_ci] * 2, [expert_perf + expert_ci] * 2,
                     color="k", alpha=0.1)
    plt.xlim(xlims)

    plt.xlabel("Total Rollout #")
    intro_str = "" if index != 1 else "Validation Rollouts\n\n"
    plt.ylabel(f"{intro_str}{sheet.columns[0]}")

    return lines

def rollout_plot(data, path):
    plt.figure(figsize=(12, 4))

    lines = rollout_plot_helper(data, index=0, subplot=242,
                                train_rollout=[500, 2500, 5000], valid_rollout=[1500, 2500, 5000])
    lines = rollout_plot_helper(data, index=1, subplot=241,
                                train_rollout=[500, 2500, 5000], valid_rollout=[1500, 2500, 5000])
    lines = rollout_plot_helper(data, index=2, subplot=243,
                                train_rollout=[100, 500, 1000], valid_rollout=[100, 500, 1000])
    lines = rollout_plot_helper(data, index=3, subplot=244,
                                train_rollout=[100, 500, 1000], valid_rollout=[100, 500, 1000])

    legend = plt.figlegend(lines, ["Expert"] + ALGORITHMS, loc="lower center",
                           ncol=len(ALGORITHMS) + 1, bbox_to_anchor=(0.5, -0.05), framealpha=0.0)
    plt.tight_layout()
    plt.savefig(path, bbox_extra_artists=(legend,), bbox_inches="tight")
    plt.close()

def ablation_plot(data, index, hb_str, lb_str, path):
    sheet = load_sheet(data, index)

    plt.figure(figsize=(5, 2.5))
    if index > 0:
        plt.gca().yaxis.set_inverted(True)

    offset = 1
    hb_labels = ([f"{a}{hb_str}" for a in ALGORITHMS] +
                 [f"{ALGORITHMS[-1]} {a} (HB)" for a in ABLATIONS])
    colours = ALGORITHM_COLOURS + ABLATION_COLOURS

    hb_x = np.arange(len(hb_labels), dtype=float)

    hb_rows = sheet.iloc[:, 0].isin(hb_labels)
    perf = np.array(sheet["Avg"].loc[hb_rows], dtype=float)
    ci = np.array(sheet["95% CI"].loc[hb_rows], dtype=float)
    plt.bar(hb_x, perf, yerr=ci, color=colours, error_kw=dict(capsize=5))

    lb_labels = [l.replace(hb_str, lb_str).replace("(HB)", "(LB)") for l in hb_labels]
    lb_x = hb_x.copy() + len(hb_labels) + offset

    lb_rows = sheet.iloc[:, 0].isin(lb_labels)
    perf = np.array(sheet["Avg"].loc[lb_rows], dtype=float)
    ci = np.array(sheet["95% CI"].loc[lb_rows], dtype=float)
    plt.bar(lb_x, perf, yerr=ci, color=colours, alpha=0.5, hatch="/", error_kw=dict(capsize=5))

    n_labels = len(hb_labels)
    plt.xticks([0.5 * n_labels, 1.5 * n_labels + offset], ["High Budget", "Low Budget"])
    plt.tick_params(axis="x", which="both", bottom=False, top=False)
    plt.ylabel(sheet.columns[0])

    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colours]
    labels_clean = [l.split("(")[0] for l in hb_labels]
    half_len = int(len(handles) // 2) + 1
    if index in [1, 2]:
        handles = handles[:half_len]
        labels_clean = labels_clean[:half_len]
    else:
        handles = handles[half_len:]
        labels_clean = labels_clean[half_len:]
    legend = plt.figlegend(handles, labels_clean, loc="lower center",
                           ncol=2, bbox_to_anchor=(0.5, -0.2), framealpha=0.0)

    plt.tight_layout()
    plt.savefig(path, bbox_extra_artists=(legend,), bbox_inches="tight")
    plt.close()

def sensitivity_plot(data, index, ub_str, path):
    sheet = load_sheet(data, index)
    offset = 1

    for i, variable in enumerate(SENSITIVITY_VARS):
        sensitivity_labels = [row for row in sheet.iloc[:, 0] if f"({variable}=" in row]
        if len(sensitivity_labels) == 0:
            continue
        use_base = (variable == "split")

        base_labels = set([s.split("(")[0] for s in sensitivity_labels])
        base_labels = [f"{alg}{ub_str}" for alg in base_labels] if use_base else []
        base_offset = len(base_labels) + offset

        if use_base:
            x = [offset] + (np.arange(len(sensitivity_labels)) + base_offset).tolist()
        else:
            x = np.arange(len(sensitivity_labels)).tolist()

        colours = [ALGORITHM_COLOURS[ALGORITHMS.index(alg.split("(")[0])]
                   for alg in base_labels] if use_base else []
        colours += [ABLATION_COLOURS[i] for _ in sensitivity_labels]

        base_rows = sheet.iloc[:, 0].isin(base_labels)
        sensitivity_rows = sheet.iloc[:, 0].isin(sensitivity_labels)
        perf = np.array(sheet["Avg"].loc[(base_rows | sensitivity_rows)], dtype=float)
        ci = np.array(sheet["95% CI"].loc[(base_rows | sensitivity_rows)], dtype=float)

        figsize = (5, 3) if use_base else (5, 2.5)
        plt.figure(figsize=figsize)
        if index > 0:
            plt.gca().yaxis.set_inverted(True)

        plt.bar(x, perf, yerr=ci, color=colours, error_kw=dict(capsize=5))

        rotation = 45 if use_base else 0
        ha = "right" if use_base else "center"
        plt.xticks(x, ([f"{l.split('(')[0]} HB" for l in base_labels] if use_base else []) +
                      [l.split("=")[1].split(")")[0] for l in sensitivity_labels],
                      rotation=rotation, ha=ha)
        plt.tick_params(axis="x", which="both", bottom=False, top=False)
        plt.ylabel(sheet.columns[0])

        plt.tight_layout()
        base_path, ext = os.path.splitext(path)
        plt.savefig(f"{base_path}_{variable}{ext}", bbox_inches="tight")
        plt.close()

def runtime_plot(sheet, out_dir):
    split_idx = list(sheet[sheet.iloc[:, 0].isna()].index + 1)
    split_idx = [0] + split_idx + [len(sheet.index) + 1]
    sheet_split = [sheet.iloc[split_idx[i]:split_idx[i+1] - 1] for i in range(len(split_idx)-2)]

    offset = 0.1
    num_splits = len(sheet_split)
    num_figs = len([l for l in sheet.columns if "Avg %" in str(l)]) // 2
    env_labels = [("CN", "PD"), ("CC", "IC")]

    rt_fig = [None for _ in range(num_figs)]
    rt_ax = [None for _ in range(num_figs)]
    pct_fig = [None for _ in range(num_figs)]
    pct_ax = [None for _ in range(num_figs)]
    rt_oa_fig = [None for _ in range(num_figs)]
    rt_oa_ax = [None for _ in range(num_figs)]
    for j in range(num_figs):
        rt_fig[j], rt_ax[j] = plt.subplots(figsize=(10, 6))
        pct_fig[j], pct_ax[j] = plt.subplots(figsize=(10, 6))
        rt_oa_fig[j], rt_oa_ax[j] = plt.subplots(figsize=(5, 3))

    bars = []
    for i, s in enumerate(sheet_split):
        pos_1 = -(num_splits - i - 0.5) * offset
        pos_2 = (i + 0.5) * offset

        if i > 0:
            sheet_split[i] = s.iloc[1:]
            sheet_split[i].columns = s.iloc[0]

        s = sheet_split[i].copy()
        rt_items = s.iloc[:, 0]
        x_1 = np.arange(len(rt_items)) + pos_1
        x_2 = np.arange(len(rt_items)) + pos_2

        avg = s["Avg"]
        avg_rt_1 = None
        ci_rt_1 = None
        avg_pct_1 = None
        ci_pct_1 = None
        if len(avg.shape) > 1:
            for j in range(avg.shape[1]):
                if j > 0:
                    s[f"Avg.{j}"] = s["Avg"].iloc[:, j].copy()
                    s[f"95% CI.{j}"] = s["95% CI"].iloc[:, j].copy()
                    s[f"Avg %.{j}"] = s["Avg %"].iloc[:, j].copy()
                    s[f"95% CI %.{j}"] = s["95% CI %"].iloc[:, j].copy()
            avg_rt_1 = s["Avg"].iloc[:, 0]
            ci_rt_1 = s["95% CI"].iloc[:, 0]
            avg_pct_1 = s["Avg %"].iloc[:, 0].iloc[:-1]
            ci_pct_1 = s["95% CI %"].iloc[:, 0].iloc[:-1]

        for j in range(num_figs):
            suf_1 = "" if j == 0 else ".2"
            avg_rt_1 = avg_rt_1 if avg_rt_1 is not None else s[f"Avg{suf_1}"]
            ci_rt_1 = ci_rt_1 if ci_rt_1 is not None else s[f"95% CI{suf_1}"]
            avg_pct_1 = avg_pct_1 if avg_pct_1 is not None else s[f"Avg %{suf_1}"].iloc[:-1]
            ci_pct_1 = ci_pct_1 if ci_pct_1 is not None else s[f"95% CI %{suf_1}"].iloc[:-1]

            bar = rt_ax[j].bar(x_1, avg_rt_1, yerr=ci_rt_1, width=offset,
                               color=ALGORITHM_COLOURS[i], error_kw=dict(capsize=5))
            if j == 0:
                bars.append(bar)
            rt_oa_ax[j].bar(i, avg_rt_1.iloc[-1], yerr=ci_rt_1.iloc[-1],
                            color=ALGORITHM_COLOURS[i], error_kw=dict(capsize=5))
            pct_ax[j].bar(x_1[:-1], avg_pct_1 * 100, yerr=ci_pct_1 * 100, width=offset,
                          color=ALGORITHM_COLOURS[i], error_kw=dict(capsize=5))

            suf_2 = ".1" if j == 0 else ".3"
            avg_rt_2 = s[f"Avg{suf_2}"]
            ci_rt_2 = s[f"95% CI{suf_2}"]
            avg_pct_2 = s[f"Avg %{suf_2}"].iloc[:-1]
            ci_pct_2 = s[f"95% CI %{suf_2}"].iloc[:-1]
            bar = rt_ax[j].bar(x_2, avg_rt_2, yerr=ci_rt_2, width=offset,
                               color=ALGORITHM_COLOURS[i], alpha=0.5, hatch="/",
                               error_kw=dict(capsize=5))
            for b in bar:
                b._hatch_color = to_rgba(ALGORITHM_COLOURS[i])
            if j == 0:
                bars.append(bar)
            bar = rt_oa_ax[j].bar(i + len(sheet_split), avg_rt_2.iloc[-1], yerr=ci_rt_2.iloc[-1],
                                  color=ALGORITHM_COLOURS[i], alpha=0.5, hatch="/",
                                  error_kw=dict(capsize=5))
            for b in bar:
                b._hatch_color = to_rgba(ALGORITHM_COLOURS[i])
            bar = pct_ax[j].bar(x_2[:-1], avg_pct_2 * 100, yerr=ci_pct_2 * 100, width=offset,
                                color=ALGORITHM_COLOURS[i], alpha=0.5, hatch="/",
                                error_kw=dict(capsize=5))
            for b in bar:
                b._hatch_color = to_rgba(ALGORITHM_COLOURS[i])

    for j in range(num_figs):
        rt_ax[j].set_xticks(ticks=np.arange(len(rt_items)), labels=rt_items,
                            rotation=30, ha="right")
        pct_ax[j].set_xticks(ticks=np.arange(len(rt_items)-1), labels=rt_items[:-1],
                             rotation=30, ha="right")

        rt_ax[j].set_ylabel("Runtime (seconds)")
        rt_ax[j].set_yscale("log")
        rt_oa_ax[j].set_ylabel("Runtime (seconds)")
        rt_oa_ax[j].set_yscale("log")
        pct_ax[j].yaxis.set_major_formatter(mtick.PercentFormatter())

        env_1, env_2 = env_labels[j]
        labels = list(it.chain.from_iterable([[f"{a} {env_1}", f"{a} {env_2}"]
                                              for a in ALGORITHMS]))
        rt_legend = rt_ax[j].legend(bars, labels, loc="lower center", ncol=len(ALGORITHMS),
                                    bbox_to_anchor=(0.5, -0.75), framealpha=0.0)
        pct_legend = pct_ax[j].legend(bars, labels, loc="lower center", ncol=len(ALGORITHMS),
                                      bbox_to_anchor=(0.5, -0.75), framealpha=0.0)
        oa_labels = ([f"{a} {env_1}" for a in ALGORITHMS] + [f"{a} {env_2}" for a in ALGORITHMS])
        rt_oa_ax[j].set_xticks(ticks=np.arange(len(oa_labels)), labels=oa_labels,
                               rotation=30, ha="right")

        suf_path = "mpe" if j == 0 else "tsc"

        rt_fig[j].tight_layout()
        rt_plot_path = os.path.join(out_dir, f"runtime_{suf_path}_absolute.pdf")
        rt_fig[j].savefig(rt_plot_path, bbox_extra_artists=(rt_legend,), bbox_inches="tight")

        rt_oa_fig[j].tight_layout()
        rt_oa_plot_path = os.path.join(out_dir, f"runtime_{suf_path}_overall.pdf")
        rt_oa_fig[j].savefig(rt_oa_plot_path, bbox_inches="tight")

        pct_fig[j].tight_layout()
        pct_plot_path = os.path.join(out_dir, f"runtime_{suf_path}_pct.pdf")
        pct_fig[j].savefig(pct_plot_path, bbox_extra_artists=(pct_legend,), bbox_inches="tight")

def main(args):
    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams["font.size"] = 14

    data_file = args.data_file
    sheet_names = [f"Summary - {n}" for n in ENVIRONMENTS] + ["Runtime"]
    loaded_data = pd.read_excel(data_file, sheet_name=sheet_names, header=0)

    if not os.path.exists(args.out_dir):
        os.makedirs(args.out_dir, exist_ok=True)

    # Performance plot
    perf_plot_path = os.path.join(args.out_dir, "perf.pdf")
    perf_plot(loaded_data, perf_plot_path)

    # Performance vs train/valid rollouts plot
    rollout_plot_path = os.path.join(args.out_dir, "rollouts.pdf")
    rollout_plot(loaded_data, rollout_plot_path)

    # Ablation plot per env
    ablation_plot_path = os.path.join(args.out_dir, "ablation_pd.pdf")
    ablation_plot(loaded_data, 0, "(5000,5000)", "(500,1500)", ablation_plot_path)
    ablation_plot_path = os.path.join(args.out_dir, "ablation_cn.pdf")
    ablation_plot(loaded_data, 1, "(5000,5000)", "(500,1500)", ablation_plot_path)
    ablation_plot_path = os.path.join(args.out_dir, "ablation_cc.pdf")
    ablation_plot(loaded_data, 2, "(1000,1000)", "(100,100)", ablation_plot_path)
    ablation_plot_path = os.path.join(args.out_dir, "ablation_ic.pdf")
    ablation_plot(loaded_data, 3, "(1000,1000)", "(100,100)", ablation_plot_path)

    # Sensitivity plot per env
    sensitivity_plot_path = os.path.join(args.out_dir, "sensitivity_pd.pdf")
    sensitivity_plot(loaded_data, 0, "(5000,5000)", sensitivity_plot_path)
    sensitivity_plot_path = os.path.join(args.out_dir, "sensitivity_cn.pdf")
    sensitivity_plot(loaded_data, 1, "(5000,5000)", sensitivity_plot_path)
    sensitivity_plot_path = os.path.join(args.out_dir, "sensitivity_cc.pdf")
    sensitivity_plot(loaded_data, 2, "(1000,1000)", sensitivity_plot_path)
    sensitivity_plot_path = os.path.join(args.out_dir, "sensitivity_ic.pdf")
    sensitivity_plot(loaded_data, 3, "(1000,1000)", sensitivity_plot_path)

    # Runtime plot
    runtime_plot(loaded_data["Runtime"], args.out_dir)

if __name__ == "__main__":
    args = parse_args()
    main(args)
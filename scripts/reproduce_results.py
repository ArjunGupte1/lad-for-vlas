#!/usr/bin/env python3
"""Regenerate the paper from saved metrics, without model loading or network access."""
from __future__ import annotations
import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np
from result_statistics import analyze_group, METRICS

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('LIBERO_PERM_ROOT', str(ROOT / 'third_party/metric_snapshot'))
sys.path.insert(0, str(ROOT / 'preference_pipeline'))
from perm_pipeline.evaluation_scoring import calibrate, score_row, summarize, report_group
from perm_pipeline.storage import fingerprint
from perm_pipeline.configuration import split_for
from perm_pipeline.pairwise import fit_thresholds, metric_pairs, requests

MODES = {'pi05-libero-english': 'Base pi0.5 + English',
         'fpl-english': 'Frozen FPL + English',
         'distilled-english': 'English-distilled BC',
         'fpl-numeric-p05p95': 'FPL numeric P5/P95'}
GROUPS = ['overall', 'single', 'multi_nonconflicting', 'multi_conflicting']


def load(path):
    """Read JSON or JSONL according to its suffix."""
    if path.suffix == '.jsonl':
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return json.loads(path.read_text())


def save(path, value):
    """Write a deterministic, finite JSON artifact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')


def verify_artifacts():
    """Fail on missing or changed recorded inputs rather than reporting stale results."""
    provenance = load(ROOT / 'artifacts/provenance.json')
    for relative, digest in provenance['sha256'].items():
        path = ROOT / 'artifacts' / relative
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f'Artifact checksum mismatch: {relative}')


def write_csv(path, rows):
    """Write a nonempty list of uniform records."""
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(output):
    """Recalibrate from expert rows and score every model using exactly the same anchors."""
    train = ROOT / 'artifacts/training'
    evaluation = ROOT / 'artifacts/evaluation'
    cases = load(evaluation / 'set/manifest.jsonl')
    eval_config = load(evaluation / 'set/config.json')
    cfg = load(train / 'config.json')
    training = load(train / 'generation/trajectories.jsonl')
    settings = load(evaluation / 'reporting_config.json')
    settings['anchor_mode'] = 'single_axis'
    calibration = calibrate(cfg, training, cases, settings)
    recorded = load(evaluation / 'calibration_single_axis.json')
    if calibration['requests'] != recorded['requests']:
        raise ValueError('Rebuilt anchors differ from the reported shared-axis anchors')
    save(output / 'calibration.json', calibration)
    summaries, all_rows, table = {}, {}, []
    for mode, label in MODES.items():
        receipt = load(evaluation / mode / 'config.json')
        rows = load(evaluation / mode / 'raw.jsonl')
        if receipt['eval_hash'] != fingerprint(cases) or receipt['eval_config_hash'] != fingerprint(eval_config):
            raise ValueError(f'Evaluation input mismatch: {mode}')
        expected = {r['eval_id']: r for r in cases}
        if len(rows) != len(cases) or len({r['eval_id'] for r in rows}) != len(cases):
            raise ValueError(f'Missing or duplicate evaluation cases: {mode}')
        for row in rows:
            if any(row[k] != v for k, v in expected[row['eval_id']].items()):
                raise ValueError(f'Frozen-case mismatch: {mode}/{row["eval_id"]}')
        summaries[mode] = {}
        for continuous in [False, True]:
            name = 'continuous' if continuous else 'discrete'
            scored = [score_row(row, calibration, continuous) for row in rows]
            stats = summarize(scored, cases, settings['conflicts'], continuous)
            if stats['missing'] or stats['groups']['overall']['missing_success_metrics']:
                raise ValueError(f'Incomplete scores: {mode}')
            save(output / mode / (name + '.json'), stats)
            summaries[mode][name] = stats
            if continuous:
                all_rows[mode] = scored
                target = output / mode / 'scored.jsonl'
                target.write_text(''.join(json.dumps(r, allow_nan=False) + '\n' for r in scored))
    uncertainty, state_rows, paired = [], [], []
    for group in GROUPS:
        selected = {mode: [r for r in rows if group == 'overall' or
                          report_group(r, settings['conflicts']) == group]
                    for mode, rows in all_rows.items()}
        estimates, states, tests = analyze_group(selected, group)
        uncertainty.extend(estimates)
        state_rows.extend(states)
        paired.extend(tests)
        lookup = {(r['mode'], r['metric']): r for r in estimates}
        for mode in MODES:
            stats = summaries[mode]['continuous']['groups'][group]
            record = dict(mode=mode, group=group, episodes=stats['completed'],
                          successes=stats['successes'], n_starts=lookup[mode, 'task_percent']['n'])
            for metric in METRICS:
                item = lookup[mode, metric]
                record[metric] = item['mean']
                for field in ('se', 'se_low', 'se_high', 'ci95_low', 'ci95_high'):
                    record[metric + '_' + field] = item[field]
            table.append(record)
    write_csv(output / 'summary.csv', table)
    write_csv(output / 'state_metrics.csv', state_rows)
    write_csv(output / 'paired_tests.csv', paired)
    save(output / 'uncertainty.json', dict(unit='mission/start average', error_bars='one standard error',
         primary_metric='discrete_mean', secondary_metric='continuous_mean', estimates=uncertainty))
    save(output / 'paired_tests.json', dict(alternative='two-sided', alpha=.05,
         correction='Holm within each group and metric (six policy pairs)', comparisons=paired))
    # All 26 exact requests, for auditing and regrouping without inference.
    combos = []
    for request in sorted({r['request_id'] for r in cases}):
        case = next(r for r in cases if r['request_id'] == request)
        record = {'request': ', '.join(p['axis'] + ':' + p['direction'] for p in case['preferences'])}
        estimates, _, _ = analyze_group(
            {mode: [r for r in rows if r['request_id'] == request] for mode, rows in all_rows.items()}, request, compare=False)
        for item in estimates:
            if item['metric'] in ('task_percent', 'discrete_mean', 'continuous_mean'):
                key = item['mode'] + '/' + item['metric']
                record[key] = item['mean']
                record[key + '_se'] = item['se']
        combos.append(record)
    with (output / 'combinations.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(combos[0])); writer.writeheader(); writer.writerows(combos)
    save(output / 'summary.json', summaries)
    return table, training, cfg


def dataset_statistics(training, cfg, output):
    """Compute dataset counts and label counts from expert metrics, not DPO exports."""
    thresholds = fit_thresholds(training, cfg)
    counts, ties, wins, splits = Counter(), Counter(), Counter(), Counter()
    dpo = Counter()
    for mission, start, a, b, labels, gaps in metric_pairs(training, cfg, thresholds, counts):
        splits[split_for(mission + ':' + start, cfg['seed'], [.8, .1, .1])] += 1
        for axis, value in labels.items():
            (ties if value == .5 else wins)[axis] += 1
        for prefs, label, _ in requests(labels):
            dpo['ties' if label == .5 else 'decisive'] += 1
    metrics = {axis: dict(zip(['min', 'p16', 'median', 'p84', 'max'],
               np.percentile([r['raw_metrics'][axis] for r in training], [0,16,50,84,100]).tolist()))
               for axis in ['speed', 'acceleration', 'height']}
    result = dict(episodes=len(training), by_start=dict(Counter(r['start_id'] for r in training)),
                  pairs=dict(counts), pair_splits=dict(splits), axis_ties=dict(ties), axis_decisive=dict(wins),
                  dpo=dict(dpo), metrics=metrics, thresholds=thresholds['thresholds'])
    save(output / 'dataset.json', result)
    return result


def figures_and_tables(table, dataset, output):
    """Produce vector figures and LaTeX tables directly from calculated values."""
    os.environ.setdefault('MPLCONFIGDIR', str(output / '.matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    generated = ROOT / 'report/generated'; generated.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size': 9, 'pdf.fonttype':42, 'axes.spines.top':False, 'axes.spines.right':False})
    rows = {(r['mode'],r['group']): r for r in table}
    def mean_se(row, metric):
        return f"${row[metric]:.2f} \\pm {row[metric + '_se']:.2f}$"

    def latex_table(filename, header, lines, columns):
        text = '\\begin{tabular}{' + columns + '}\\toprule\n' + header + r'\\\midrule' + '\n'
        (generated / filename).write_text(text + '\n'.join(lines) + '\n' + r'\bottomrule\end{tabular}' + '\n')

    lines = []
    for mode, name in MODES.items():
        row = rows[mode, 'overall']
        label = name.replace('pi0.5', r'$\pi_{0.5}$')
        lines.append(label + ' & ' + ' & '.join(mean_se(row, metric) for metric in
                     ('task_percent', 'discrete_mean', 'continuous_mean')) + r'\\')
    latex_table('overall.tex', r'Policy/interface & Task (\%) & Discrete & Cont. (check)', lines, 'lrrr')
    group_names = dict(overall='Overall', single='Single', multi_nonconflicting='Multi', multi_conflicting='Conflicting')
    lines = []
    for group in GROUPS[1:]:
        for index, (mode, name) in enumerate(MODES.items()):
            row = rows[mode, group]
            label = name.replace('pi0.5', r'$\pi_{0.5}$')
            lines.append((group_names[group] if index == 0 else '') + ' & ' + label + ' & ' +
                         mean_se(row, 'task_percent') + ' & ' + mean_se(row, 'discrete_mean') + r'\\')
        if group != GROUPS[-1]: lines.append(r'\midrule')
    latex_table('groups.tex', r'Group & Policy/interface & Task (\%) & Discrete', lines, 'llrr')
    comparisons = load(output / 'paired_tests.json')['comparisons']
    lines = []
    for group in GROUPS:
        cells = []
        for metric in ('discrete_mean', 'task_percent'):
            test = next(r for r in comparisons if r['group'] == group and r['metric'] == metric
                        and r['mode_a'] == 'fpl-english' and r['mode_b'] == 'distilled-english')
            delta = f"${-test['mean']:.2f} \\pm {test['se']:.2f}$"
            pvalue = test['p_holm']
            ptext = '--' if pvalue is None else ('$<0.001$' if pvalue < .001 else f'{pvalue:.3f}')
            cells.extend([delta, ptext])
        lines.append(group_names[group] + ' & ' + ' & '.join(cells) + r'\\')
    latex_table('paired.tex', r'Group & $\Delta$ discrete & $p_{\rm Holm}$ & $\Delta$ task & $p_{\rm Holm}$', lines, 'lrrrr')
    rm=load(ROOT/'artifacts/training/reward_model_recorded.json')
    rm_lines=[r'\begin{tabular}{lrrrrr}\toprule Split & Pairs & Loss & Speed & Acceleration & Height\\\midrule']
    for r in rm['rows']:
        rm_lines.append(f"{r['split'].capitalize()} & {r['pairs']:,} & {r['loss']:.3f} & {r['speed']:.3f} & {r['acceleration']:.3f} & {r['height']:.3f} " + r'\\')
    rm_lines.append(r'\bottomrule\end{tabular}')
    (generated/'reward_model.tex').write_text('\n'.join(rm_lines)+'\n')
    fig, axs = plt.subplots(1,2,figsize=(6.6,2.55),sharey=True)
    colors=['#9aa4b2','#4c78a8','#f2994a','#167d7f']
    x=np.arange(3)
    for j,(metric,title) in enumerate([('discrete_mean','Discrete satisfaction (primary)'),('task_percent','Task success')]):
        for i,(mode,name) in enumerate(MODES.items()):
            vals=[rows[mode,g][metric] for g in GROUPS[1:]]
            errors=[rows[mode,g][metric + '_se'] for g in GROUPS[1:]]
            axs[j].bar(x+(i-1.5)*.19,vals,.18,yerr=errors,capsize=2,label=name,color=colors[i],error_kw={'elinewidth':.8})
        axs[j].set_title(title);axs[j].set_xticks(x,['Single','Multi','Conflicting']);axs[j].set_ylim(0,105)
        axs[j].grid(axis='y',alpha=.2);axs[j].set_axisbelow(True)
    axs[0].set_ylabel('Mean ± SE (0–100)')
    fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=2,fontsize=8,frameon=False)
    fig.tight_layout(rect=[0,.19,1,1]);fig.savefig(generated/'scores.pdf',bbox_inches='tight');plt.close(fig)
    from matplotlib.patches import FancyBboxPatch
    fig,ax=plt.subplots(figsize=(6.6,1.05));ax.axis('off')
    steps=['Matched starts\n64 grid conditions','Raw metrics\nPair labels + text','Numerical FPL\nEnglish BC student','Fixed eval cases\nShared axis anchors']
    for i,text in enumerate(steps):
        center=.125+i*.25
        ax.add_patch(FancyBboxPatch((center-.105,.23),.21,.54,boxstyle='round,pad=.005',facecolor='#edf4f7',edgecolor='#4c78a8'))
        ax.text(center,.5,text,ha='center',va='center',fontsize=8.5)
        if i<3:ax.annotate('',xy=(center+.14,.5),xytext=(center+.113,.5),arrowprops=dict(arrowstyle='->',color='#374151'))
    fig.savefig(generated/'pipeline.pdf',bbox_inches='tight');plt.close(fig)


def main():
    """Regenerate scores, tables, and figures from the recorded artifacts."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'results')
    args=parser.parse_args();verify_artifacts();args.output.mkdir(parents=True,exist_ok=True)
    table, training, cfg=evaluate(args.output)
    dataset=dataset_statistics(training,cfg,args.output)
    figures_and_tables(table,dataset,args.output)
    for row in table:
        if row['group']=='overall':print(row['mode'], f"task={row['task_percent']:.2f}, discrete={row['discrete_mean']:.2f}, continuous={row['continuous_mean']:.2f}")
    print('CPU-only results:',args.output)

if __name__=='__main__':main()

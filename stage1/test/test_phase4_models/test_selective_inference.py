#!/usr/bin/env python3
"""Cache-only Geometry-first inference ablation for MViTv2-S.

A window is skipped ONLY when its entire time interval plus a guard on both
ends is contained in one geometry-anchored clip. Geometry is computed before
model inference; ground truth is used only for evaluation and simulated loss.
NaN marks skipped scores (not negative predictions). No threshold retuning.
"""
import argparse
import csv
from datetime import datetime
from pathlib import Path
import numpy as np
import test_action_models as bench
from test_frame_level_actions import prepare_run

NAME = 'mvit-v2-s'
GUARDS = (0., .25, .5, .75, 1.)


def skip_mask(geometry, guard):
    """Never combine adjacent anchors into a larger skip interval."""
    skip = np.zeros(len(bench.windows), dtype=bool)
    for event in geometry:
        anchor = event['closest_timestamp']
        start = max(0., anchor - bench.GEOMETRY_PRE_SECONDS)
        end = min(bench.last_timestamp, anchor + bench.GEOMETRY_POST_SECONDS)
        skip |= ((bench.window_starts - guard >= start - 1e-9)
                 & (bench.window_ends + guard <= end + 1e-9))
    return skip


def scenarios():
    yield 'normal', 'normal', bench.geometry_events
    yield 'no_geometry', 'complete', []
    for ratio in (.25, .5, .75):
        for seed in bench.RANDOM_SEEDS:
            d = bench.randomly_remove_observations(bench.original_distances, ratio, seed)
            yield f'random_{ratio}_{seed}', f'random_{ratio}', bench.generate_geometry_events_from_distances(d)
    for shot in bench.ground_truth:
        d = bench.original_distances.copy()
        d[(bench.frame_times >= shot['start_time']) & (bench.frame_times <= shot['end_time'])] = np.nan
        yield f"targeted_{shot['shot_id']}", 'targeted', bench.generate_geometry_events_from_distances(d)


def missed(result, mode):
    return {s['shot_id'] for s in result[mode + '_evaluation']['missed_shots']}


def compare(base, trial):
    b = {s['shot_id']: s['coverage'] for s in base['clip_coverage']['shots']}
    t = {s['shot_id']: s['coverage'] for s in trial['clip_coverage']['shots']}
    return {
        'new_strict_misses': sorted(missed(trial, 'strict') - missed(base, 'strict')),
        'new_tolerant_misses': sorted(missed(trial, 'tolerant') - missed(base, 'tolerant')),
        'lost_full_coverage': sorted(k for k in b if b[k] >= 1-1e-9 and t[k] < 1-1e-9),
        'new_missing_clips': sorted(k for k in b if b[k] > 0 and t[k] == 0),
        'reduced_coverage': sorted(k for k in b if t[k] < b[k]-1e-9),
    }


def compact(result):
    return {k: v for k, v in result.items() if k not in ('candidates','strict_evaluation','tolerant_evaluation','clip_coverage')}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[3])
    p.add_argument('--video', default='session_01.mp4')
    for name in ('run-dir','timeline','tracking','annotations','output-dir'):
        p.add_argument('--'+name, type=Path)
    args = p.parse_args()
    original, timeline = prepare_run(args)
    scores = np.asarray(timeline['scores'][NAME], dtype=float)
    valid = np.isfinite(scores)
    assert np.array_equal(valid, bench.common_mask)
    th = original['models'][NAME]['selected_threshold']
    if not np.isfinite(th): raise ValueError('Missing baseline threshold')
    out = args.output_dir or Path(__file__).resolve().parent/'selective_outputs'/Path(args.video).stem/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True, exist_ok=False)
    cases = list(scenarios())
    baselines = {name: bench.run_evaluation(scores, geom, th) for name, _, geom in cases}
    assert baselines['normal'] == original['models'][NAME]['hybrid'], 'Baseline regression mismatch'
    rows, detail = [], []
    for guard in GUARDS:
        trials = []
        for name, family, geom in cases:
            skip = skip_mask(geom, guard) & valid
            filtered = scores.copy(); filtered[skip] = np.nan
            res = bench.run_evaluation(filtered, geom, th)
            regressions = compare(baselines[name], res)
            trial = dict(case=name, family=family, skipped=int(skip.sum()),
                         inferred=int(np.isfinite(filtered).sum()), skipped_fraction=float(skip.sum()/valid.sum()),
                         baseline=compact(baselines[name]), selective=compact(res), regressions=regressions)
            if name == 'normal':
                trial.update(skipped_window_ids=[w['window_id'] for w, x in zip(bench.windows, skip) if x],
                             candidates=res['candidates'], clip_coverage=res['clip_coverage'])
            if name == 'no_geometry':
                assert not skip.any() and res == baselines[name]
            trials.append(trial)
        normal = trials[0]
        row = dict(guard_seconds=guard, normal_skipped=normal['skipped'], normal_inferred=normal['inferred'],
                   normal_saving_fraction=normal['skipped_fraction'], normal_candidates=normal['selective']['candidate_count'],
                   normal_fp=normal['selective']['fp'], normal_full_coverage=normal['selective']['full_coverage'],
                   normal_strict_recall=normal['selective']['strict_recall'], normal_tolerant_recall=normal['selective']['tolerant_recall'])
        for key in normal['regressions']:
            row[key+'_trials'] = sum(bool(t['regressions'][key]) for t in trials)
        row['max_fp_increase'] = max(t['selective']['fp']-t['baseline']['fp'] for t in trials)
        row['mean_fp_change'] = float(np.mean([t['selective']['fp']-t['baseline']['fp'] for t in trials]))
        row['passes_conservative_check'] = all(row[k+'_trials']==0 for k in normal['regressions']) and row['max_fp_increase']<=0
        rows.append(row); detail.append(dict(summary=row,trials=trials))
        print(f"guard={guard:.2f}s | skip {row['normal_skipped']}/{valid.sum()} | candidates {row['normal_candidates']} | strict/tolerant regressions {row['new_strict_misses_trials']}/{row['new_tolerant_misses_trials']} | coverage regressions {row['reduced_coverage_trials']}",flush=True)
    eligible = [r for r in rows if r['passes_conservative_check'] and r['normal_skipped']>0]
    selected = max(eligible,key=lambda r:r['normal_skipped']) if eligible else None
    bench.save_json(out/'selective_comparison.json',dict(metadata=bench.metadata,provenance=original['provenance'],source_run=str(args.run_dir),threshold=th,scope='development cache-only; not measured latency',policy='entire window plus guard contained in one geometry clip',num_cases=len(cases),num_available_windows=int(valid.sum()),selected=selected,configurations=detail))
    with (out/'selective_comparison.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(len(GUARDS)+1,1,sharex=True,figsize=(18,11),constrained_layout=True)
    axes[0].plot(bench.times,scores);axes[0].axhline(th,ls='--');axes[0].set_title('Exhaustive MViTv2-S')
    for ax,guard,row in zip(axes[1:],GUARDS,rows):
        skip=skip_mask(bench.geometry_events,guard)&valid
        filtered=scores.copy();filtered[skip]=np.nan
        ax.plot(bench.times,filtered);ax.scatter(bench.times[skip],scores[skip],s=5,c='tab:orange',label='Skipped (cached for analysis only)');ax.axhline(th,ls='--');ax.set_title(f"Guard {guard}s | skip {row['normal_skipped']} | {row['normal_candidates']} candidates");ax.legend(loc='upper right')
    for ax in axes:
        for s in bench.ground_truth:ax.axvspan(s['start_time'],s['end_time'],color='tab:green',alpha=.1)
        ax.set_ylim(-.02,1.05)
    axes[-1].set_xlabel('Time (seconds)');fig.savefig(out/'selective_timeline.png',dpi=120);plt.close(fig)
    print('Selected:',selected if selected else 'None: keep exhaustive inference')
    print('Saved:',out)


if __name__=='__main__':main()

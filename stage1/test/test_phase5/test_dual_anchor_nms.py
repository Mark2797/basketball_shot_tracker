"""Development-only Phase 5C single/dual-anchor NMS comparison. No holdout reads, inference or production mutations."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from datetime import datetime, time, timedelta
from pathlib import Path

DEV = ('session_01', 'session_01-2', 'session_02')
HELD_OUT = ('session_02-2', 'session_03', 'session_03-2')
INTERVALS = (.25, .50, .75, 1.0)
PHYSICAL_ANCHORS = ('release', 'keyframe')
ANCHORS = (*PHYSICAL_ANCHORS, 'dual')
POLICIES = ('supported_only', 'supported_suppresses_fallback')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def csv_write(path, rows, fields=()):
    fields = list(dict.fromkeys([*fields, *(k for row in rows for k in row)]))
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def unique_index(rows, key):
    result = {s[key]: s for s in rows}
    require(len(result) == len(rows), f'Duplicate {key}')
    return result


def anchor_time(s, anchor):
    return float(s[anchor]['source_timestamp'])


def supported(s, anchor):
    # Use actual reliability plus raw fit and selected method, never proxy timestamps
    # as high-quality evidence. A takeoff fit with uncertain release is not supported.
    methods = ('bbox_change_point', 'wrist_change_point') if anchor == 'release' else (
        'combined_change_point', 'bbox_change_point', 'ankle_change_point')
    fit = 'raw_release_fit' if anchor == 'release' else 'raw_takeoff_fit'
    return (s[anchor+'_reliability'] == 'supported' and s[anchor+'_method'] in methods
            and s[fit] is True)


def rank(s, anchor):
    # Keep the original single-anchor ranking exactly. Dual: any support first,
    # then prefer a supported release and supported takeoff (both outrank one).
    # Clip length is only a tie-breaker, not proof of outcome coverage.
    primary = any(supported(s, a) for a in PHYSICAL_ANCHORS) if anchor == 'dual' else supported(s, anchor)
    return (int(primary), int(supported(s, 'release')),
            int(supported(s, 'keyframe')), int(s['ground_contact_point'] is not None),
            int(s['source'] == 'both'), s['clip_end_time']-s['clip_start_time'], -s['shot_id'])


def shared_clip_support(a, b, anchor):
    # Both candidate anchors must be in the intersection of the two half-open clips.
    lo = max(a['clip_start_time'], b['clip_start_time'])
    hi = min(a['clip_end_time'], b['clip_end_time'])
    return all(lo <= anchor_time(s, anchor) < hi for s in (a,b))


def suppressible(keeper, other, anchor, interval, policy):
    return (supported(keeper, anchor)
            and (policy == 'supported_suppresses_fallback' or supported(other, anchor))
            and abs(anchor_time(keeper, anchor)-anchor_time(other, anchor)) < interval
            and shared_clip_support(keeper, other, anchor))


def eligible_anchors(keeper, other, anchor, interval, policy):
    # OR, not AND: each physical anchor must independently pass all checks.
    # Never combine reliability from one anchor with distance from another.
    choices = PHYSICAL_ANCHORS if anchor == 'dual' else (anchor,)
    return tuple(a for a in choices if suppressible(keeper, other, a, interval, policy))


def nms(shots, anchor, interval, policy):
    require(anchor in ANCHORS and policy in POLICIES and interval > 0, 'Invalid configuration')
    kept, removed = [], []
    for shot in sorted(shots, key=lambda s:rank(s,anchor), reverse=True):
        conflicts = [(k, eligible_anchors(k,shot,anchor,interval,policy)) for k in kept]
        conflicts = [(k, triggers) for k, triggers in conflicts if triggers]
        if conflicts:
            # Higher-ranked keeper first; never suppress using an already removed shot.
            keeper, triggers = conflicts[0]
            # For legacy scalar fields use release first when both pass.
            # Both triggers and gaps remain visible for auditing.
            trigger = triggers[0]
            removed.append(dict(shot_id=shot['shot_id'], kept_shot_id=keeper['shot_id'],
                                candidate_id=shot['candidate_id'], kept_candidate_id=keeper['candidate_id'],
                                anchor=anchor, interval_s=interval, policy=policy,
                                trigger_anchor=trigger, eligible_anchors=';'.join(triggers),
                                anchor_gap_s=abs(anchor_time(keeper,trigger)-anchor_time(shot,trigger)),
                                release_gap_s=abs(anchor_time(keeper,'release')-anchor_time(shot,'release')),
                                keyframe_gap_s=abs(anchor_time(keeper,'keyframe')-anchor_time(shot,'keyframe')),
                                kept_anchor_supported=supported(keeper,trigger),
                                removed_anchor_supported=supported(shot,trigger),
                                kept_anchor_time=anchor_time(keeper,trigger), removed_anchor_time=anchor_time(shot,trigger),
                                kept_release_supported=supported(keeper,'release'), removed_release_supported=supported(shot,'release'),
                                kept_takeoff_supported=supported(keeper,'keyframe'), removed_takeoff_supported=supported(shot,'keyframe'),
                                kept_release_method=keeper['release_method'], removed_release_method=shot['release_method'],
                                kept_keyframe_method=keeper['keyframe_method'], removed_keyframe_method=shot['keyframe_method'],
                                kept_source=keeper['source'], removed_source=shot['source'],
                                kept_clip_start=keeper['clip_start_time'], kept_clip_end=keeper['clip_end_time'],
                                removed_clip_start=shot['clip_start_time'], removed_clip_end=shot['clip_end_time'],
                                clip_union_start=min(keeper['clip_start_time'],shot['clip_start_time']),
                                clip_union_end=max(keeper['clip_end_time'],shot['clip_end_time']),
                                reason='supported_anchor_within_interval_and_shared_clip'))
        else:
            kept.append(shot)
    kept.sort(key=lambda s:s['shot_id'])
    require(len(kept)+len(removed)==len(shots), 'NMS partition mismatch')
    return kept, removed


def load_session(root, raw, session, skip_hash=False):
    require(session in DEV, f'Holdout or unknown session blocked: {session}')
    base = root/session
    paths = {'candidates':base/'stage1_intermediate/shot_candidates.json',
             'keyframes':base/'stage1_intermediate/keyframes/keyframe_summary.json',
             'manifest':base/'stage1_output/stage1_manifest.json'}
    c,k,m = (load(paths[x]) for x in ('candidates','keyframes','manifest'))
    require(c['metadata']==k['metadata']==m['metadata'], f'{session}: source metadata mismatch')
    name=m['metadata']['source_video']
    require(name == session+'.mp4', f'{session}: source filename mismatch: {name}')
    require(m['schema_version']=='1.0' and k['schema_version']=='1.0', 'Unexpected schema version')
    require(k['configuration']['bic_policy'] in ('hard', 'hard_hard') or
            k['configuration']['bic_policy']=={'release':'hard','takeoff':'hard'}, 'Expected Hard–Hard configuration')
    if not skip_hash:
        require(sha256(raw/name)==m['source_sha256'], f'{session}: raw source SHA-256 mismatch; rerun after renaming')
    ci=unique_index(c['candidates'],'event_id'); ki=unique_index(k['shots'],'shot_id'); mi=unique_index(m['shots'],'shot_id')
    require(set(ki)==set(mi), f'{session}: shot ID mismatch')
    require(len(ci)==len(mi)==m['summary']['shots']==k['summary']['shots'], f'{session}: counts differ')
    require({s['candidate_id'] for s in mi.values()}==set(ci), f'{session}: candidate IDs differ')
    shots=[]
    for sid,s in sorted(mi.items()):
        q=ki[sid]; p=ci[s['candidate_id']]
        for field in ('candidate_id','release','keyframe','ground_contact_point','release_method',
                      'keyframe_method','release_reliability','keyframe_reliability','localization_status'):
            require(s[field]==q[field], f'{session}:{sid}: {field} mismatch')
        for field in ('source','peak_time','clip_start_time','clip_end_time'):
            require(s[field]==p[field], f'{session}:{sid}: candidate {field} mismatch')
        for anchor in PHYSICAL_ANCHORS:
            t=anchor_time(s,anchor)
            require(math.isfinite(t) and s['clip_start_time']<=t<s['clip_end_time'],f'{session}:{sid}: anchor outside clip')
            require(s['first_source_frame_id']<=s[anchor]['source_frame_id']<=s['last_source_frame_id'],f'{session}:{sid}: anchor frame outside clip')
        shots.append(dict(s,raw_release_fit=q['raw_release_fit'],raw_takeoff_fit=q['raw_takeoff_fit'],
                          geometry_event_id=p['geometry_event_id'],action_partition_ids=p['action_partition_ids']))
    identity=dict(session=session,metadata=m['metadata'],source_sha256=m['source_sha256'],source_hash_verified=not skip_hash,
                  input_sha256={x:sha256(path) for x,path in paths.items()})
    return shots,identity


def seconds(v):
    if isinstance(v,time): return v.hour*3600+v.minute*60+v.second+v.microsecond/1e6
    if isinstance(v,timedelta): return v.total_seconds()
    if isinstance(v,(float,int)) and not isinstance(v,bool): return float(v)
    if isinstance(v,str):
        p=v.strip().split(':')
        if len(p) in (2,3): return sum(float(x)*60**i for i,x in enumerate(reversed(p)))
    raise ValueError(f'Unsupported annotation time: {v!r}')


def read_intervals(path,duration):
    from openpyxl import load_workbook
    book=load_workbook(path,read_only=True,data_only=True)
    try: rows=list(book.active.values)
    finally: book.close()
    require(bool(rows) and rows[0][:3]==('Start Time','End Time','Make/Miss'),f'Unexpected header in {path.name}')
    gt=[]
    for row in rows[1:]:
        if all(v is None for v in row): continue
        a,b=map(seconds,row[:2]); outcome=str(row[2]).strip().lower()
        require(math.isfinite(a) and math.isfinite(b) and 0<=a<b and (duration is None or b<=duration+1e-6) and outcome in ('make','miss'),f'Invalid annotation: {row}')
        gt.append(dict(shot_id=len(gt)+1,start_time=a,end_time=b,outcome=outcome))
    require(bool(gt),'Empty workbook is not verified zero-shot ground truth')
    return gt


def match(shots,gt,reference,tolerance):
    def t(s): return s['peak_time'] if reference=='peak' else anchor_time(s,reference)
    ordered=sorted(shots,key=lambda s:(t(s),s['shot_id']))
    adj={s['shot_id']:[g['shot_id'] for g in gt if g['start_time']-tolerance<=t(s)<=g['end_time']+tolerance] for s in ordered}
    owner={}
    def augment(sid,seen):
        for gid in adj[sid]:
            if gid in seen: continue
            seen.add(gid)
            if gid not in owner or augment(owner[gid],seen):
                owner[gid]=sid; return True
        return False
    for s in ordered: augment(s['shot_id'],set())
    tp=len(owner); fp=len(shots)-tp; fn=len(gt)-tp
    return dict(tp=tp,fp=fp,fn=fn,precision=tp/(tp+fp) if tp+fp else None,
                recall=tp/(tp+fn) if tp+fn else None,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
                pairs=[dict(shot_id=sid,annotation_id=gid) for gid,sid in sorted(owner.items())],
                missed_annotations=[g['shot_id'] for g in gt if g['shot_id'] not in owner],
                fp_shots=[s['shot_id'] for s in ordered if s['shot_id'] not in owner.values()])


def evaluate(shots,gt):
    if gt is None: return None
    d={ref+'_'+mode:match(shots,gt,ref,tol) for ref in ('peak','release') for mode,tol in [('strict',0),('tolerant',.5)]}
    d['fully_covered_ids']=[g['shot_id'] for g in gt if any(s['clip_start_time']<=g['start_time'] and s['clip_end_time']>=g['end_time'] for s in shots)]
    d['matched_full_coverage_ids']=[p['annotation_id'] for p in d['release_tolerant']['pairs'] if any(s['shot_id']==p['shot_id'] and s['clip_start_time']<=g['start_time'] and s['clip_end_time']>=g['end_time'] for s in shots for g in gt if g['shot_id']==p['annotation_id'])]
    return d


def duplicates(shots,anchor):
    return sum(v-1 for v in Counter(s[anchor]['source_frame_id'] for s in shots).values())


def config_id(anchor,interval,policy):
    return f'{anchor}_{interval:.2f}_{policy}'


def configs(args):
    if args.anchor is not None:
        return [(args.anchor,args.interval,args.policy)]
    return [(a,t,p) for a in ANCHORS for t in INTERVALS for p in POLICIES]


def run(args):
    require(bool(args.sessions) and set(args.sessions)<=set(DEV), 'Only development sessions are permitted; holdout access blocked')
    root=args.output_root.resolve(); report=args.report_dir or Path('stage1/test/test_phase5/outputs/dual_anchor_nms')/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    report=report.resolve()
    require(not report.exists(),'Report directory already exists')
    require(not report.is_relative_to(root),'Report must be outside production output root')
    comparison=[]; removals=[]; reviews=[]; decisions=[]; identities=[]; evaluations={}; annotation_status={}
    for session in args.sessions:
        shots,identity=load_session(root,args.raw_dir,session,args.skip_source_hash); identities.append(identity)
        path=args.annotations_dir/(identity['metadata']['source_video']+'_log.xlsx')
        gt=read_intervals(path,identity['metadata'].get('duration_seconds')) if path.is_file() else None
        annotation_status[session]=dict(path=str(path),available=gt is not None,sha256=sha256(path) if gt is not None else None,ground_truth=gt)
        base=evaluate(shots,gt)
        evaluations[session]={}
        # Review original pairs within the largest experimental interval, regardless of eligibility.
        for i,a in enumerate(shots):
            for b in shots[i+1:]:
                dr=abs(anchor_time(a,'release')-anchor_time(b,'release')); dk=abs(anchor_time(a,'keyframe')-anchor_time(b,'keyframe'))
                if min(dr,dk)>=1: continue
                reviews.append(dict(session=session,shot_a=a['shot_id'],shot_b=b['shot_id'],release_gap_s=dr,keyframe_gap_s=dk,
                                    release_a=anchor_time(a,'release'),release_b=anchor_time(b,'release'),
                                    release_supported_a=supported(a,'release'),release_supported_b=supported(b,'release'),
                                    takeoff_supported_a=supported(a,'keyframe'),takeoff_supported_b=supported(b,'keyframe'),
                                    shared_release_clip=shared_clip_support(a,b,'release'),shared_takeoff_clip=shared_clip_support(a,b,'keyframe'),
                                    clip_start_a=a['clip_start_time'],clip_end_a=a['clip_end_time'],clip_start_b=b['clip_start_time'],clip_end_b=b['clip_end_time'],
                                    source_a=a['source'],source_b=b['source'],manual_same_attempt=''))
        for spec in [None,*configs(args)]:
            if spec is None: cid='baseline'; kept,removed=shots,[]; anchor=interval=policy=None
            else: anchor,interval,policy=spec; cid=config_id(*spec); kept,removed=nms(shots,*spec)
            result=evaluate(kept,gt); evaluations[session][cid]=result
            kept_ids={s['shot_id'] for s in kept}; removed_by={r['shot_id']:r['kept_shot_id'] for r in removed}
            row=dict(session=session,configuration=cid,anchor=anchor,interval_s=interval,policy=policy,original=len(shots),retained=len(kept),suppressed=len(removed),
                     localized=sum(s['ground_contact_point'] is not None for s in kept),uncertain=sum(s['localization_status']=='uncertain' for s in kept),
                     unavailable=sum(s['localization_status']=='unavailable' for s in kept),exact_release_duplicate_excess=duplicates(kept,'release'),
                     exact_keyframe_duplicate_excess=duplicates(kept,'keyframe'),annotations=len(gt) if gt is not None else None)
            if result is not None:
                for mode in ('peak_strict','peak_tolerant','release_strict','release_tolerant'):
                    for field in ('tp','fp','fn','precision','recall','f1'): row[mode+'_'+field]=result[mode][field]
                    row[mode+'_new_missed_ids']=';'.join(map(str,sorted(set(result[mode]['missed_annotations'])-set(base[mode]['missed_annotations']))))
                row['full_coverage']=len(result['fully_covered_ids'])
                row['lost_full_coverage_ids']=';'.join(map(str,sorted(set(base['fully_covered_ids'])-set(result['fully_covered_ids']))))
                row['matched_full_coverage']=len(result['matched_full_coverage_ids'])
            comparison.append(row)
            for r in removed: removals.append(dict(session=session,configuration=cid,**r))
            for s in shots:
                decisions.append(dict(session=session,configuration=cid,shot_id=s['shot_id'],candidate_id=s['candidate_id'],retained=s['shot_id'] in kept_ids,
                                      suppressed_by=removed_by.get(s['shot_id']),source=s['source'],release_time=anchor_time(s,'release'),release_frame=s['release']['source_frame_id'],
                                      keyframe_time=anchor_time(s,'keyframe'),keyframe_frame=s['keyframe']['source_frame_id'],release_supported=supported(s,'release'),
                                      takeoff_supported=supported(s,'keyframe'),localization_status=s['localization_status'],clip_start=s['clip_start_time'],clip_end=s['clip_end_time']))
        print(f'{session}: {len(shots)} original candidates; annotations={len(gt) if gt is not None else "not available"}')
    report.mkdir(parents=True,exist_ok=False)
    csv_write(report/'comparison.csv',comparison); csv_write(report/'suppressed_pairs.csv',removals,('session','configuration','shot_id','kept_shot_id'))
    csv_write(report/'candidate_decisions.csv',decisions); csv_write(report/'near_anchor_review.csv',reviews,('session','shot_a','shot_b','release_gap_s','keyframe_gap_s'))
    write(report/'experiment.json',dict(schema_version='1.0',script_sha256=sha256(Path(__file__)),sessions=args.sessions,split='development_only',held_out_sessions=list(HELD_OUT),mode='locked' if args.anchor else 'development_sweep',
          configurations=[dict(anchor=a,interval_s=t,policy=p) for a,t,p in configs(args)],input_identity=identities,annotations=annotation_status,
          ranking='selected anchor supported (dual: either supported), release supported, takeoff supported, point available, both evidence, clip length, lowest shot ID',
          suppression_rule='For each eligible physical anchor independently: strict time difference < interval; both timestamps in clip intersection; supported keeper only; policy applies to the same anchor. Dual uses OR across eligible anchors; no transitive chaining.',
          note='Selection only; no clip merging, no model inference, no threshold auto-selection. Counts are not verified attempt counts.'))
    write(report/'evaluation.json',evaluations); write(report/'comparison.json',comparison)
    aggregate=[]
    for cid in dict.fromkeys(r['configuration'] for r in comparison):
        rows=[r for r in comparison if r['configuration']==cid]
        entry=dict(configuration=cid,sessions=len(rows),annotated_sessions=sum(r['annotations'] is not None for r in rows),
                   original=sum(r['original'] for r in rows),retained=sum(r['retained'] for r in rows),
                   suppressed=sum(r['suppressed'] for r in rows))
        labeled=[r for r in rows if r['annotations'] is not None]
        if labeled:
            entry['annotations']=sum(r['annotations'] for r in labeled)
            entry['full_coverage']=sum(r['full_coverage'] for r in labeled)
            for mode in ('peak_strict','peak_tolerant','release_strict','release_tolerant'):
                tp,fp,fn=(sum(r[mode+'_'+f] for r in labeled) for f in ('tp','fp','fn'))
                for f,v in [('tp',tp),('fp',fp),('fn',fn),('precision',tp/(tp+fp) if tp+fp else None),('recall',tp/(tp+fn) if tp+fn else None),('f1',2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None)]:
                    entry[mode+'_'+f]=v
        aggregate.append(entry)
    csv_write(report/'aggregate.csv',aggregate)
    write(report/'aggregate.json',aggregate)
    print('Reports:',report)


def self_test():
    def shot(i,t,s=True,lo=0,hi=10):
        return dict(shot_id=i,candidate_id=i,release={'source_timestamp':t,'source_frame_id':round(t*30)},keyframe={'source_timestamp':t,'source_frame_id':round(t*30)},
                    release_reliability='supported' if s else 'uncertain',keyframe_reliability='supported' if s else 'uncertain',
                    release_method='bbox_change_point' if s else 'clip_midpoint_proxy',keyframe_method='combined_change_point' if s else 'release_frame_proxy',
                    raw_release_fit=s,raw_takeoff_fit=s,ground_contact_point=[1,2],source='both',clip_start_time=lo,clip_end_time=hi,peak_time=t,localization_status='estimated' if s else 'uncertain')
    def kept(rows,policy='supported_only',interval=1): return [s['shot_id'] for s in nms(rows,'release',interval,policy)[0]]
    assert kept([shot(1,1),shot(2,1)])==[1]
    assert kept([shot(1,1),shot(2,1.5,False)])==[1,2]
    assert kept([shot(1,1),shot(2,1.5,False)],'supported_suppresses_fallback')==[1]
    assert kept([shot(1,1,False),shot(2,1.1,False)],'supported_suppresses_fallback')==[1,2]
    assert kept([shot(1,1),shot(2,2)])==[1,2] # strict boundary
    assert kept([shot(1,1),shot(2,1.8),shot(3,2.6)])==[1,3] # no chained suppression
    assert kept([shot(1,1,lo=.5,hi=1.2),shot(2,1.3,lo=1.25,hi=2)])==[1,2]
    assert kept([shot(1,1,lo=.5,hi=1.2),shot(2,1.3,lo=.9,hi=2)])==[1,2] # overlap alone insufficient
    assert kept([])==[]
    assert kept([shot(1,1,False),shot(2,1.1)],'supported_suppresses_fallback')==[2]
    gt=[dict(shot_id=1,start_time=.5,end_time=1.5),dict(shot_id=2,start_time=2,end_time=3)]
    assert evaluate([shot(1,1),shot(2,1.1),shot(3,2.5)],gt)['release_strict']['fp']==1
    assert evaluate([shot(1,1),shot(3,2.5)],gt)['release_strict']['tp']==2
    # Dual-specific regression cases. Distinct anchor times are intentional.
    def dual(a,b,policy='supported_suppresses_fallback',interval=1):
        return nms([a,b],'dual',interval,policy)
    def times(s,r,k):
        s['release']={'source_timestamp':r,'source_frame_id':round(r*30)}
        s['keyframe']={'source_timestamp':k,'source_frame_id':round(k*30)}
        return s
    a=times(shot(1,2),2,1.8)
    b=times(shot(2,3,False),3.001,2.668)
    assert dual(a,b)[1][0]['eligible_anchors']=='keyframe' # takeoff-only trigger
    b=times(shot(2,3,False),2.8,.7)
    assert dual(a,b)[1][0]['eligible_anchors']=='release' # release-only trigger
    b=times(shot(2,2.5,False),2.5,2.1)
    assert dual(a,b)[1][0]['eligible_anchors']=='release;keyframe'
    assert len(dual(a,b,'supported_only')[0])==2
    a['keyframe_reliability']='uncertain'; a['raw_takeoff_fit']=False
    b=times(shot(2,3,False),3.1,2.1)
    assert len(dual(a,b)[0])==2 # cannot borrow release support for takeoff proximity
    b=times(shot(2,2.5,False),2.5,2.1)
    assert dual(a,b)[1][0]['eligible_anchors']=='release' # standing shot can use release
    assert len(dual(shot(1,1,False),shot(2,1.1,False))[0])==2
    assert len(dual(shot(1,1),shot(2,2))[0])==2 # strict threshold
    assert len(dual(shot(1,1,lo=.5,hi=1.2),shot(2,1.3,lo=.9,hi=2))[0])==2
    assert [s['shot_id'] for s in nms([shot(1,1),shot(2,1.8),shot(3,2.6)],'dual',1,'supported_only')[0]]==[1,3]
    # An anchor in the other's clip alone isn't enough; both must be shared.
    a=times(shot(1,2,lo=1.5,hi=3),2,1.8)
    b=times(shot(2,3,False,lo=1.9,hi=4),3.001,2.1)
    assert len(dual(a,b)[0])==2
    # NMS records both config anchor and the actual trigger; ranking favors both fits.
    a=shot(2,1); b=shot(1,1); b['keyframe_reliability']='uncertain'; b['raw_takeoff_fit']=False
    k,r=dual(a,b)
    assert k[0]['shot_id']==2 and r[0]['anchor']=='dual' and r[0]['trigger_anchor']=='release'
    assert len(configs(argparse.Namespace(anchor=None)))==24
    # Direct loader refuses holdout names before opening any path.
    for session in HELD_OUT:
        try: load_session(Path('/nonexistent'),Path('/nonexistent'),session)
        except ValueError as e: assert 'blocked' in str(e)
        else: raise AssertionError('Holdout access not blocked')
    print('25 algorithm/configuration self-tests + 3 holdout guards passed')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-root',type=Path,default=Path('outputs'))
    p.add_argument('--raw-dir',type=Path,default=Path('data/raw'))
    p.add_argument('--annotations-dir',type=Path,default=Path('data/annotations'))
    p.add_argument('--report-dir',type=Path)
    p.add_argument('--sessions',nargs='+',choices=DEV,default=list(DEV))
    p.add_argument('--anchor',choices=ANCHORS); p.add_argument('--interval',type=float,choices=INTERVALS); p.add_argument('--policy',choices=POLICIES)
    p.add_argument('--skip-source-hash',action='store_true',help='Fixture/cache-only use; does not verify renamed video identity')
    p.add_argument('--self-test',action='store_true')
    args=p.parse_args()
    if args.self_test: self_test(); return
    if len(set(args.sessions))!=len(args.sessions): p.error('Duplicate session names')
    options=[args.anchor,args.interval,args.policy]
    if any(v is not None for v in options) and not all(v is not None for v in options): p.error('Provide all three locked options together')
    if not set(args.sessions)<=set(DEV): p.error('Holdout access blocked even for locked configurations')
    run(args)

if __name__=='__main__': main()

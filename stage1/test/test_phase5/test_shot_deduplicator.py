"""Synthetic Phase 5C tests and optional development-only benchmark parity."""
import argparse
import csv
import io
from pathlib import Path
import sys
import unittest
import zipfile

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from stage1.shot_deduplicator import deduplicate_shots, nms


def row(i,r,k,*,rs=True,ks=True,lo=0.,hi=10.,source='both'):
    return dict(shot_id=i,candidate_id=i,source=source,clip_start_time=lo,clip_end_time=hi,
                release=dict(source_timestamp=r),keyframe=dict(source_timestamp=k),
                release_reliability='supported' if rs else 'uncertain',keyframe_reliability='supported' if ks else 'uncertain',
                release_method='bbox_change_point' if rs else 'geometry_anchor_offset_fallback',
                keyframe_method='combined_change_point' if ks else 'earlier_visible_person_proxy',
                raw_release_fit=rs,raw_takeoff_fit=ks,ground_contact_point=[1.,2.])


class Tests(unittest.TestCase):
    def test_equal_anchors(self):
        kept,d=deduplicate_shots([row(2,2,1.9,source='geometry_only'),row(1,2,1.9)])
        self.assertEqual(kept,[1]);self.assertEqual(d['suppressed'][0]['eligible_anchors'],'release;keyframe')
    def test_release_only(self):
        kept,d=deduplicate_shots([row(1,2,1.9,ks=False),row(2,2.1,1.8,rs=False,ks=False)])
        self.assertEqual(kept,[1]); self.assertEqual(d['suppressed'][0]['eligible_anchors'],'release')
    def test_takeoff_only(self):
        kept,d=deduplicate_shots([row(1,3,2),row(2,1.9,1.8,rs=False,ks=False)])
        self.assertEqual(kept,[1]); self.assertEqual(d['suppressed'][0]['eligible_anchors'],'keyframe')
    def test_both_fallback(self):
        kept,_=deduplicate_shots([row(1,2,1.9,rs=False,ks=False),row(2,2,1.9,rs=False,ks=False)])
        self.assertEqual(kept,[1,2])
    def test_no_chaining(self):
        kept,_=deduplicate_shots([row(1,1,1),row(2,1.75,1.75),row(3,2.5,2.5)])
        self.assertEqual(kept,[1,3])
    def test_strict_boundary(self):
        kept,_=deduplicate_shots([row(1,1,1),row(2,2,2)])
        self.assertEqual(kept,[1,2])
    def test_shared_clip(self):
        kept,_=deduplicate_shots([row(1,1,1,hi=1.5),row(2,1.75,1.75,lo=1.25)])
        self.assertEqual(kept,[1,2])
    def test_no_cross_anchor_reliability(self):
        kept,_=deduplicate_shots([row(1,3,1,ks=False),row(2,1.9,1,rs=False,ks=False)])
        self.assertEqual(kept,[1,2])
    def test_disabled_and_empty(self):
        self.assertEqual(deduplicate_shots([],enabled=True)[0],[])
        self.assertEqual(deduplicate_shots([row(1,2,1),row(2,2,1)],enabled=False)[0],[1,2])
    def test_bad_inputs(self):
        with self.assertRaises(ValueError):deduplicate_shots([row(1,2,1),row(1,2,1)])
        with self.assertRaises(ValueError):deduplicate_shots([row(1,10,1)])


def parity(path):
    dev={'session_01','session_01-2','session_02'}
    with zipfile.ZipFile(path) as z:
        name=next(n for n in z.namelist() if n.endswith('/candidate_decisions.csv'))
        decisions=list(csv.DictReader(io.StringIO(z.read(name).decode())))
    if {r['session'] for r in decisions} != dev:
        raise ValueError('Expected development-only report')
    count=0
    for session in sorted(dev):
        records=[r for r in decisions if r['session']==session]
        rows=[row(int(r['shot_id']),float(r['release_time']),float(r['keyframe_time']),rs=r['release_supported']=='True',ks=r['takeoff_supported']=='True',lo=float(r['clip_start']),hi=float(r['clip_end']),source=r['source']) for r in records if r['configuration']=='baseline']
        # All 42 report records have non-null points; only support flags and
        # ranking/suppression fields are reconstructed, not the actual PNGs.
        for config in sorted({r['configuration'] for r in records}):
            if config=='baseline':continue
            anchor,interval,policy=config.split('_',2)
            kept,removed=nms(rows,anchor,float(interval),policy)
            expected=[r for r in records if r['configuration']==config]
            assert {s['shot_id'] for s in kept}=={int(r['shot_id']) for r in expected if r['retained']=='True'},(session,config)
            assert {s['shot_id']:s['kept_shot_id'] for s in removed}=={int(r['shot_id']):int(r['suppressed_by']) for r in expected if r['retained']=='False'},(session,config)
            count+=1
    print(f'{count} development benchmark configurations: exact retained IDs and keeper mappings')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--benchmark-zip',type=Path); args=parser.parse_args()
    result=unittest.main(argv=[sys.argv[0]],verbosity=2,exit=False).result
    if not result.wasSuccessful():sys.exit(1)
    if args.benchmark_zip:parity(args.benchmark_zip)

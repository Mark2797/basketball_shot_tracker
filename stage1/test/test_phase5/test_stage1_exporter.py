"""Portable exporter unit tests; no model weights or original MP4 required.

Run from root: python stage1/test/test_phase5/test_stage1_exporter.py
These tests use simulated clip bytes, not actual MP4 decoding.
"""
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from stage1.stage1_exporter import Stage1Exporter, validate_stage1_output, sha256, resolve_asset, INTERMEDIATE_DIRNAME, OUTPUT_DIRNAME
from stage1.shot_extractor import save_json, load_json
from stage1.shot_frame_estimator import load_session, frame_ref


class Video:
    def __init__(self, metadata, records):
        self.meta = metadata; self.records = records
    def get_metadata(self): return self.meta
    def frames(self):
        for r in self.records:
            yield dict(frame_id=r['frame_id'],timestamp=r['timestamp'],image=np.full((48,64,3),r['frame_id'],np.uint8))


def fixture(root, count=1, localized=True):
    meta = dict(source_video='fixture.mp4', width=64,height=48,fps=30.,total_frames=4,duration_seconds=4/30,codec='h264')
    records = [dict(frame_id=i,timestamp=i/30,person=None,ball=None,hoop=None) for i in range(4)]
    tracked = dict(metadata=meta,frames=records,start_time=0.,end_time=None)
    cand = dict(event_id=1,source='both',peak_time=2/30,clip_start_time=0.,clip_end_time=4/30,verification={'status':'supported'})
    candidates = dict(metadata=meta,candidates=[cand] if count else [])
    actions = dict(metadata=meta,windows=[])
    ex = root/'extraction'; kf = root/'keyframes'
    for d in [ex,kf]: (d/'shots').mkdir(parents=True)
    shots = []
    if count:
        folder = 'shots/shot_001'
        for d in [ex,kf]: (d/folder).mkdir()
        (ex/folder/'clip.mp4').write_bytes(b'mocked encoded clip; no video decode')
        side = [dict(clip_frame_id=i,source_frame_id=i,source_timestamp=r['timestamp'],clip_timestamp=r['timestamp'],person=None,ball=None,hoop=None) for i,r in enumerate(records)]
        save_json(ex/folder/'frames.json',dict(shot_id=1,frames=side))
        shots.append(dict(shot_id=1,candidate_id=1,source=cand['source'],peak_time=cand['peak_time'],clip_start_time=0.,clip_end_time=4/30,clip_frame_count=4,clip_path=f'{folder}/clip.mp4',frames_path=f'{folder}/frames.json',first_source_frame_id=0,last_source_frame_id=3,first_source_timestamp=0.,last_source_timestamp=3/30,max_timestamp_error_seconds=0.))
    save_json(ex/'extraction_summary.json',dict(metadata=meta,configuration={},shots=shots))
    _, _, provenance = load_session(ex,tracked,candidates,actions)
    rows=[]
    if count:
        row=dict(shot_id=1,candidate_id=1,release=frame_ref(side[2]),keyframe=frame_ref(side[1]),ground_contact_point=[10.,20.] if localized else None,release_method='bbox_change_point',keyframe_method='combined_change_point',point_method='ankle_x_bbox_y' if localized else 'unavailable',release_reliability='supported',keyframe_reliability='supported',raw_release_fit=True,raw_takeoff_fit=True,localization_status='estimated' if localized else 'unavailable',release_frame_path=f'{folder}/release_frame.png',shot_frame_path=f'{folder}/shot_frame.png',keyframes_path=f'{folder}/keyframes.json')
        for name,val in [('release_frame.png',2),('shot_frame.png',1)]:
            assert cv2.imwrite(str(kf/folder/name),np.full((48,64,3),val,np.uint8))
        save_json(kf/folder/'keyframes.json',row); rows.append(row)
    save_json(kf/'keyframe_summary.json',dict(metadata=meta,provenance=provenance,configuration={'bic_policy':'hard_hard'},shots=rows))
    return Video(meta,records),tracked,candidates,actions,ex,kf


class Tests(unittest.TestCase):
    def test_directory_names(self):
        self.assertEqual(INTERMEDIATE_DIRNAME, 'stage1_intermediate')
        self.assertEqual(OUTPUT_DIRNAME, 'stage1_output')
    def test_relocation_and_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); args=fixture(root); out=root/OUTPUT_DIRNAME
            m=Stage1Exporter().export_session(*args,out,source_sha256='a'*64,reference_frame_id=2)
            self.assertEqual(m['summary']['localized'],1)
            self.assertEqual(m['reference_frame']['source_frame_id'],2)
            self.assertEqual(int(cv2.imread(str(out/'reference_frame.png'))[0,0,0]),2)
            self.assertEqual(len(m['artifact_sha256']),6)
            shutil.rmtree(args[-2]); shutil.rmtree(args[-1]); moved=root/'elsewhere'/'renamed'; moved.parent.mkdir(); out.rename(moved)
            self.assertEqual(validate_stage1_output(moved),m)
            (moved/m['shots'][0]['clip_path']).write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'hash mismatch'): validate_stage1_output(moved)
    def test_zero_shots(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); args=fixture(root,count=0); out=root/OUTPUT_DIRNAME
            m=Stage1Exporter().export_session(*args,out,source_sha256='b'*64)
            self.assertEqual(m['summary']['shots'],0); self.assertEqual(validate_stage1_output(out),m)
    def test_null_point(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); args=fixture(root,localized=False); out=root/OUTPUT_DIRNAME
            m=Stage1Exporter().export_session(*args,out,source_sha256='c'*64)
            self.assertEqual(m['summary']['localized'],0); self.assertEqual(m['summary']['unavailable'],1)
            self.assertIsNone(m['shots'][0]['ground_contact_point'])
    def test_duplicate_selection_and_renumber(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); args=fixture(root); video,tracked,candidates,actions,ex,kf=args
            # Duplicate the real fixture's candidate/clip, then mark the first
            # candidate fallback. The second candidate must win and become ID 1.
            cand=dict(candidates['candidates'][0],event_id=2)
            candidates['candidates'].append(cand)
            for d in (ex,kf): shutil.copytree(d/'shots/shot_001',d/'shots/shot_002')
            side=load_json(ex/'shots/shot_002/frames.json'); side['shot_id']=2
            save_json(ex/'shots/shot_002/frames.json',side)
            e=load_json(ex/'extraction_summary.json'); info=dict(e['shots'][0],shot_id=2,candidate_id=2)
            for k in ('clip_path','frames_path'): info[k]=info[k].replace('shot_001','shot_002')
            e['shots'].append(info); save_json(ex/'extraction_summary.json',e)
            k=load_json(kf/'keyframe_summary.json'); row=dict(k['shots'][0],shot_id=2,candidate_id=2)
            for field in ('release_frame_path','shot_frame_path','keyframes_path'): row[field]=row[field].replace('shot_001','shot_002')
            k['shots'][0].update(raw_release_fit=False,raw_takeoff_fit=False,release_reliability='uncertain',keyframe_reliability='uncertain',localization_status='uncertain')
            k['shots'].append(row); _,_,k['provenance']=load_session(ex,tracked,candidates,actions)
            for r in k['shots']:save_json(kf/r['keyframes_path'],r)
            save_json(kf/'keyframe_summary.json',k)
            old_hash=sha256(ex/'shots/shot_002/frames.json')
            out=root/OUTPUT_DIRNAME
            m=Stage1Exporter().export_session(*args,out,source_sha256='a'*64)
            self.assertEqual(m['summary']['shots'],1)
            self.assertEqual(m['shots'][0]['original_shot_id'],2)
            self.assertEqual(m['shots'][0]['candidate_id'],2)
            self.assertEqual(m['deduplication']['suppressed'][0]['kept_exported_shot_id'],1)
            self.assertEqual(load_json(out/m['shots'][0]['frames_path'])['shot_id'],1)
            self.assertEqual(sha256(ex/'shots/shot_002/frames.json'),old_hash)
            self.assertEqual(validate_stage1_output(out),m)
            baseline=Stage1Exporter().export_session(*args,root/'baseline',source_sha256='a'*64,deduplicate=False)
            self.assertEqual(baseline['summary']['shots'],2)
            self.assertEqual(baseline['deduplication']['suppressed_count'],0)
            m['deduplication']['suppressed'][0]['kept_exported_shot_id']=2
            save_json(out/'stage1_manifest.json',m)
            with self.assertRaisesRegex(ValueError,'keeper mapping'):validate_stage1_output(out)
    def test_wrong_provenance_no_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); args=fixture(root); out=root/OUTPUT_DIRNAME
            p=args[-1]/'keyframe_summary.json'; s=load_json(p); s['provenance']={}; save_json(p,s)
            with self.assertRaisesRegex(ValueError,'does not belong'): Stage1Exporter().export_session(*args,out,source_sha256='d'*64)
            self.assertFalse(out.exists())
    def test_bad_reference_no_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); args=fixture(root); out=root/OUTPUT_DIRNAME
            with self.assertRaises(ValueError): Stage1Exporter().export_session(*args,out,source_sha256='e'*64,reference_frame_id=10)
            self.assertFalse(out.exists())
    def test_no_overwrite_and_path_escape(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); args=fixture(root); out=root/OUTPUT_DIRNAME; out.mkdir()
            with self.assertRaises(FileExistsError): Stage1Exporter().export_session(*args,out,source_sha256='f'*64)
            with self.assertRaises(ValueError): resolve_asset(root,'../outside.txt')
            with self.assertRaises(ValueError): resolve_asset(root,str(root/'extraction/extraction_summary.json'))

if __name__=='__main__': unittest.main(verbosity=2)

#!/usr/bin/env python3
from pathlib import Path
import json,hashlib,subprocess
ROOT=Path(__file__).resolve().parents[2]; R=ROOT/'research/pose_trust_iv'; P3=ROOT/'research/pose_trust_iv'
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
weights=ROOT.parent/'weights'
inputs={
 'protocol':R/'protocol.md',
 'splits':ROOT/'ppf_icp/results/reliability/splits.json',
 'phase3_oracle_report':ROOT/'research/pose_trust_iii/REPORT.md',
 'phase3_clean':ROOT/'research/pose_trust_iii/eval/predmask_C_scores.csv',
 'tless_manifest':ROOT/'research/pose_trust_iii/manifest/tless_manifest.json',
}
m={'protocol_sha256':sha(R/'protocol.md'),'phase3_base_commit':subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
   'inputs':{k:{'path':str(v.relative_to(ROOT)),'sha256':sha(v),'bytes':v.stat().st_size} for k,v in inputs.items()},
   'models':{'yoloe':{'path_at_run':str(weights/'yoloe-11s-seg.pt'),'sha256':sha(weights/'yoloe-11s-seg.pt')},
             'mobileclip':{'path_at_run':str(weights/'mobileclip_blt.ts'),'sha256':sha(weights/'mobileclip_blt.ts')}},
   'prompts':["small object","object","item","component","part","device","tool","hardware","industrial part","appliance","metal object","plastic object"],
   'pilot_disclosure':'12-prompt set came from a 20-image exploratory pilot in the same test split; formal 480 target eval is not independent; no prompt tuned after 480. Gate: target recall@IoU>=0.5 must be >=0.50.',
   'planned_test':{'targets':480,'unique_images':334,'scenes':[4,5,6,7,8,9,10,11,12,13,14,15],'objects':20},
   'self_review':'User instructed self-audit after Codex usage limit at 21:51; no Codex PhaseIV approval claimed.'}
(R/'manifest').mkdir(parents=True,exist_ok=True)
(R/'manifest/sources.json').write_text(json.dumps(m,indent=2,ensure_ascii=False)+'\n')
print(json.dumps({'protocol':m['protocol_sha256'],'base':m['phase3_base_commit']},indent=2))

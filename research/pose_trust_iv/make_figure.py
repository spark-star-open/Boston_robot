#!/usr/bin/env python3
from __future__ import annotations
import csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]; R=ROOT/'research/pose_trust_iv'; E=R/'eval'; F=R/'figures'
def main():
    s=json.loads((E/'detection_summary.json').read_text())
    pp=list(csv.DictReader((E/'detection_by_prompt.csv').open()))
    labels=[r['prompt'] for r in pp]+['union(12)']
    vals=[100*float(r['target_recall_0.5']) for r in pp]+[100*s['union_target_recall']['0.5']]
    fig,ax=plt.subplots(figsize=(11,4.5))
    bars=ax.bar(range(len(vals)), vals, color=['#2e75b6']*(len(vals)-1)+['#d97706'])
    ax.axhline(50,color='gray',ls='--',label='gate=50%')
    ax.set_xticks(range(len(labels)),labels,rotation=55,ha='right',fontsize=8)
    ax.set_ylabel('Target recall@IoU>=0.5 (%)'); ax.set_ylim(0,100)
    ax.set_title('Zero-shot YOLOE proposals vs T-LESS target bboxes (480; GT for scoring only)')
    for b,v in zip(bars,vals): ax.text(b.get_x()+b.get_width()/2,v+1.0,f'{v:.0f}',ha='center',fontsize=8)
    ax.legend(); fig.tight_layout(); fig.savefig(F/'detection_recall.png'); plt.close(fig)
if __name__=='__main__': main()

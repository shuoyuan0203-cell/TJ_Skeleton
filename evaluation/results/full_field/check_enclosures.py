"""Recheck the field and paired enclosure summaries using the numerical supplement."""
import csv
from pathlib import Path
from statistics import mean,stdev
from math import isclose

base=Path(__file__).resolve().parent
def rows(name):
    with (base/(name+'.csv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def check(actual,expected):
    assert isclose(float(actual),float(expected),abs_tol=1e-8),(actual,expected)

cases=rows('per_field')
pairs=rows('region_pairs')
assert len(cases)==30 and len({r['field_id'] for r in cases})==10
for case in cases:
    selected=[r for r in pairs if r['field_id']==case['field_id'] and r['method']==case['method']]
    good=[r for r in selected if r['status']=='TP']
    for k in ('tp','fp','fn'):
        check(case[k],sum(r['status']==k.upper() for r in selected))
    n=len(selected)+len(good)
    check(case['region_f1'],2*len(good)/n)
    check(case['pq'],2*sum(float(x['iou']) for x in good)/n)
    check(case['area_mape'],mean(abs(int(x['pred_area'])/int(x['ref_area'])-1) for x in good))
    for x in good:
        k=int(x['intersection_px'])
        check(x['iou'],k/(int(x['ref_area'])+int(x['pred_area'])-k))
        assert float(x['iou'])>.5
for r in rows('field_means'):
    selected=[c for c in cases if c['method']==r['method'] and r['analysis_group'] in ('All',c['analysis_group'])]
    for key in ['sdr_r3','precision_r3','line_f1_r3','symmetric_mean_distance_px','region_f1','matched_iou','pq','area_mape','betti1_error','pred_ncc','region_precision','region_recall']:
        values=[float(c[key]) for c in selected]
        check(r[key+'_mean'],mean(values))
        check(r[key+'_sd'],stdev(values))
for r in rows('sensitivity_summary'):
    selected=[c for c in rows('sensitivity') if r['analysis_group'] in ('All',c['analysis_group'])
              and all(r[k]==c[k] for k in ('alpha_min','min_area','method'))]
    for key in ('region_f1','pq'):
        check(r[key+'_mean'],mean(float(c[key]) for c in selected))
    for key in ('tp','fp','fn','n_pred','n_ref'):
        check(r[key],sum(int(c[key]) for c in selected))
hit={}
for method in ['baseline','revised']:
    hit[method]={(r['field_id'],r['ref_id']):float(r['area_ape']) for r in pairs
                 if r['method']==method and r['status']=='TP'}
common=hit['baseline'].keys() & hit['revised'].keys()
assert len(common)==589
print('Shared enclosures',len(common))
for method in hit:
    print(method,'mean absolute percentage error',round(100*mean(hit[method][i] for i in common),2))
loops=[r for r in pairs if r['method']=='revised' and r['ref_id'] and int(r['ref_area'])<5000]
assert len(loops)==20 and sum(r['status']=='TP' for r in loops)==1
assert sum(r['field_id']=='9254-1' for r in loops)==18
print('Matched small loops 1/20. Field scores and sensitivity summaries verified.')

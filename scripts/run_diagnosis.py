"""Instrumented replay of fixed baselines on the original development period."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import uuid

import pandas as pd
from violet_nas_preview_gen.cli import load_market
from violet_nas_preview_gen.features import build_features
from violet_nas_preview_gen.models import ModelConfig
from violet_nas_preview_gen.project import Project, code_digest, digest, now, write_json
from violet_nas_preview_gen.research import run_candidate


def main():
    project=Project()
    prior=project.artifacts/'studies/2bf5b61188114be88165feea603e5b1e/protocol.json'
    old=json.loads(prior.read_text())
    path=project.root/old['market_path']
    market=pd.read_parquet(path,filters=[('date','<',old['holdout_start'])]).reset_index(drop=True)
    features=build_features(market)
    first=int(market.index[market.date==old['development_start']][0])
    last=int(market.index[market.date==old['development_end']][0])
    candidates=[ModelConfig(estimator='frequency'),ModelConfig(),ModelConfig(group='wave',estimator='boosting',window='expanding')]
    directory=project.artifacts/'diagnostics'/uuid.uuid4().hex
    directory.mkdir(parents=True)
    protocol={'created_at':now(),'code_sha256':code_digest(),'market_path':str(path.relative_to(project.root)),
              'market_sha256':digest(path),'scope':'Previously used development period, diagnostic only',
              'first':first,'last':last,'start_date':market.date.iloc[first],'end_date':market.date.iloc[last],
              'horizons':[1,5],'configs':[asdict(c) for c in candidates],
              'metric_contract':'All original origins, nonzero direction, p_up >= 0.5, no filtering or relabeling'}
    write_json(directory/'protocol.json',protocol)
    shutil.copytree(project.root/'violet_nas_preview_gen',directory/'source',ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy2(__file__,directory/'run_diagnosis.py')
    write_json(project.root/'.cache/optimization/diagnosis-location.json',{'directory':str(directory)})
    print('DIAGNOSIS',str(directory),flush=True)
    results={}
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures={pool.submit(run_candidate,project,directory,market,features,c,h,first,last,False):(c,h) for h in (1,5) for c in candidates}
        for future in as_completed(futures):
            c,h=futures[future];result=future.result();results[f'{h}:{c.key}']=result
            print(json.dumps({'horizon':h,'config':asdict(c),'calibrated':result['direction_diagnostics'],
                              'raw':result['raw_direction_diagnostics'],'calibration':result['calibration_diagnostics']}),flush=True)
    assert code_digest()==protocol['code_sha256']
    write_json(directory/'summary.json',results)
    write_json(directory/'completion.json',{'summary_sha256':digest(directory/'summary.json'),'code_sha256':code_digest()})


if __name__=='__main__': main()

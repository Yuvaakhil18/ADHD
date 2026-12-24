"""Export self-contained research model bundles and predict compatible AAL series."""
import argparse
import json
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
import torch
from connectivity.compute_fc import pearson_fc
from connectivity.extract_timeseries import load_precomputed
from graphs.graph_utils import FeatureScaler, build_graphs
from models.factory import build_model, GT_VARIANTS, kind_of
from training.trainer import predict
from utils import load_config


def load_bundle(path):
    path = Path(path)
    meta = json.loads((path / 'metadata.json').read_text())
    if meta['schema_version'] != 1:
        raise ValueError('Unsupported bundle schema')
    model = build_model(meta['model'], 116, meta['architecture'], d=meta['d'])
    model.load_state_dict(torch.load(path / 'weights.pt', map_location='cpu', weights_only=True), strict=True)
    return model, meta


def predict_fc(path, fc):
    model, meta = load_bundle(path)
    x, a = build_graphs(fc, meta['graph'], meta['feature_kind'])
    if meta['scaler'] is not None:
        x = ((x - meta['scaler']['mean']) / meta['scaler']['std']).astype(np.float32)
    return predict(model, x, a, 'cpu')[0]


def export(args):
    cfg = load_config(args.config)
    if kind_of(args.model) == 'sklearn':
        raise ValueError('Exporter supports saved PyTorch graph checkpoints only')
    z = np.load(cfg['paths']['fc_npz'], allow_pickle=True)
    folds = json.loads(Path(cfg['paths']['splits_json']).read_text())['outer']
    fold = folds[args.fold]
    tr, te = np.array(fold['train']), np.array(fold['test'])
    sid = z['subject_id'].astype(str)
    if set(sid[tr]) & set(sid[te]): raise ValueError('Participant overlap')
    info = json.loads((Path(cfg['paths']['results_dir']) / 'preds' / args.model / f'fold{args.fold}.json').read_text())
    feature = GT_VARIANTS[args.model][3] if args.model in GT_VARIANTS else 'profile'
    x, _ = build_graphs(z['fc'][tr], cfg['graph'], feature)
    sc = FeatureScaler().fit(x) if feature != 'identity' else None
    dest = Path(args.output)
    dest.mkdir(parents=True, exist_ok=False)
    metadata = dict(schema_version=1, model=args.model, architecture=cfg['model'], d=int(info['best']['d']),
        graph=cfg['graph'], feature_kind=feature, scaler=None if sc is None else dict(mean=sc.mean_, std=sc.std_),
        qc=cfg['qc'], fisher_z=cfg['fc']['fisher_z'], threshold=0.5, atlas='athena_aal116',
        training_subjects=sid[tr].tolist(), heldout_subjects=sid[te].tolist(), fold=args.fold,
        intended_use='Research demonstration; not clinically validated',
        input_contract='Preprocessed Athena AAL 116 ROI columns in original order; session_1/rest_1 convention')
    (dest / 'metadata.json').write_text(json.dumps(metadata, indent=2))
    shutil.copyfile(Path(cfg['paths']['checkpoints_dir']) / f'{args.model}_fold{args.fold}.pt', dest / 'weights.pt')
    p = predict_fc(dest, z['fc'][te])
    ref = pd.read_csv(Path(cfg['paths']['results_dir']) / 'preds' / args.model / f'fold{args.fold}.csv', dtype={'subject_id':str})
    if not np.array_equal(ref.subject_id.to_numpy(), sid[te]): raise ValueError('Reference IDs differ')
    if not np.allclose(p, ref.y_prob, atol=1e-6, rtol=1e-5): raise ValueError('Checkpoint prediction parity failed')
    (dest / 'verification.json').write_text(json.dumps({'n_heldout':len(te),'max_probability_error':float(np.max(np.abs(p-ref.y_prob))), 'passed':True},indent=2))
    print(f'Exported and verified {dest}: {len(te)} held-out predictions')


def run(args):
    _, meta = load_bundle(args.bundle)
    if args.atlas != meta['atlas']: raise ValueError('Atlas/ROI ordering must match bundle')
    manifest_path = Path(args.manifest).resolve()
    manifest = pd.read_csv(manifest_path, dtype={'subject_id':str})
    if not {'subject_id','timeseries_path'}.issubset(manifest): raise ValueError('Manifest requires subject_id and timeseries_path')
    if manifest.empty or manifest.subject_id.isna().any() or manifest.subject_id.duplicated().any(): raise ValueError('Missing or duplicate subject IDs')
    fcs = []
    for row in manifest.itertuples():
        path = Path(row.timeseries_path)
        if not path.is_absolute(): path = manifest_path.parent / path
        ts = np.load(path, allow_pickle=False) if path.suffix == '.npy' else load_precomputed(path)
        if ts.ndim != 2 or ts.shape[1] != 116 or len(ts) < meta['qc']['min_timepoints'] or not np.isfinite(ts).all():
            raise ValueError(f'{row.subject_id}: expected finite T x 116 with T >= {meta["qc"]["min_timepoints"]}')
        fc, flat = pearson_fc(ts, meta['fisher_z'])
        if flat > meta['qc']['max_zero_variance_regions']: raise ValueError(f'{row.subject_id}: too many flat regions')
        fcs.append(fc)
    p = predict_fc(args.bundle, np.stack(fcs))
    output = pd.DataFrame({'subject_id':manifest.subject_id,'predicted_class':np.where(p>=meta['threshold'],'ADHD','Healthy Control'),
        'p_adhd':p,'p_healthy_control':1-p,'seen_in_training':manifest.subject_id.isin(meta['training_subjects'])})
    Path(args.output).parent.mkdir(parents=True,exist_ok=True)
    output.to_csv(args.output,index=False)
    print(f'Saved {len(output)} predictions to {args.output}')


if __name__ == '__main__':
    ap=argparse.ArgumentParser(); sub=ap.add_subparsers(dest='command',required=True)
    p=sub.add_parser('export');p.add_argument('--config',required=True);p.add_argument('--model',default='gt_full');p.add_argument('--fold',type=int,default=0);p.add_argument('--output',required=True);p.set_defaults(func=export)
    p=sub.add_parser('predict');p.add_argument('--bundle',required=True);p.add_argument('--manifest',required=True);p.add_argument('--atlas',required=True,choices=['athena_aal116']);p.add_argument('--output',required=True);p.set_defaults(func=run)
    args=ap.parse_args();args.func(args)

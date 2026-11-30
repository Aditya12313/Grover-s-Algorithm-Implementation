from pathlib import Path
import csv, json, os, time, warnings
import numpy as np
from scipy.optimize import minimize
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.feature_selection import RFE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC, SVC
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix
from qiskit.circuit.library import efficient_su2
from qiskit.primitives import StatevectorSampler
from qiskit_machine_learning.algorithms import VQC
from qiskit_machine_learning.circuit.library import raw_feature_vector

# Reproducible repeated sequence-partition holdout experiment.
VQC_SEEDS = (2026, 2027, 2028)
MAX_FEATURES = 8
N_QUBITS = 3
ANSATZ_REPS = 2
COBYLA_MAXITER = 30
SHOTS = 256
BASE_SEED = 2026
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'classification_outputs'
MANIFEST_PATH = ROOT / 'pairs.csv'
FEATURES_PATH = OUT / 'pair_features.csv'
METRICS_PATH = OUT / 'classification_metrics.json'
RUNS_PATH = OUT / 'repeated_fair_ablation_runs.csv'
SUMMARY_PATH = OUT / 'repeated_fair_ablation_summary.json'

with MANIFEST_PATH.open(newline='', encoding='utf-8-sig') as f:
    manifest_rows = list(csv.DictReader(f))
with FEATURES_PATH.open(newline='', encoding='utf-8-sig') as f:
    feature_rows_raw = list(csv.DictReader(f))
with METRICS_PATH.open(encoding='utf-8-sig') as f:
    old_metrics = json.load(f)
sequence_assignment = old_metrics['sequence_assignment']
if len(manifest_rows) != 3132:
    raise ValueError(f'Expected exactly 3132 manifest pairs, found {len(manifest_rows)}')

def pair_key(r):
    return (os.path.normcase(os.path.abspath(r['image_a'])),
            os.path.normcase(os.path.abspath(r['image_b'])), str(r['label']))
feature_map = {}
for r in feature_rows_raw:
    # Remove appended explanatory lines from the old CSV; retain only actual pairs.
    if not r.get('image_a') or not r.get('image_b') or r.get('label') not in ('0','1'):
        continue
    key = pair_key(r)
    if key in feature_map:
        raise ValueError(f'Duplicate feature row: {key}')
    feature_map[key] = r
rows = []
for m in manifest_rows:
    key = pair_key(m)
    if key not in feature_map:
        raise ValueError(f'Missing saved feature row for manifest pair {key}')
    r = dict(m)
    r.update(feature_map[key])
    r['label'] = int(m['label'])
    r['_partition'] = sequence_assignment[r['sequence_a']]
    if sequence_assignment[r['sequence_a']] != sequence_assignment[r['sequence_b']]:
        raise ValueError('The saved structured set unexpectedly contains cross-partition pairs.')
    rows.append(r)
if len(rows) != 3132:
    raise ValueError(f'Joined pair count mismatch: {len(rows)}')

# Three outer folds: each original sequence partition is held out once.
# The other two disjoint sequence groups train the model. No validation tuning.
folds = []
for heldout in ('train','validation','test'):
    training_partitions = [p for p in ('train','validation','test') if p != heldout]
    train = [r for r in rows if r['_partition'] in training_partitions]
    test = [r for r in rows if r['_partition'] == heldout]
    train_sequences = {r['sequence_a'] for r in train} | {r['sequence_b'] for r in train}
    test_sequences = {r['sequence_a'] for r in test} | {r['sequence_b'] for r in test}
    if train_sequences & test_sequences:
        raise AssertionError(f'Sequence leakage in heldout partition {heldout}')
    if len(np.unique([r['label'] for r in train])) < 2 or len(np.unique([r['label'] for r in test])) < 2:
        raise ValueError(f'Fold {heldout} does not contain both labels')
    folds.append({'name':f'holdout_{heldout}', 'heldout':heldout, 'train':train, 'test':test,
                  'train_sequences':sorted(train_sequences), 'test_sequences':sorted(test_sequences)})

feature_groups = {
    'conventional_only': list(old_metrics['feature_columns']['baseline']),
    'qiei_only': list(old_metrics['feature_columns']['qiei_added']),
    'conventional_plus_qiei': list(old_metrics['feature_columns']['baseline']) + list(old_metrics['feature_columns']['qiei_added']),
}

def matrix(subset, columns):
    return np.asarray([[float(r[c]) if r.get(c) not in ('',None) else np.nan for c in columns] for r in subset], dtype=np.float64)

def select_features(train_rows, columns, selection_seed):
    # Train-only rank-consensus feature selection, shared by all three classifiers.
    X = SimpleImputer(strategy='median').fit_transform(matrix(train_rows, columns))
    X = StandardScaler().fit_transform(X)
    estimators = [
        RandomForestClassifier(n_estimators=120, class_weight='balanced', random_state=selection_seed),
        LogisticRegression(class_weight='balanced', max_iter=3000, random_state=selection_seed),
        LinearSVC(class_weight='balanced', random_state=selection_seed, max_iter=10000),
    ]
    rankings=[]
    for estimator in estimators:
        rfe=RFE(estimator=estimator,n_features_to_select=min(MAX_FEATURES,len(columns)),step=1)
        rfe.fit(X,np.asarray([r['label'] for r in train_rows],dtype=int))
        rankings.append(rfe.ranking_)
    rank_sum=np.sum(np.vstack(rankings),axis=0)
    selected_ids=np.argsort(rank_sum,kind='stable')[:min(MAX_FEATURES,len(columns))]
    return [columns[i] for i in selected_ids], {columns[i]:int(rank_sum[i]) for i in selected_ids}

def prepare_amplitudes(train_rows,test_rows,columns):
    xtr,xte=matrix(train_rows,columns),matrix(test_rows,columns)
    imputer=SimpleImputer(strategy='median').fit(xtr)
    xtr,xte=imputer.transform(xtr),imputer.transform(xte)
    scaler=MinMaxScaler().fit(xtr)
    xtr,xte=scaler.transform(xtr),scaler.transform(xte)
    def normalize(x):
        x=np.pad(x,((0,0),(0,2**N_QUBITS-x.shape[1])))
        norms=np.linalg.norm(x,axis=1,keepdims=True)
        zero=norms[:,0]<=1e-12
        norms[zero]=1.0
        x=x/norms
        x[zero]=0.0
        x[zero,0]=1.0
        return x
    return normalize(xtr),normalize(xte)

def cobyla(fun,x0,jac=None,**kwargs):
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Method COBYLA does not use gradient information')
        return minimize(fun,x0,jac=jac,method='COBYLA',options={'maxiter':COBYLA_MAXITER,'rhobeg':0.5})

def metrics(y,pred,score):
    return {'accuracy':float(accuracy_score(y,pred)),
            'f1':float(f1_score(y,pred,zero_division=0)),
            'roc_auc':float(roc_auc_score(y,score)),
            'confusion_matrix_0_1':confusion_matrix(y,pred,labels=[0,1]).tolist()}

fields=['fold','heldout_original_partition','classifier','feature_group','vqc_seed','n_train','n_test','train_positive','test_positive','selected_features','accuracy','f1','roc_auc','confusion_matrix_0_1','training_seconds']
completed=[]
if RUNS_PATH.is_file():
    with RUNS_PATH.open(newline='',encoding='utf-8-sig') as f:
        completed=list(csv.DictReader(f))
completed_keys={(r['fold'],r['classifier'],r['feature_group'],r['vqc_seed']) for r in completed}

def save_checkpoint():
    with RUNS_PATH.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(completed)

expected_runs=3*3*(2+len(VQC_SEEDS))
print(f'Pairs={len(rows)}; sequence-disjoint outer folds=3; expected classifier fits={expected_runs}; prior completed runs={len(completed)}',flush=True)
for fold_index,fold in enumerate(folds):
    train_rows,test_rows=fold['train'],fold['test']
    ytr=np.asarray([r['label'] for r in train_rows],dtype=int)
    yte=np.asarray([r['label'] for r in test_rows],dtype=int)
    print(f"Fold {fold['name']}: train={len(train_rows)} ({int(ytr.sum())} positive), test={len(test_rows)} ({int(yte.sum())} positive); heldout sequences={len(fold['test_sequences'])}",flush=True)
    for group_name,columns in feature_groups.items():
        selected,rank_scores=select_features(train_rows,columns,BASE_SEED+fold_index)
        Xtr,Xte=prepare_amplitudes(train_rows,test_rows,selected)
        selected_json=json.dumps({'features':selected,'rank_sum':rank_scores},sort_keys=True)
        # Classical baselines use exactly the same selected, scaled, normalized 8-value inputs.
        for clf_name,model in [
            ('LogisticRegression',LogisticRegression(class_weight='balanced',max_iter=3000,random_state=BASE_SEED)),
            ('RBF_SVM',SVC(kernel='rbf',class_weight='balanced',C=1.0,gamma='scale')),
        ]:
            run_key=(fold['name'],clf_name,group_name,'')
            if run_key in completed_keys: continue
            t0=time.time(); model.fit(Xtr,ytr); pred=model.predict(Xte)
            score=model.predict_proba(Xte)[:,1] if hasattr(model,'predict_proba') else model.decision_function(Xte)
            m=metrics(yte,pred,score)
            completed.append({'fold':fold['name'],'heldout_original_partition':fold['heldout'],'classifier':clf_name,
                'feature_group':group_name,'vqc_seed':'','n_train':len(train_rows),'n_test':len(test_rows),
                'train_positive':int(ytr.sum()),'test_positive':int(yte.sum()),'selected_features':selected_json,
                'accuracy':m['accuracy'],'f1':m['f1'],'roc_auc':m['roc_auc'],
                'confusion_matrix_0_1':json.dumps(m['confusion_matrix_0_1']),'training_seconds':time.time()-t0})
            completed_keys.add(run_key);save_checkpoint()
            print(f"  {group_name} {clf_name}: acc={m['accuracy']:.4f} f1={m['f1']:.4f} ROC-AUC={m['roc_auc']:.4f}",flush=True)
        for vqc_seed in VQC_SEEDS:
            run_key=(fold['name'],'VQC',group_name,str(vqc_seed))
            if run_key in completed_keys: continue
            np.random.seed(vqc_seed)
            ansatz=efficient_su2(N_QUBITS,reps=ANSATZ_REPS,entanglement='linear')
            # Explicit initial point controls Qiskit's separate algorithm_globals RNG.
            initial_point=np.random.default_rng(vqc_seed).random(ansatz.num_parameters)
            model=VQC(num_qubits=N_QUBITS,feature_map=raw_feature_vector(2**N_QUBITS),
                ansatz=ansatz,initial_point=initial_point,
                sampler=StatevectorSampler(default_shots=SHOTS,seed=vqc_seed),optimizer=cobyla)
            t0=time.time();model.fit(Xtr,ytr);pred=np.asarray(model.predict(Xte)).reshape(-1).astype(int)
            prob=np.asarray(model.predict_proba(Xte));score=prob[:,1] if prob.ndim==2 and prob.shape[1]>1 else pred.astype(float)
            m=metrics(yte,pred,score)
            completed.append({'fold':fold['name'],'heldout_original_partition':fold['heldout'],'classifier':'VQC',
                'feature_group':group_name,'vqc_seed':str(vqc_seed),'n_train':len(train_rows),'n_test':len(test_rows),
                'train_positive':int(ytr.sum()),'test_positive':int(yte.sum()),'selected_features':selected_json,
                'accuracy':m['accuracy'],'f1':m['f1'],'roc_auc':m['roc_auc'],
                'confusion_matrix_0_1':json.dumps(m['confusion_matrix_0_1']),'training_seconds':time.time()-t0})
            completed_keys.add(run_key);save_checkpoint()
            print(f"  {group_name} VQC seed={vqc_seed}: acc={m['accuracy']:.4f} f1={m['f1']:.4f} ROC-AUC={m['roc_auc']:.4f}",flush=True)

# Summaries: VQC n=9 per feature group (3 folds x 3 seeds); classical n=3 per group.
summary={'dataset':'structured HPatches; exact 3132 manifest pairs; appended non-data feature CSV rows excluded',
 'evaluation':'three outer sequence-disjoint folds; each saved sequence partition held out once; other two partitions train; no validation tuning',
 'shared_protocol':{'feature_selection':'train-only RFE rank consensus across RF, logistic regression, linear SVM; same selected features reused across classifiers within each fold/group',
   'preprocessing':'train-only median imputation and min-max scaling, followed by per-sample L2 amplitude normalization; pad to 8 amplitudes',
   'VQC':f'{N_QUBITS} qubits; RawFeatureVector amplitude preparation; EfficientSU2 reps={ANSATZ_REPS}, linear entanglement; cross-entropy default; COBYLA maxiter={COBYLA_MAXITER}; shots={SHOTS}; seeds={list(VQC_SEEDS)}',
   'LogisticRegression':'balanced class weights; max_iter=3000; C=1 default',
   'RBF_SVM':'balanced class weights; C=1.0; gamma=scale; no validation tuning'},
 'metrics':'classification ROC-AUC (not pixel-threshold geometric AUC)', 'summary':{}}
for classifier in ('VQC','LogisticRegression','RBF_SVM'):
    summary['summary'][classifier]={}
    for group in feature_groups:
        runs=[r for r in completed if r['classifier']==classifier and r['feature_group']==group]
        metric_summary={}
        for key in ('accuracy','f1','roc_auc'):
            vals=np.asarray([float(r[key]) for r in runs],dtype=float)
            metric_summary[key]={'mean':float(vals.mean()) if len(vals) else None,
                                 'std':float(vals.std(ddof=1)) if len(vals)>1 else (0.0 if len(vals)==1 else None),
                                 'n_runs':int(len(vals))}
        metric_summary['fold_results']=[{'fold':r['fold'],'seed':r['vqc_seed'] or None,'n_test':int(r['n_test']),
              'accuracy':float(r['accuracy']),'f1':float(r['f1']),'roc_auc':float(r['roc_auc'])} for r in runs]
        summary['summary'][classifier][group]=metric_summary
SUMMARY_PATH.write_text(json.dumps(summary,indent=2),encoding='utf-8')
print('\nFINAL SUMMARY',json.dumps(summary,indent=2),flush=True)
print(f'Saved run table: {RUNS_PATH}\nSaved summary: {SUMMARY_PATH}',flush=True)

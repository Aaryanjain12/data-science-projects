import pandas as pd,numpy as np,lightgbm as lgb
from sklearn.metrics import roc_auc_score as auc,average_precision_score as ap,recall_score,precision_score
from sklearn.model_selection import train_test_split
P=''  # keep the three CSVs in the same folder
tr,va,te=[pd.read_csv(P+f'{n}_37features.csv') for n in ['train','val','test']]
F=[c for c in tr if c!='label']
for n,d in zip(['train','val','test'],[tr,va,te]): print(n,d.shape,int(d.label.sum()),round(d.label.mean(),5),list(d.columns)==list(tr.columns),d.isna().sum().sum(),d.duplicated().sum())
allx=pd.concat([tr,va,te],ignore_index=True); print('cross dups',allx.duplicated().sum())
def fit(a,seed=42):
    w=(a.label==0).sum()/(a.label==1).sum()
    return lgb.LGBMClassifier(n_estimators=100,scale_pos_weight=w,random_state=seed,verbose=-1).fit(a[F],a.label)
m=fit(tr)
for n,d in [('train',tr),('val',va),('test',te)]:
    p=m.predict_proba(d[F])[:,1]; print(n,'AUC',auc(d.label,p),'PR',ap(d.label,p),'rec',recall_score(d.label,p>.5),'prec',precision_score(d.label,p>.5))
    if n=='test':
        k=len(p)//10; idx=np.argsort(-p)[:k]; print('top10 capture',d.label.values[idx].sum()/d.label.sum())
for n,d in zip(['train','val','test'],[tr,va,te]): print('merchant rate alone',n,auc(d.label,d.merchant_repurchase_rate))
r=[]
for s in range(5):
    a,b=train_test_split(allx,test_size=.15,stratify=allx.label,random_state=s); r.append(auc(b.label,fit(a,s).predict_proba(b[F])[:,1]))
print('resplit',r,np.mean(r))
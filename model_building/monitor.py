"""Reference distribution drift report. No live labels are presumed available."""
from model_building.common import *
from scipy.stats import ks_2samp, wasserstein_distance

def main():
    dev=pd.read_csv(ART/"development.csv"); test=pd.read_csv(ART/"test.csv")
    rows=[]
    for c in NUM:
        x=dev[c].dropna(); z=test[c].dropna()
        edges=np.unique(x.quantile(np.linspace(0,1,11)).to_numpy())
        if len(edges)<3:
            categories=sorted(set(x)|set(z)); p=x.value_counts(normalize=True).reindex(categories,fill_value=0).to_numpy(); q=z.value_counts(normalize=True).reindex(categories,fill_value=0).to_numpy()
        else:
            edges[0]=-np.inf; edges[-1]=np.inf; p=np.histogram(x,edges)[0]/len(x); q=np.histogram(z,edges)[0]/len(z)
        p=np.clip(p,1e-6,None); q=np.clip(q,1e-6,None); psi=float(np.sum((q-p)*np.log(q/p)))
        ks=ks_2samp(x,z)
        rows.append({"feature":c,"PSI":psi,"KS_statistic":float(ks.statistic),"KS_p":float(ks.pvalue),
                     "wasserstein":float(wasserstein_distance(x,z)),"status":"Investigate" if psi>.2 else "Reference comparison"})
    pd.DataFrame(rows).to_csv(REPORT/"drift_reference.csv",index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print("Reference holdout is not production monitoring. Schedule checks against new authorized observations and eventual outcomes; investigate drift before retraining.")

if __name__=="__main__": main()

"""Development-only exploratory inference and regression diagnostics."""
import os
os.environ["MPLBACKEND"] = "Agg"  # Set before any Matplotlib/MLflow/SHAP imports.
from model_building.common import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.diagnostic import het_breuschpagan, het_white, linear_reset
from sklearn.preprocessing import PowerTransformer
from sklearn.decomposition import PCA
from sklearn.manifold import trustworthiness
from sklearn.ensemble import IsolationForest
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from patsy import dmatrix
sns.set_theme(style="whitegrid", palette="deep")


import json as _json
import numpy as _np

def capture_chart(name, report):
    import matplotlib.pyplot as plt
    panels=[]
    def summarize(v):
        try:
            a=_np.asarray(v,dtype=float).ravel(); a=a[_np.isfinite(a)]
            if not len(a): return None
            return dict(n=int(len(a)),minimum=float(a.min()),median=float(_np.median(a)),maximum=float(a.max()))
        except (ValueError,TypeError): return None
    for ax in plt.gcf().axes:
        if not ax.has_data(): continue
        panel=dict(title=ax.get_title(),x=ax.get_xlabel(),y=ax.get_ylabel(),series=[],annotations=[t.get_text() for t in ax.texts if t.get_text()][:80])
        for line in ax.lines:
            panel['series'].append(dict(kind='line',label=line.get_label(),x=summarize(line.get_xdata()),y=summarize(line.get_ydata())))
        for collection in ax.collections:
            if hasattr(collection,'get_offsets'):
                xy=_np.asarray(collection.get_offsets())
                if xy.ndim==2 and xy.shape[1]==2 and len(xy)>1: panel['series'].append(dict(kind='points',x=summarize(xy[:,0]),y=summarize(xy[:,1])))
            if collection.get_array() is not None: panel['series'].append(dict(kind='color values',values=summarize(collection.get_array())))
        for container in ax.containers:
            if hasattr(container,'datavalues'): panel['series'].append(dict(kind='bars',label=container.get_label(),values=summarize(container.datavalues)))
        for im in ax.images: panel['series'].append(dict(kind='image values',values=summarize(im.get_array())))
        panels.append(panel)
    (report/(name+'.panels.json')).write_text(_json.dumps(panels,indent=2))

def save(name):
    capture_chart(name, REPORT)
    print(f"Saving chart: {name}.png",flush=True)
    plt.tight_layout(); plt.savefig(REPORT/f"{name}.png", dpi=140, bbox_inches="tight"); plt.close()

def table(name, frame):
    frame.to_csv(REPORT/f"{name}.csv", index=True)
    print(f"\n{name}\n", frame.round(4).to_string(index=True,max_rows=35))

def vif(x):
    d=sm.add_constant(x,has_constant="add")
    return pd.Series([variance_inflation_factor(d.to_numpy(),i) for i in range(1,d.shape[1])],index=x.columns)

def main():
    ensure_dirs()
    dev=pd.read_csv(ART/"development.csv"); X=dev[FEATURES]; y=dev[TARGET]
    audit=dev[AUDIT]
    quality=pd.DataFrame({"type":X.dtypes.astype(str),"missing":X.isna().sum(),"unique":X.nunique()})
    table("quality",quality)
    desc=X[NUM].describe().T
    desc["variance"]=X[NUM].var(); desc["skew"]=X[NUM].skew(); desc["excess_kurtosis"]=X[NUM].kurt()
    desc["MAD"]=X[NUM].apply(lambda x:stats.median_abs_deviation(x.dropna()))
    table("descriptive",desc)
    fig,ax=plt.subplots(1,2,figsize=(13,5))
    sns.countplot(x=y,ax=ax[0],color="#2563eb"); ax[0].set_title("Development target distribution")
    sns.heatmap(X.isna().T,cbar=False,ax=ax[1]); ax[1].set_title("Missingness after deterministic rules"); save("quality")
    fig,axes=plt.subplots(3,3,figsize=(16,11))
    for c,a in zip(NUM,axes.flat): sns.histplot(data=dev,x=c,hue=TARGET,stat="density",common_norm=False,element="step",ax=a); a.set_title(c)
    save("numeric_distributions")
    fig,axes=plt.subplots(2,2,figsize=(15,10))
    for c,a in zip(CAT+[AUDIT],axes.flat):
        rates=dev.groupby(c,dropna=False)[TARGET].agg(["mean","size"]).sort_values("mean")
        a.barh(rates.index.astype(str),rates["mean"],color="#0f766e"); a.set(xlabel="Observed purchase rate",title=c,xlim=(0,1))
        for j,(_,row) in enumerate(rates.iterrows()): a.text(row["mean"]+.01,j,f'n={int(row["size"])}',va="center",fontsize=9)
    save("category_rates")
    rows=[]
    for c in NUM:
        a=X.loc[y==0,c].dropna(); b=X.loc[y==1,c].dropna()
        welch=stats.ttest_ind(b,a,equal_var=False); u=stats.mannwhitneyu(b,a)
        lev=stats.levene(b,a,center="median"); fl=stats.fligner(b,a)
        ci=welch.confidence_interval()
        pooled=np.sqrt(((len(a)-1)*a.var()+(len(b)-1)*b.var())/(len(a)+len(b)-2))
        rows.append({"feature":c,"welch_t":welch.statistic,"p_welch":welch.pvalue,"df":welch.df,
          "mean_diff":b.mean()-a.mean(),"ci_low":ci.low,"ci_high":ci.high,
          "cohen_d":(b.mean()-a.mean())/pooled if pooled else 0,
          "rank_biserial":2*u.statistic/(len(a)*len(b))-1,"p_mann_whitney":u.pvalue,
          "p_brown_forsythe":lev.pvalue,"p_fligner":fl.pvalue})
    inf=pd.DataFrame(rows)
    for c in [c for c in inf if c.startswith("p_")]: inf[c+"_BH"]=multipletests(inf[c],method="fdr_bh")[1]
    table("numeric_inference",inf)
    rows=[]
    for c in CAT+[AUDIT]:
        tab=pd.crosstab(dev[c].fillna("Missing"),y); chi,p,df,expected=stats.chi2_contingency(tab)
        rows.append({"feature":c,"chi2":chi,"p":p,"df":df,"min_expected":expected.min(),
           "cramers_v":np.sqrt(chi/(tab.values.sum()*min(tab.shape[0]-1,tab.shape[1]-1)))})
    cat=pd.DataFrame(rows); cat["BH_p"]=multipletests(cat.p,method="fdr_bh")[1]; table("categorical_inference",cat)
    # Transformations are candidates, not mandatory normalizing operations.
    distribution=[]
    for c in ["Age","MonthlyIncome"]:
        v=X[c].dropna().to_numpy()
        trans={"original":v,"log1p":np.log1p(v),"yeo_johnson":PowerTransformer().fit_transform(v[:,None]).ravel()}
        fig,axes=plt.subplots(len(trans),3,figsize=(15,11))
        for (name,z),axs in zip(trans.items(),axes):
            sns.histplot(z,kde=True,ax=axs[0],color="#2563eb" if name=="original" else "#ea580c")
            stats.probplot(z,plot=axs[1]); sns.boxplot(x=z,ax=axs[2]); axs[0].set_title(f"{c} | {name}; skew={stats.skew(z):.2f}")
            distribution.append({"feature":c,"transformation":name,"skew":stats.skew(z),"kurtosis":stats.kurtosis(z),"shapiro_p":stats.shapiro(z).pvalue,"JB_p":stats.jarque_bera(z).pvalue})
        save("transform_"+c)
        fit=[]
        for dist in [stats.norm,stats.t,stats.lognorm,stats.gamma]:
            p=dist.fit(v); ll=dist.logpdf(v,*p).sum(); fit.append({"distribution":dist.name,"AIC":2*len(p)-2*ll,"BIC":np.log(len(v))*len(p)-2*ll})
        table("distribution_fit_"+c,pd.DataFrame(fit).sort_values("AIC"))
    table("transformations",pd.DataFrame(distribution))
    Z=pd.DataFrame(SimpleImputer(strategy="median").fit_transform(X[NUM]),columns=NUM)
    q1,q3=Z.quantile(.25),Z.quantile(.75); spread=q3-q1
    flags=((Z<q1-1.5*spread)|(Z>q3+1.5*spread)).sum()
    table("outlier_flags",flags.to_frame("IQR_flags"))
    print("Isolation forest flags (retained, not proven errors):",int((IsolationForest(contamination=.03,random_state=SEED).fit_predict(Z)==-1).sum()))
    fig,ax=plt.subplots(1,2,figsize=(17,7))
    sns.heatmap(Z.corr(),annot=True,fmt=".2f",center=0,cmap="vlag",ax=ax[0]); ax[0].set_title("Pearson")
    sns.heatmap(Z.corr(method="spearman"),annot=True,fmt=".2f",center=0,cmap="vlag",ax=ax[1]); ax[1].set_title("Spearman"); save("correlation")
    prep=preprocessing(drop="first"); matrix=prep.fit_transform(X); S=pd.DataFrame(matrix,columns=prep.get_feature_names_out())
    S=S.loc[:,S.nunique()>1]; D=sm.add_constant(S,has_constant="add")
    vals=vif(S)
    table("VIF",pd.DataFrame({"VIF":vals,"tolerance":1/vals}).sort_values("VIF",ascending=False))
    plt.figure(figsize=(12,8)); vv=vals.replace(np.inf,np.nan).sort_values(); vv.plot.barh(color=np.where(vv>5,"#dc2626","#0f766e")); plt.axvline(5,color="#d97706",ls="--"); plt.title("Variance inflation factors; reference-coded design"); save("vif")
    # A rare reference level can inflate dummy-variable VIF dramatically.
    # Relevel each factor to its most common category without deleting the factor.
    prep2=preprocessing(drop=[X[c].mode().iloc[0] for c in CAT])
    M2=prep2.fit_transform(X)
    S2=pd.DataFrame(M2,columns=prep2.get_feature_names_out()); S2=S2.loc[:,S2.nunique()>1]
    relevel=vif(S2); table("VIF_referenced_to_mode",relevel.to_frame("VIF").sort_values("VIF",ascending=False))
    print("Largest VIF before/after reference change:",float(vals.max()),float(relevel.max()))
    table("mutual_information",pd.Series(mutual_info_classif(matrix,y,discrete_features=[c not in ["Age","MonthlyIncome"] for c in prep.get_feature_names_out()],random_state=SEED),index=prep.get_feature_names_out()).sort_values(ascending=False).to_frame("MI"))
    # OLS linear probability model: pedagogical diagnostics, never production.
    ols=sm.OLS(y,D).fit(); hc=ols.get_robustcov_results(cov_type="HC3")
    r=ols.resid; influence=ols.get_influence()
    tests=[("RESET: functional form",linear_reset(ols,power=2,use_f=True).pvalue),
           ("Breusch-Pagan: constant variance",het_breuschpagan(r,D)[1]),
           ("White: constant variance",het_white(r,D)[1]),
           ("Jarque-Bera: normality",stats.jarque_bera(r).pvalue),
           ("Shapiro-Wilk: normality",stats.shapiro(r).pvalue)]
    t=pd.DataFrame(tests,columns=["test","p"])
    t["interpretation"]=np.where(t.p<.05,"Reject at 5%","Not rejected; not proof")
    table("OLS_assumptions",t)
    table("OLS_coefficients",pd.DataFrame({"estimate":ols.params,"classic_SE":ols.bse,"HC3_SE":hc.bse,"HC3_p":hc.pvalues}))
    fig,ax=plt.subplots(2,2,figsize=(15,10))
    sns.scatterplot(x=ols.fittedvalues,y=r,ax=ax[0,0],alpha=.35); ax[0,0].axhline(0,color="red"); ax[0,0].set(xlabel="OLS fitted value",ylabel="Residual (observed − fitted)",title="Residual vs fitted (binary outcome)")
    stats.probplot(r,plot=ax[0,1]); ax[1,0].scatter(ols.fittedvalues,np.sqrt(np.abs(influence.resid_studentized_internal)),alpha=.3); ax[1,0].set(xlabel="OLS fitted value",ylabel="Square root of |studentized residual|",title="Scale-location")
    ax[1,1].scatter(influence.hat_matrix_diag,influence.cooks_distance[0],alpha=.4); ax[1,1].set(xlabel="Leverage",ylabel="Cook distance"); ax[1,1].axhline(4/len(y),color="red"); save("OLS_diagnostics")
    # Logistic GLM: conditional odds, joint likelihood tests and spline check.
    logistic=sm.GLM(y,D,family=sm.families.Binomial()).fit()
    ci=logistic.conf_int()
    table("logistic_coefficients",pd.DataFrame({"log_odds":logistic.params,"odds_ratio":np.exp(logistic.params),"CI_low":np.exp(ci.iloc[:,0]),"CI_high":np.exp(ci.iloc[:,1]),"p":logistic.pvalues}))
    groups=[]
    for c in CAT:
        cols=[z for z in D if z.startswith(c+"_")]
        reduced=sm.GLM(y,D.drop(columns=cols),family=sm.families.Binomial()).fit()
        dof=logistic.df_model-reduced.df_model; lr=max(0,2*(logistic.llf-reduced.llf))
        groups.append({"term":c,"LR":lr,"df":dof,"p":stats.chi2.sf(lr,dof)})
    joint=pd.DataFrame(groups); joint["BH_p"]=multipletests(joint.p,method="fdr_bh")[1]; table("categorical_joint_tests",joint)
    # Replace the linear age/income terms by cubic splines: compare nested model spaces.
    spline=dmatrix("bs(age, df=4, include_intercept=False) + bs(income, df=4, include_intercept=False) - 1",
                   {"age":Z.Age,"income":Z.MonthlyIncome},return_type="dataframe")
    augmented=pd.concat([D.drop(columns=["Age","MonthlyIncome"]).reset_index(drop=True),spline.reset_index(drop=True)],axis=1)
    flexible=sm.GLM(y,augmented,family=sm.families.Binomial()).fit()
    lr=max(0,2*(flexible.llf-logistic.llf)); df=flexible.df_model-logistic.df_model
    pred=logistic.fittedvalues
    fig,ax=plt.subplots(1,2,figsize=(14,5))
    ax[0].scatter(pred,logistic.resid_deviance,alpha=.3); ax[0].axhline(0,color="red"); ax[0].set(xlabel="Estimated probability",ylabel="Deviance residual")
    ax[1].scatter(pred,logistic.resid_pearson,alpha=.3); ax[1].axhline(0,color="red"); ax[1].set(xlabel="Estimated probability",ylabel="Pearson residual"); save("logistic_diagnostics")
    # PCA diagnostics on development alone. Production comparisons refit inside CV.
    pca=PCA(n_components=.95,svd_solver="full").fit(S); P=pca.transform(S)
    vp=vif(pd.DataFrame(P)); fig,ax=plt.subplots(1,3,figsize=(19,6))
    ax[0].plot(np.arange(1,len(pca.explained_variance_ratio_)+1),np.cumsum(pca.explained_variance_ratio_),marker="o"); ax[0].set(xlabel="Components",ylabel="Cumulative explained variance")
    sns.heatmap(pca.components_,xticklabels=S.columns,cmap="vlag",ax=ax[1]); ax[1].set_title("PCA loadings")
    ax[2].scatter(P[:,0],P[:,1],c=y,cmap="coolwarm",alpha=.5); ax[2].set(xlabel="PC1",ylabel="PC2"); save("pca")
    info={"rank":int(np.linalg.matrix_rank(D)),"columns":D.shape[1],"condition_number":float(np.linalg.cond(D)),
          "max_vif":float(vals.replace(np.inf,np.nan).max()),"max_vif_after_relevel":float(relevel.replace(np.inf,np.nan).max()),"OLS_R2":float(ols.rsquared),"OLS_outside_0_1":int(((ols.fittedvalues<0)|(ols.fittedvalues>1)).sum()),
          "logistic_converged":bool(logistic.converged),"logistic_AIC":float(logistic.aic),"spline_AIC":float(flexible.aic),"spline_LR_p":float(stats.chi2.sf(lr,df)),
          "PCA_original_dimensions":S.shape[1],"PCA_dimensions":P.shape[1],
          "PCA_variance":float(pca.explained_variance_ratio_.sum()),"PCA_reconstruction_MSE":float(np.mean((S.to_numpy()-pca.inverse_transform(P))**2)),
          "PCA_max_VIF":float(vp.max()),"PCA_trustworthiness":float(trustworthiness(S.iloc[:700],P[:700],n_neighbors=10))}
    write_json(REPORT/"diagnostic_summary.json",info); print(json.dumps(info,indent=2))
    print("Independence/exogeneity: cannot be confirmed from undated observational records. OLS tests are illustrative, not prerequisites for trees or logistic Bernoulli models.")
    print("Inferences are exploratory, after single imputation for regression design. Missingness cannot distinguish MAR from MNAR; rare-category chi-square asymptotics require caution.")

if __name__=="__main__": main()

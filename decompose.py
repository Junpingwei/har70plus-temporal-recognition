"""Post hoc additive explanation of the pre-specified test contrast. No rescoring."""
import pandas as pd
import numpy as np
from pathlib import Path

def main():
    root=Path("results")
    a=pd.read_csv(root/"per_class.csv")
    d=a[(a.stage=="test")&(a.who=="pooled")&(a.group=="all")]
    v=a[(a.stage=="validation")&(a.who=="pooled")&(a.group=="all")&(a.method=="RF")]
    f=d.pivot(index="code",columns="method",values="f1")
    out=d.loc[d.method=="RF",["code","activity","support"]].set_index("code").join(f[["RF","RF_recent","Transformer"]])
    out["validation_support"]=v.set_index("code").support
    out["contribution_to_primary_delta"]=(out.Transformer.fillna(0)-out.RF.fillna(0))/7
    paired=pd.read_csv(root/"paired.csv")
    delta=paired.loc[(paired.stage=="test")&(paired.method=="Transformer")&(paired.who=="pooled"),"delta_fixed7"].item()
    assert np.isclose(delta,out.contribution_to_primary_delta.sum())
    out.to_csv(root/"posthoc_class_contributions.csv",float_format="%.10g",na_rep="NA")
    print(out.to_string())
    print("Contribution of stair terms:",out.loc[[4,5],"contribution_to_primary_delta"].sum())
    print("Average over five classes present at validation, retaining all errors in each class:")
    print(out.loc[out.validation_support>0,["RF","RF_recent","Transformer"]].mean())
if __name__=="__main__":
    main()

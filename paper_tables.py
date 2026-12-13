"""Export small booktabs tables for inclusion in the course's conference template."""
from pathlib import Path
import pandas as pd
import numpy as np
from analyze import METHODS
from data import NAMES

R=Path("results")
OUT=Path("paper_tables")
NICE=dict(zip(METHODS,["Majority","RF","RF + recent","LSTM","Transformer","No positions"]))
def fmt(x):
    if pd.isna(x):return "NA"
    return f"{x:.4f}"
def pct(x):return f"{x*100:.2f}"+r"\%"
def save(name,header,rows):
    k=len(header)
    text=[r"\begin{tabular}{@{}l"+"r"*(k-1)+r"@{}}",r"\toprule"," & ".join(header)+r" \\",r"\midrule"]
    for values in rows:
        assert len(values)==k
        text.append(" & ".join(values)+r" \\")
    text+=[r"\bottomrule",r"\end{tabular}"]
    (OUT/(name+".tex")).write_text("\n".join(text)+"\n")
def make():
    OUT.mkdir(exist_ok=True)
    scores=pd.read_csv(R/"mean_scores.csv").query("input=='original'").set_index(["stage","method","who","group"])
    perclass=pd.read_csv(R/"per_class.csv").query("group=='all' and who=='pooled'").set_index(["stage","method","activity"])
    contrasts=pd.read_csv(R/"paired.csv").query("method=='Transformer'").set_index(["stage","who"])
    for stage,who in [("validation",["513","514","515","pooled"]),("test",["516","517","518","pooled"])]:
        pooled=[]
        for me in METHODS:
            s=scores.loc[stage,me,"pooled","all"]
            pure=scores.loc[stage,me,"pooled","pure"]
            mixed=scores.loc[stage,me,"pooled","mixed"]
            pooled.append([NICE[me],pct(s.accuracy),fmt(s.present),fmt(s.fixed7),pct(pure.error),pct(mixed.error)])
        save(stage+"_methods",["Method","Accuracy","Present F1",r"F1$_7$","Pure err.","Mixed err."],pooled)
        persons=[]
        for i in who:
            r=scores.loc[stage,"RF",i,"all"]
            t=scores.loc[stage,"Transformer",i,"all"]
            c=contrasts.loc[stage,i]
            assert np.isclose(t.fixed7-r.fixed7,c.delta_fixed7,atol=1e-9)
            persons.append([i.capitalize(),f"{r.n:,.0f}",str(int(r.supported)),fmt(r.fixed7),fmt(t.fixed7),
                             "$"+f"{c.delta_fixed7:+.4f}"+"$",fmt(c.delta_fixed7_seed_sd)])
        save(stage+"_people",["Person","Windows","Classes",r"RF F1$_7$",r"T F1$_7$",r"$\Delta$","Seed SD"],persons)
        cs=[]
        for name in NAMES:
            r=perclass.loc[stage,"RF",name]
            t=perclass.loc[stage,"Transformer",name]
            cs.append([name,f"{r.support:,.0f}",fmt(r.f1),fmt(t.precision),fmt(t.recall),fmt(t.f1)])
        save(stage+"_classes",["Activity","Support","RF F1","T precision","T recall","T F1"],cs)
    print("Wrote six LaTeX tabular fragments to",OUT)

if __name__=="__main__":make()
